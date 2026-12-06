import os
import sys
import re
import json
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

# Add project root to sys.path to allow src.* imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.config import SCHEMA, IMPUTE_COLS, FEATURE_NAMES

# PII Guardrail Patterns
SUSPICIOUS_KEYS = {"name", "email", "phone", "patient_id", "id", "first_name", "last_name", "ssn", "identifier"}
EMAIL_REGEX = re.compile(r"[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+")
PHONE_REGEX = re.compile(r"(\+?\d{1,3}[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}")

def check_for_pii(data: dict) -> bool:
    """Helper to detect potential PII or identifier fields in a payload."""
    for key in data.keys():
        if key.lower() in SUSPICIOUS_KEYS:
            return True
    for val in data.values():
        if isinstance(val, str):
            if EMAIL_REGEX.search(val) or PHONE_REGEX.search(val):
                return True
    return False

# Global state for Spark session and Model
spark_sess = None
model = None
metrics_data = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    global spark_sess, model, metrics_data
    print("Starting up Diabetes Risk Support API...")
    
    # Setup OpenJDK 17 environment variables for local execution safety
    os.environ["JAVA_HOME"] = "/opt/homebrew/opt/openjdk@17/libexec/openjdk.jdk/Contents/Home"
    os.environ["PATH"] = f"{os.environ['JAVA_HOME']}/bin:{os.environ['PATH']}"
    
    # Import PySpark modules inside lifespan to avoid importing overhead during initial imports
    from pyspark.sql import SparkSession
    from pyspark.ml import PipelineModel
    
    spark_sess = SparkSession.builder \
        .appName("DiabetesAPIInference") \
        .config("spark.driver.memory", "2g") \
        .config("spark.sql.shuffle.partitions", "2") \
        .master("local[1]") \
        .getOrCreate()
        
    model_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models/best_spark_model")
    print(f"Loading Spark PipelineModel from {model_path}...")
    if not os.path.exists(model_path):
        print("🚨 Model not found! Please run the training pipeline first: `python src/spark_pipeline.py`.")
    else:
        model = PipelineModel.load(model_path)
        
    metrics_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data/processed/model_comparison.json")
    if os.path.exists(metrics_path):
        with open(metrics_path, "r") as f:
            metrics_data = json.load(f)
            
    yield
    
    print("Shutting down Diabetes Risk Support API...")
    if spark_sess:
        spark_sess.stop()

app = FastAPI(
    title="NFHS-5 Diabetes Risk Stratification Decision Support API",
    description=(
        "Microservice providing real-time diabetes risk indicators for clinical review. "
        "Accepts 8 NFHS-5 physiological features; returns a risk classification, "
        "probability score, and per-feature explainability breakdown."
    ),
    version="2.0.0",
    lifespan=lifespan
)

# ---------------------------------------------------------------------------
# Request schema — NFHS-5 8-feature model (glucose excluded: circular predictor)
# Bounds mirror app/main.py slider limits and src/config.py SCHEMA.
# extra="forbid" rejects any undeclared key at the Pydantic layer,
# providing a first line of defence against PII injection before the body
# is even read by check_for_pii().
# ---------------------------------------------------------------------------
class PatientPayload(BaseModel):
    shb18s: float = Field(..., ge=70,   le=220, description="Systolic BP (mmHg) — v shb18s")
    shb18d: float = Field(..., ge=40,   le=130, description="Diastolic BP (mmHg) — shb18d")
    bmi:    float = Field(..., ge=12.0, le=55.0, description="Body Mass Index (kg/m²) — bmi")
    s305:   float = Field(..., ge=40,   le=150, description="Waist circumference (cm) — s305")
    s306:   float = Field(..., ge=50,   le=160, description="Hip circumference (cm) — s306")
    v012:   int   = Field(..., ge=15,   le=54,  description="Age in years — v012")
    v025:   int   = Field(..., ge=1,    le=2,   description="Residence: 1=Urban, 2=Rural — v025")
    v190:   int   = Field(..., ge=1,    le=5,   description="Wealth index quintile 1–5 — v190")

    class Config:
        extra = "forbid"   # blocks PII keys (email, name, etc.) at schema level

# TODO: Implement API Key, JWT tokens, or OAuth2 layer before any production deployment.
@app.post("/predict")
async def predict(payload: PatientPayload, request: Request):
    if model is None or spark_sess is None:
        raise HTTPException(status_code=503, detail="PySpark ML model or session is not initialized.")
    
    # Read raw body to inspect for suspicious keys/PII not defined in Pydantic schema
    try:
        raw_body = await request.json()
        if check_for_pii(raw_body):
            raise HTTPException(status_code=400, detail="PII Guardrail: Payload contains suspicious identifier keys (names, emails, phones).")
    except Exception as e:
        if isinstance(e, HTTPException):
            raise e
        raise HTTPException(status_code=400, detail="Invalid request payload format.")

    # 1. Preprocess: convert 0 values to None in IMPUTE_COLS
    patient_dict = payload.dict()
    cleaned_record = {}
    for col_name, val in patient_dict.items():
        if col_name in IMPUTE_COLS and val == 0:
            cleaned_record[col_name] = None
        else:
            cleaned_record[col_name] = val
            
    # Fill missing SCHEMA fields with None
    full_record = {}
    for field in SCHEMA.fields:
        c_name = field.name
        if c_name in cleaned_record:
            full_record[c_name] = cleaned_record[c_name]
        else:
            full_record[c_name] = None
            
    # 2. Run prediction
    try:
        patient_df = spark_sess.createDataFrame([full_record], schema=SCHEMA)
        predictions = model.transform(patient_df)
        results = predictions.select("prediction", "features", *["probability" if "probability" in predictions.columns else "prediction"]).first()
        
        pred_label = int(results["prediction"])
        
        if "probability" in predictions.columns:
            prob_risk = float(results["probability"][1])
        else:
            prob_risk = 1.0 if pred_label == 1 else 0.0
            
        # 3. Calculate feature contributions (Explainable AI fallback)
        scaled_features = results["features"].toArray().tolist()
        global_importances = [0.0] * len(FEATURE_NAMES)
        if metrics_data is not None:
            global_importances = metrics_data.get("feature_importances", [0.0] * len(FEATURE_NAMES))
            
        explanation = {}
        for name, z_score, weight in zip(FEATURE_NAMES, scaled_features, global_importances):
            explanation[name] = round(z_score * weight, 4)
            
        return {
            "clinician_alert": "FLAG FOR FOLLOW-UP" if pred_label == 1 else "LOW RISK",
            "risk_probability": round(prob_risk, 4),
            "explanation": explanation
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Inference processing error: {str(e)}")

@app.get("/health")
async def health():
    details = {}
    is_healthy = True
    
    if spark_sess is None:
        is_healthy = False
        details["spark"] = "uninitialized"
    else:
        details["spark"] = "connected"
        
    if model is None:
        is_healthy = False
        details["model"] = "unloaded"
    else:
        details["model"] = "loaded"
        
    if is_healthy:
        return {"status": "healthy", "spark_version": spark_sess.version, "details": details}
    else:
        raise HTTPException(status_code=503, detail={"status": "unhealthy", "details": details})
