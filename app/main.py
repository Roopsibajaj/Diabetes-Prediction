import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import os
import json
import time
import sys

# Add project root to sys.path to allow src.* imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.config import SCHEMA, IMPUTE_COLS, FEATURE_COLS, FEATURE_NAMES

# Set Streamlit Page Configuration
st.set_page_config(
    page_title="Diabetes Predictor & Analytics Dashboard",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Premium CSS with Google Fonts (Poppins) and Glassmorphism design
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;500;600;700&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Poppins', sans-serif;
    }
    
    .main-header {
        background: linear-gradient(135deg, #1e3c72 0%, #2a5298 100%);
        padding: 2rem;
        border-radius: 12px;
        color: white;
        text-align: center;
        margin-bottom: 2rem;
        box-shadow: 0 4px 15px rgba(0,0,0,0.1);
    }
    
    .metric-card {
        background: white;
        border-radius: 10px;
        padding: 1.5rem;
        box-shadow: 0 4px 6px rgba(0,0,0,0.05);
        border: 1px solid #eef2f5;
        text-align: center;
    }
    
    .metric-value {
        font-size: 2.2rem;
        font-weight: 700;
        color: #1e3c72;
    }
    
    .metric-label {
        font-size: 0.9rem;
        color: #64748b;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    
    .reportview-container {
        background: #f8fafc;
    }
</style>
""", unsafe_allow_html=True)

# ----------------- Helper Functions & Caching -----------------

@st.cache_resource
def get_spark_and_model():
    """Initializes Spark once and caches it to make web app inference instantaneous."""
    from pyspark.sql import SparkSession
    from pyspark.ml import PipelineModel
    
    spark = SparkSession.builder \
        .appName("StreamlitDiabetesApp") \
        .master("local[1]") \
        .config("spark.driver.memory", "1g") \
        .getOrCreate()
    
    model_path = "models/best_spark_model"
    model = None
    if os.path.exists(model_path):
        model = PipelineModel.load(model_path)
        
    return spark, model

@st.cache_data
def load_historical_data():
    """Loads NFHS-5 processed dataset for EDA purposes."""
    csv_path = "dataset/nfhs5_processed.csv"
    if os.path.exists(csv_path):
        return pd.read_csv(csv_path)
    return None

@st.cache_data
def load_comparison_metrics():
    """Loads metrics JSON generated during PySpark pipeline training."""
    json_path = "data/processed/model_comparison.json"
    if os.path.exists(json_path):
        with open(json_path, 'r') as f:
            return json.load(f)
    return None

@st.cache_data
def load_test_predictions():
    """Loads test predictions CSV containing predicted probabilities."""
    pred_path = "data/processed/test_predictions.csv"
    if os.path.exists(pred_path):
        return pd.read_csv(pred_path)
    return None

# Load cached items
df = load_historical_data()
metrics_data = load_comparison_metrics()
test_preds = load_test_predictions()

# ----------------- Page Layout & Navigation -----------------

st.sidebar.markdown(
    '<div style="text-align: center; padding-bottom: 10px;">'
    '<h2 style="color: #1e3c72;">🩺 Diabetes ML Portal</h2>'
    '<p style="color: #64748b; font-size: 0.85rem;">Clinician Decision Support Portal<br>Powered by Apache PySpark ML</p>'
    '</div>', 
    unsafe_allow_html=True
)

st.sidebar.markdown("---")
page = st.sidebar.radio(
    "Go To",
    ["🏢 Project Overview & EDA", "📊 Spark Model Performance", "🩺 Real-Time Patient Risk Assessment", "📡 Live EHR Patient Stream"]
)




# Persistent Regulatory Disclaimer Banner
st.warning(
    "⚠️ **Regulatory Disclaimer**: This tool provides a risk indicator for clinical review only. "
    "It does not diagnose disease and must be interpreted by a qualified healthcare professional "
    "alongside clinical judgment."
)

# ----------------- 1. Project Overview & EDA Page -----------------

if page == "🏢 Project Overview & EDA":
    st.markdown('<div class="main-header"><h1>Diabetes Risk Stratification & Decision Support System</h1><p>A scalable big data analytics pipeline using PySpark ML Pipeline & Cross-Validation</p></div>', unsafe_allow_html=True)
    
    st.subheader("📊 System Highlights & Risk Factors Overview")
    
    if df is not None:
        # NFHS-5 aggregate statistics — computed from nfhs5_processed.csv
        total_patients = len(df)
        diabetic_pct   = df["outcome"].mean() * 100
        avg_bmi        = df["bmi"].mean()    if "bmi"    in df.columns else 23.3
        avg_sbp        = df["shb18s"].mean() if "shb18s" in df.columns else 131.9
        
        # Display KPIs
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.markdown(f'<div class="metric-card"><div class="metric-value">{total_patients:,}</div><div class="metric-label">Total Respondents</div></div>', unsafe_allow_html=True)
        with col2:
            st.markdown(f'<div class="metric-card"><div class="metric-value">{diabetic_pct:.2f}%</div><div class="metric-label">Diabetic Prevalence</div></div>', unsafe_allow_html=True)
        with col3:
            st.markdown(f'<div class="metric-card"><div class="metric-value">{avg_bmi:.1f}</div><div class="metric-label">Avg BMI (kg/m²)</div></div>', unsafe_allow_html=True)
        with col4:
            st.markdown(f'<div class="metric-card"><div class="metric-value">{avg_sbp:.1f}</div><div class="metric-label">Avg Systolic BP (mmHg)</div></div>', unsafe_allow_html=True)
            
        st.markdown("<br>", unsafe_allow_html=True)
        
        # Split layout for charts
        chart_col1, chart_col2 = st.columns([1.1, 0.9])
        
        with chart_col1:
            st.markdown("### 📈 Physiological Feature Distributions")
            nfhs5_feature_labels = {
                "Systolic BP (mmHg)":            "shb18s",
                "Diastolic BP (mmHg)":            "shb18d",
                "BMI (kg/m²)":                    "bmi",
                "Waist Circumference (cm)":       "s305",
                "Hip Circumference (cm)":         "s306",
                "Age (Years)":                    "v012",
                "Urban/Rural (1=Urban, 2=Rural)": "v025",
                "Wealth Index (1=Poor, 5=Rich)":  "v190",
            }
            feature_to_plot_label = st.selectbox(
                "Select Feature to Visualize", list(nfhs5_feature_labels.keys())
            )
            feature_to_plot = nfhs5_feature_labels[feature_to_plot_label]
            
            plot_df = df.copy()
            plot_df["Outcome Group"] = plot_df["outcome"].map({0: "Low Risk (0)", 1: "High Risk (1)"})
            fig = px.histogram(
                plot_df,
                x=feature_to_plot,
                color="Outcome Group",
                barmode="overlay",
                color_discrete_map={"Low Risk (0)": "#0ea5e9", "High Risk (1)": "#ef4444"},
                labels={"Outcome Group": "Cohort Outcome"},
                title=f"Distribution of {feature_to_plot_label} by Cohort Outcome — NFHS-5"
            )
            fig.update_layout(
                plot_bgcolor="rgba(0,0,0,0)",
                paper_bgcolor="rgba(0,0,0,0)",
                legend=dict(yanchor="top", y=0.99, xanchor="right", x=0.99)
            )
            st.plotly_chart(fig, use_container_width=True)
            
        with chart_col2:
            st.markdown("### 🧬 Feature Correlation Heatmap — NFHS-5")
            # Compute correlation on a renamed subset for readability
            nfhs5_corr_cols = ["shb18s", "shb18d", "bmi", "s305", "s306", "v012", "v025", "v190", "outcome"]
            available_corr_cols = [c for c in nfhs5_corr_cols if c in df.columns]
            col_rename = {
                "shb18s": "Systolic BP", "shb18d": "Diastolic BP", "bmi": "BMI",
                "s305": "Waist", "s306": "Hip", "v012": "Age",
                "v025": "Urban/Rural", "v190": "Wealth Index", "outcome": "Outcome",
            }
            corr_df = df[available_corr_cols].rename(columns=col_rename)
            corr = corr_df.corr(numeric_only=True)
            fig_corr = px.imshow(
                corr,
                text_auto=".2f",
                aspect="auto",
                color_continuous_scale="RdBu_r",
                title="Pearson Correlation Heatmap — NFHS-5 Features"
            )
            fig_corr.update_layout(
                plot_bgcolor="rgba(0,0,0,0)",
                paper_bgcolor="rgba(0,0,0,0)"
            )
            st.plotly_chart(fig_corr, use_container_width=True)
            
        # Sort correlations descending and cap to top 5
        sorted_corrs = corr["Outcome"].drop("Outcome", errors="ignore").sort_values(ascending=False).head(5)
        
        st.markdown("---")
        st.markdown("### 📌 Key Cohort Discoveries — NFHS-5 (Pearson r with Outcome):")
        
        for rank, (feat_name, r_val) in enumerate(sorted_corrs.items(), 1):
            direction = "positive" if r_val >= 0 else "negative"
            if "BP" in feat_name or "Systolic" in feat_name or "Diastolic" in feat_name:
                st.markdown(f"{rank}. **{feat_name} (r = {r_val:.2f})**: Blood pressure is a primary co-morbidity marker in NFHS-5 data, strongly associated with metabolic syndrome and diabetes risk in the Indian population.")
            elif feat_name == "BMI":
                st.markdown(f"{rank}. **{feat_name} (r = {r_val:.2f})**: BMI shows a {direction} correlation with diabetes outcome. The Indian-specific overweight threshold (≥23 kg/m²) applies here.")
            elif "Wealth" in feat_name:
                st.markdown(f"{rank}. **{feat_name} (r = {r_val:.2f})**: Wealth index shows a {direction} correlation, reflecting the socioeconomic dimension of diabetes — wealthier quintiles have higher dietary sugar and calorie exposure.")
            elif feat_name == "Age":
                st.markdown(f"{rank}. **{feat_name} (r = {r_val:.2f})**: Age is positively correlated with risk, consistent with gradual accumulation of metabolic risk factors over the life course.")
            else:
                st.markdown(f"{rank}. **{feat_name} (r = {r_val:.2f})**: Shows a {direction} correlation with diabetes outcome in the NFHS-5 cohort.")
        
    else:
        st.warning("⚠️ NFHS-5 processed dataset `dataset/nfhs5_processed.csv` not found. Run `python src/nfhs5_preprocess.py` to generate it.")

# ----------------- 2. Model Performance Page -----------------

elif page == "📊 Spark Model Performance":
    st.markdown('<div class="main-header"><h1>PySpark Pipeline Benchmarking</h1><p>Comparative analysis of Spark ML models tuned using K-Fold Cross-Validation</p></div>', unsafe_allow_html=True)
    
    if metrics_data is not None:
        best_model = metrics_data["meta"]["best_model_name"]
        best_roc = metrics_data["meta"]["best_roc_auc"]
        
        st.markdown(f"""
        <div style="background-color: #f0fdf4; border-left: 5px solid #22c55e; padding: 1.5rem; border-radius: 8px; margin-bottom: 2rem;">
            <h3 style="color: #15803d; margin-top:0;">🏆 Selected Champion Model: {best_model}</h3>
            <p style="color: #166534; font-size:1.05rem; margin:0;">
                The PySpark pipeline has evaluated Logistic Regression, Decision Tree, Random Forest, and GBT under K-Fold Cross-Validation. 
                The champion model selected based on the highest 3-Fold CV average metric is <b>{best_model}</b> (CV ROC-AUC: <b>{metrics_data["meta"]["best_cv_roc_auc"]:.4f}</b>), achieving a hold-out test set ROC-AUC of <b>{best_roc:.4f}</b>.
            </p>
        </div>
        """, unsafe_allow_html=True)
        
        # Metric comparison plot
        models_list = [name for name in metrics_data.keys() if name not in ["meta", "LogisticRegression_coefficients", "feature_importances", "feature_importance_named"]]
        
        comparison_dict = {
            "Model": [],
            "Metric": [],
            "Score": []
        }
        
        for model_name in models_list:
            for metric_name in ["accuracy", "roc_auc", "f1_score", "precision", "recall"]:
                comparison_dict["Model"].append(model_name)
                comparison_dict["Metric"].append(metric_name.upper().replace("_", "-"))
                comparison_dict["Score"].append(metrics_data[model_name][metric_name])
                
        metrics_df = pd.DataFrame(comparison_dict)
        
        fig_metrics = px.bar(
            metrics_df,
            x="Metric",
            y="Score",
            color="Model",
            barmode="group",
            color_discrete_sequence=["#1e3c72", "#0ea5e9", "#10b981", "#f59e0b"],
            title="Comparison of Performance Metrics across Spark Models",
            labels={"Score": "Score (0.0 to 1.0)"}
        )
        fig_metrics.update_layout(
            yaxis_range=[0.5, 1.0],
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
        )
        st.plotly_chart(fig_metrics, use_container_width=True)
        
        # Side-by-side: Metric table & ROC curves
        col1, col2 = st.columns([1, 1.1])
        
        with col1:
            st.markdown("### 📋 Model Metrics Comparison Table")
            table_data = []
            for m in models_list:
                row = {"Model": m}
                for metric in ["accuracy", "roc_auc", "f1_score", "precision", "recall"]:
                    row[metric.upper().replace("_", "-")] = f"{metrics_data[m][metric]:.4f}"
                table_data.append(row)
            st.dataframe(pd.DataFrame(table_data), use_container_width=True, hide_index=True)
            
            # Show Feature importance coefficients if available
            if "LogisticRegression_coefficients" in metrics_data:
                st.markdown("### 🔬 Supplementary: Logistic Regression Feature Coefficients (for interpretability reference — winning model is RandomForest)")
                coef_info = metrics_data["LogisticRegression_coefficients"]
                coefs = coef_info["coefficients"]
                features = coef_info["features"]
                
                # Make dataframe
                feat_imp_df = pd.DataFrame({
                    "Feature": features,
                    "Coefficient (Weight)": coefs
                }).sort_values(by="Coefficient (Weight)", key=abs, ascending=True)
                
                # Plot horizontal bar chart
                fig_coef = px.bar(
                    feat_imp_df,
                    x="Coefficient (Weight)",
                    y="Feature",
                    orientation="h",
                    color="Coefficient (Weight)",
                    color_continuous_scale="RdBu",
                    title="Logistic Regression Feature Coefficients (Scaled Features)"
                )
                fig_coef.update_layout(
                    plot_bgcolor="rgba(0,0,0,0)",
                    paper_bgcolor="rgba(0,0,0,0)",
                    coloraxis_showscale=False
                )
                st.plotly_chart(fig_coef, use_container_width=True)
                
        with col2:
            st.markdown("### 📈 Interactive ROC Curve Visualization")
            if test_preds is not None and "probability" in test_preds.columns:
                from sklearn.metrics import roc_curve, auc
                fpr, tpr, _ = roc_curve(test_preds["outcome"], test_preds["probability"])
                roc_auc = auc(fpr, tpr)
                
                fig_roc = px.area(
                    x=fpr, y=tpr,
                    title=f"Receiver Operating Characteristic (ROC) Curve (AUC = {roc_auc:.4f})",
                    labels=dict(x="False Positive Rate (1 - Specificity)", y="True Positive Rate (Sensitivity)"),
                )
                fig_roc.add_shape(
                    type='line', line=dict(dash='dash', color='gray'),
                    x0=0, x1=1, y0=0, y1=1
                )
                fig_roc.update_layout(
                    plot_bgcolor="rgba(0,0,0,0)",
                    paper_bgcolor="rgba(0,0,0,0)"
                )
                st.plotly_chart(fig_roc, use_container_width=True)
            else:
                st.info("Test set predictions not available. Run pipeline training to generate ROC curve data points.")
            
            st.markdown("""
            The training process executes inside a unified Spark Pipeline (NFHS-5, 8 features):
            
            ```
            [NFHS-5 Processed CSV — 645,921 rows × 9 columns]
                      │
                      ▼
            [1. Imputer (Median)] ──► Replaces nulls in Systolic BP, Diastolic BP, BMI, Waist, Hip
                      │
                      ▼
            [2. VectorAssembler]  ──► Assembles 8 NFHS-5 features into a single Vector
                      │
                      ▼
            [3. StandardScaler]   ──► Z-Score normalisation (μ=0, σ=1)
                      │
                      ▼
             [4. Spark Classifier] ──► RandomForest / GBT / LogisticReg / DecisionTree
            ```
            """)
            
    else:
        st.warning("⚠️ Benchmarking data not found. Run training: `python src/spark_pipeline.py` to generate metrics.")

# ----------------- 3. Real-Time Patient Risk Assessment Page -----------------

elif page == "🩺 Real-Time Patient Risk Assessment":
    st.markdown('<div class="main-header"><h1>Patient Risk Indicator Portal</h1><p>Generate risk indicators for clinician review from our trained PySpark pipeline model</p></div>', unsafe_allow_html=True)
    
    # Check if model exists
    if not os.path.exists("models/best_spark_model"):
        st.error("🚨 Trained Spark Model Pipeline not found! Run training first: `python src/spark_pipeline.py`.")
    else:
        # Load Spark & Model (cached resource)
        with st.spinner("Initializing PySpark Session and loading Saved Pipeline Model..."):
            spark_sess, model = get_spark_and_model()
            
        st.success("🤖 PySpark Session loaded and Spark ML pipeline active!")
        
        # Clinician identification (Mandatory)
        clinician_id = st.text_input("Reviewing Clinician ID/Name (Mandatory)", value="", placeholder="Enter your full name or professional ID")
        
        # User input form
        st.markdown("### 📝 Input Patient Physiological Measurements")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            systolic_bp  = st.slider("Systolic BP (mmHg)",    min_value=70,   max_value=220,  value=125,  step=1)
            diastolic_bp = st.slider("Diastolic BP (mmHg)",   min_value=40,   max_value=130,  value=80,   step=1)
            bmi          = st.slider("BMI (kg/m²)",            min_value=12.0, max_value=55.0, value=23.0, step=0.1)
            
        with col2:
            waist = st.slider("Waist Circumference (cm)", min_value=50,  max_value=150,  value=80, step=1)
            hip   = st.slider("Hip Circumference (cm)",   min_value=60,  max_value=160,  value=95, step=1)
            age   = st.slider("Age (Years)",              min_value=15,  max_value=54,   value=30, step=1)
            
        with col3:
            urban_rural_str = st.selectbox(
                "Residence Type",
                ["Urban (1)", "Rural (2)"],
                help="NFHS-5 v025: 1 = Urban, 2 = Rural"
            )
            urban_rural = 1 if "(1)" in urban_rural_str else 2
            
            wealth_str = st.selectbox(
                "Wealth Index Quintile",
                ["Poorest (1)", "Poorer (2)", "Middle (3)", "Richer (4)", "Richest (5)"],
                index=2,
                help="NFHS-5 v190: 1 = Poorest … 5 = Richest"
            )
            wealth_index = int(wealth_str.split("(")[1].rstrip(")"))
            
        st.markdown("<br>", unsafe_allow_html=True)
        
        # Diagnose button
        # Risk assessment run button
        if st.button("🔍 Run Risk Assessment", type="primary", use_container_width=True):
            if not clinician_id.strip():
                st.error("❌ Action Blocked: You must enter a Reviewing Clinician ID/Name before running the assessment.")
            else:
                # Construct NFHS-5 patient dictionary (column names match SCHEMA and pipeline)
                patient_record = {
                    "shb18s": float(systolic_bp),
                    "shb18d": float(diastolic_bp),
                    "bmi":    float(bmi),
                    "s305":   float(waist),
                    "s306":   float(hip),
                    "v012":   int(age),
                    "v025":   int(urban_rural),
                    "v190":   int(wealth_index),
                }
                
                # NFHS-5 imputation columns: replace physiologically impossible 0s with None
                NFHS5_IMPUTE_COLS = ["shb18s", "shb18d", "bmi", "s305", "s306"]
                
                with st.spinner("Processing through PySpark ML Pipeline..."):
                    cleaned_record = {}
                    for col_name, val in patient_record.items():
                        if col_name in NFHS5_IMPUTE_COLS and val == 0:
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
                            
                    patient_df = spark_sess.createDataFrame([full_record], schema=SCHEMA)
                    predictions = model.transform(patient_df)
                    results = predictions.select("prediction", "features", *["probability" if "probability" in predictions.columns else "prediction"]).first()
                    
                    pred_label = int(results["prediction"])
                    
                    if "probability" in predictions.columns:
                        prob_risk = float(results["probability"][1])
                    else:
                        prob_risk = 1.0 if pred_label == 1 else 0.0
                        
                    # Calculate directional feature contributions (Explainable AI fallback)
                    scaled_features = results["features"].toArray().tolist()
                    global_importances = [0.0] * 8
                    if metrics_data is not None:
                        global_importances = metrics_data.get("feature_importances", [0.0] * 8)
                    
                    contributions = []
                    for name, z_score, weight in zip(FEATURE_NAMES, scaled_features, global_importances):
                        contributions.append((name, z_score * weight))
                
                st.markdown("---")
                st.markdown("## 📋 Clinician Review Report")
                
                res_col1, res_col2 = st.columns([1, 1.2])
                
                # Formulate clinical guidance
                guidelines = []
                whr = waist / hip if hip > 0 else 0.0
                if systolic_bp > 130 or diastolic_bp > 80:
                    guidelines.append(f"- **Hypertension**: BP is {systolic_bp}/{diastolic_bp} mmHg (threshold: >130 systolic or >80 diastolic). Low-sodium DASH diet, regular monitoring, and physician review advised.")
                if bmi > 23:
                    guidelines.append(f"- **Overweight (Indian Threshold)**: BMI is {bmi:.1f} kg/m² (≥23 is overweight for the Indian population). A 5–10% weight reduction through exercise and caloric control can substantially lower risk.")
                if whr > 0.85:
                    guidelines.append(f"- **Central Obesity**: Waist-Hip Ratio is {whr:.2f} (>0.85 threshold). Abdominal fat is a strong independent diabetes risk factor. Prioritise waist-reducing aerobic exercise.")
                if age > 40:
                    guidelines.append(f"- **Age Risk**: Patient is {age} years old. Annual fasting glucose and HbA1c screening is recommended for individuals over 40 in high-risk populations.")
                if wealth_index <= 2:
                    guidelines.append("- **Socioeconomic Risk**: Lower wealth quintile is associated with reduced access to healthcare and nutritionally diverse food. Community health worker follow-up recommended.")
                if not guidelines:
                    guidelines.append("- All indicators within acceptable clinical thresholds. Encourage continued balanced diet, physical activity, and bi-annual wellness check-ups.")
    
                with res_col1:
                    if pred_label == 1:
                        st.markdown(f"""
                        <div style="background-color: #fef2f2; border-left: 5px solid #ef4444; padding: 1.5rem; border-radius: 8px;">
                            <h2 style="color: #b91c1c; margin-top:0;">🛑 Clinician Alert: Flag for Follow-up (High Risk)</h2>
                            <p style="color: #991b1b; font-size:1.1rem; margin:0;">
                                The risk indicator model identifies elevated risk markers ({prob_risk*100:.1f}% score). Clinical review is required.
                            </p>
                        </div>
                        """, unsafe_allow_html=True)
                    else:
                        st.markdown(f"""
                        <div style="background-color: #f0fdf4; border-left: 5px solid #22c55e; padding: 1.5rem; border-radius: 8px;">
                            <h2 style="color: #15803d; margin-top:0;">✅ Clinician Note: Low Risk</h2>
                            <p style="color: #166534; font-size:1.1rem; margin:0;">
                                The risk indicator model identifies baseline risk markers ({prob_risk*100:.1f}% score). Standard follow-up is sufficient.
                            </p>
                        </div>
                        """, unsafe_allow_html=True)
                    
                    st.markdown("<br>", unsafe_allow_html=True)
                    st.markdown("### 🔑 Risk Factor Contributions (Explainable AI)")
                    contrib_elements = []
                    for name, val in contributions:
                        sign = "+" if val >= 0 else ""
                        color = "#ef4444" if val >= 0 else "#22c55e"
                        contrib_elements.append(f"<span style='color: {color}; font-weight: 600;'>{name}: {sign}{val:.2f}</span>")
                    st.markdown(f"<div style='background-color: #f8fafc; padding: 1rem; border-radius: 8px; border: 1px solid #e2e8f0; line-height: 1.6;'>{' &nbsp;•&nbsp; '.join(contrib_elements)}</div>", unsafe_allow_html=True)
                    
                    st.markdown("<br>", unsafe_allow_html=True)
                    st.markdown("### 💡 Tailored Clinical Guidance:")
                    for guide in guidelines:
                        st.markdown(guide)
                    
                    # DOWNLOAD REPORT BUTTON
                    xai_report_text = ", ".join([f"{name}: {'+' if val >= 0 else ''}{val:.2f}" for name, val in contributions])
                    whr = waist / hip if hip > 0 else 0.0
                    if whr > 0.85:
                        whr_report_line = f"Waist-Hip Ratio:     {whr:.2f} ⚠️ ELEVATED (threshold: >0.85)"
                    else:
                        whr_report_line = f"Waist-Hip Ratio:     {whr:.2f} ✓ Within normal range"
                        
                    model_meta = {}
                    if metrics_data is not None:
                        model_meta = metrics_data.get("meta", {})
                    
                    cv_auc = model_meta.get("best_cv_roc_auc", "N/A")
                    if isinstance(cv_auc, (int, float)):
                        cv_auc_str = f"{cv_auc:.4f}"
                    else:
                        cv_auc_str = str(cv_auc)
                    best_model_name = model_meta.get("best_model_name", "RandomForest")
                    
                    report_content = f"""======================================================
🩺 NFHS-5 METABOLIC RISK STRATIFICATION REPORT
Generated by: PySpark ML Pipeline (NFHS-5 Model)
Reviewing Clinician: {clinician_id.strip()}
Dataset Source: NFHS-5 (DHS-VII) — Combined Recode
======================================================
PATIENT MEASUREMENTS:
- Systolic BP:         {systolic_bp} mmHg
- Diastolic BP:        {diastolic_bp} mmHg
- BMI:                 {bmi:.1f} kg/m²
- Waist Circumference: {waist} cm
- Hip Circumference:   {hip} cm
- {whr_report_line}
- Age:                 {age} Years
- Residence:           {"Urban" if urban_rural == 1 else "Rural"}
- Wealth Quintile:     {wealth_index} / 5  (1=Poorest, 5=Richest)

------------------------------------------------------
RISK OUTCOME:
- Clinician Alert Level: {"FLAG FOR FOLLOW-UP" if pred_label == 1 else "LOW RISK"}
- Risk Probability Score: {prob_risk * 100:.2f}%
- Model: {best_model_name} Pipeline (CV ROC-AUC: {cv_auc_str})
- Imputation: Median imputation applied for null/missing vitals.

------------------------------------------------------
RISK FACTOR CONTRIBUTIONS (XAI):
Note: Contributions are heuristic approximations (z-score × global feature importance), not true SHAP values. Treat as directional guidance only. See KNOWN_LIMITATIONS.md.
{xai_report_text}

------------------------------------------------------
CLINICAL GUIDANCE & ACTIONABLE INSIGHTS:
{chr(10).join(guidelines)}
======================================================
"""
                    st.download_button(
                        label="📥 Download Clinician Review Report",
                        data=report_content,
                        file_name=f"patient_report_{int(time.time())}.txt",
                        mime="text/plain"
                    )
                        
                with res_col2:
                    # Plotly Gauge Chart for Risk Probability
                    fig_gauge = go.Figure(go.Indicator(
                        mode = "gauge+number",
                        value = prob_risk * 100,
                        domain = {'x': [0, 1], 'y': [0, 1]},
                        title = {'text': "Calculated Risk Probability (%)", 'font': {'size': 20}},
                        gauge = {
                            'axis': {'range': [None, 100], 'tickwidth': 1, 'tickcolor': "darkblue"},
                            'bar': {'color': "#1e3c72"},
                            'bgcolor': "white",
                            'borderwidth': 2,
                            'bordercolor': "gray",
                            'steps': [
                                {'range': [0, 35], 'color': '#d1fae5'},
                                {'range': [35, 70], 'color': '#fef3c7'},
                                {'range': [70, 100], 'color': '#fee2e2'}
                            ],
                            'threshold': {
                                'line': {'color': "red", 'width': 4},
                                'thickness': 0.75,
                                'value': 70
                            }
                        }
                    ))
                    
                    fig_gauge.update_layout(
                        paper_bgcolor="rgba(0,0,0,0)",
                        plot_bgcolor="rgba(0,0,0,0)",
                        margin=dict(t=30, b=10, l=10, r=10),
                        height=300
                    )
                    
                    st.plotly_chart(fig_gauge, use_container_width=True)

# ----------------- 4. Live EHR Patient Stream Page (EXTRA!) -----------------

elif page == "📡 Live EHR Patient Stream":
    st.markdown('<div class="main-header"><h1>📡 Real-Time EHR Patient Stream Monitor</h1><p>Simulating patient arrivals and running risk stratification checks for clinician review using Structured Spark Pipelines</p></div>', unsafe_allow_html=True)
    
    st.markdown("""
    This simulator models real-time patient vital signs streaming from hospital emergency units or EHR feeds. 
    Incoming patient measurements are processed instantly by the serialized PySpark ML Pipeline to stratify risk indicators.
    """)
    
    # Check if model exists
    if not os.path.exists("models/best_spark_model"):
        st.error("🚨 Trained Spark Model Pipeline not found! Run training first.")
    else:
        # Load Spark & Model (cached resource)
        spark_sess, model = get_spark_and_model()
        
        # Stream control buttons
        col_btn1, col_btn2 = st.columns([1, 4])
        with col_btn1:
            run_stream = st.checkbox("📡 Connect to EHR Feed & Run Stream", value=False)
        
        # Display structures
        metric_area = st.empty()
        chart_area = st.empty()
        table_area = st.empty()
        
        # We store streaming history in session_state to avoid losing it on rerun
        if 'stream_history' not in st.session_state:
            st.session_state['stream_history'] = []
            
        if run_stream:
            # Schema and impute_cols loaded from configuration
            
            while run_stream:
                # 1. Generate realistic patient vitals with random noise
                # Draw healthy or high-risk patients
                is_high_risk = np.random.choice([True, False], p=[0.30, 0.70])
                
                # --- NFHS-5 vital sign simulation — distributions from nfhs5_preprocess.py output ---
                if is_high_risk:
                    # Hypertensive / overweight / lower-wealth profile
                    sbp_val   = int(max(70,   min(220, np.random.normal(145, 18))))
                    dbp_val   = int(max(40,   min(130, np.random.normal(92,  10))))
                    bmi_val   = round(float(max(12.0, min(55.0, np.random.normal(27.5, 4.5)))), 1)
                    waist_val = int(max(40,   min(150, np.random.normal(88,  10))))
                    hip_val   = int(max(50,   min(160, np.random.normal(98,   8))))
                    age_val   = int(np.random.randint(35, 55))
                    ur_val    = int(np.random.choice([1, 2], p=[0.35, 0.65]))   # mostly rural
                    wi_val    = int(np.random.choice([1, 2, 3], p=[0.40, 0.35, 0.25]))  # lower wealth
                else:
                    # Normotensive / healthy-weight / baseline profile
                    sbp_val   = int(max(70,   min(220, np.random.normal(118, 15))))
                    dbp_val   = int(max(40,   min(130, np.random.normal(78,  10))))
                    bmi_val   = round(float(max(12.0, min(55.0, np.random.normal(21.8, 3.5)))), 1)
                    waist_val = int(max(40,   min(150, np.random.normal(72,   8))))
                    hip_val   = int(max(50,   min(160, np.random.normal(92,   7))))
                    age_val   = int(np.random.randint(15, 35))
                    ur_val    = int(np.random.choice([1, 2], p=[0.25, 0.75]))   # mostly rural
                    wi_val    = int(np.random.choice([3, 4, 5], p=[0.40, 0.35, 0.25]))  # middle+ wealth
                
                # Make NFHS-5 row record (schema keys must match SCHEMA StructType)
                raw_record = {
                    "shb18s": float(sbp_val),
                    "shb18d": float(dbp_val),
                    "bmi":    float(bmi_val),
                    "s305":   float(waist_val),
                    "s306":   float(hip_val),
                    "v012":   int(age_val),
                    "v025":   int(ur_val),
                    "v190":   int(wi_val),
                }
                
                # Impute: replace physiologically impossible 0s with None
                NFHS5_IMPUTE_COLS_STREAM = ["shb18s", "shb18d", "bmi", "s305", "s306"]
                cleaned_rec = {}
                for col_name, val in raw_record.items():
                    if col_name in NFHS5_IMPUTE_COLS_STREAM and val == 0:
                        cleaned_rec[col_name] = None
                    else:
                        cleaned_rec[col_name] = val
                        
                # Fill missing SCHEMA fields with None
                full_rec = {}
                for field in SCHEMA.fields:
                    c_name = field.name
                    if c_name in cleaned_rec:
                        full_rec[c_name] = cleaned_rec[c_name]
                    else:
                        full_rec[c_name] = None
                        
                # Create Spark DataFrame and run prediction
                patient_spark_df = spark_sess.createDataFrame([full_rec], schema=SCHEMA)
                transformed_preds = model.transform(patient_spark_df)
                result_first = transformed_preds.select("prediction", *["probability" if "probability" in transformed_preds.columns else "prediction"]).first()
                
                lbl = int(result_first["prediction"])
                prob = float(result_first["probability"][1]) if "probability" in transformed_preds.columns else float(lbl)
                
                # Save to streaming history (display NFHS-5 columns)
                stream_record = {
                    "Patient ID":   f"PT-{np.random.randint(1000, 9999)}",
                    "Time":         pd.Timestamp.now().strftime("%H:%M:%S"),
                    "Systolic BP":  sbp_val,
                    "Diastolic BP": dbp_val,
                    "BMI":          bmi_val,
                    "Age":          age_val,
                    "Wealth Index": wi_val,
                    "Risk Score":   round(prob * 100, 1),
                    "Review Flag":  "FLAG FOR FOLLOW-UP" if lbl == 1 else "LOW RISK"
                }
                
                # Prepend to display latest first
                st.session_state['stream_history'].insert(0, stream_record)
                
                # Limit history to 20
                if len(st.session_state['stream_history']) > 20:
                    st.session_state['stream_history'].pop()
                    
                # 2. Render Live Metrics in Metric Card Area
                history_df = pd.DataFrame(st.session_state['stream_history'])
                total_streamed = len(history_df)
                positives_streamed = len(history_df[history_df["Review Flag"] == "FLAG FOR FOLLOW-UP"])
                pct_positives = (positives_streamed / total_streamed) * 100 if total_streamed > 0 else 0.0
                
                with metric_area.container():
                    col_kpi1, col_kpi2, col_kpi3 = st.columns(3)
                    with col_kpi1:
                        st.markdown(f'<div class="metric-card"><div class="metric-value">{total_streamed}</div><div class="metric-label">Vitals Transmitted</div></div>', unsafe_allow_html=True)
                    with col_kpi2:
                        st.markdown(f'<div class="metric-card"><div class="metric-value">{pct_positives:.1f}%</div><div class="metric-label">Alert Flag Rate</div></div>', unsafe_allow_html=True)
                    with col_kpi3:
                        st.markdown(f'<div class="metric-card"><div class="metric-value">{stream_record["Risk Score"]}%</div><div class="metric-label">Latest Patient Risk</div></div>', unsafe_allow_html=True)
                
                # 3. Render Risk Trend Line Chart
                with chart_area.container():
                    # Reverse history for logical timeline left-to-right plotting
                    timeline_df = history_df.iloc[::-1].copy()
                    fig_trend = px.line(
                        timeline_df,
                        x="Time",
                        y="Risk Score",
                        markers=True,
                        line_shape="linear",
                        title="Live Patient Risk Stream Timeline",
                        labels={"Risk Score": "Risk Score (%)", "Time": "Feed Time"}
                    )
                    fig_trend.update_layout(
                        yaxis_range=[0, 100],
                        plot_bgcolor="rgba(0,0,0,0)",
                        paper_bgcolor="rgba(0,0,0,0)"
                    )
                    st.plotly_chart(fig_trend, use_container_width=True)
                
                # 4. Render Table
                with table_area.container():
                    st.markdown("### 📋 Live Ingested Patients Feed")
                    st.dataframe(history_df, use_container_width=True, hide_index=True)
                    
                # Pause for 2 seconds to simulate network ingestion delay
                time.sleep(2.0)
                
        else:
            if st.session_state['stream_history']:
                st.info("EHR connection paused. Checking latest feed state.")
                history_df = pd.DataFrame(st.session_state['stream_history'])
                st.dataframe(history_df, use_container_width=True, hide_index=True)
            else:
                st.info("💡 Connect to the EHR feed using the checkbox above to begin streaming data.")
