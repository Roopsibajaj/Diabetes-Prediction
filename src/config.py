from pyspark.sql.types import StructType, StructField, DoubleType, IntegerType

# ---------------------------------------------------------------------------
# NFHS-5 (DHS-VII) Variable Mapping — confirmed from IAIR7E.DCF
# ---------------------------------------------------------------------------
# Source variable notes:
#   shb74   Glucose level (mg/dL) — raw reading; outcome threshold TBD
#   shb18s  First systolic BP reading (mmHg)
#   shb18d  First diastolic BP reading (mmHg)
#   ha40    Body Mass Index × 100 (integer); divide by 100 during preprocessing
#   s305    Waist circumference (cm)
#   s306    Hip circumference (cm)
#   waist_hip_ratio  Derived: s305 / s306 — computed in spark_pipeline.py
#   v012    Age of respondent (integer years)
#   v025    Urban/rural residence (1 = urban, 2 = rural)
#   v190    Wealth index quintile (1 = poorest … 5 = richest)
#   sex     Fixed to 1 (female) for women's recode; placeholder for merge
#           with men's recode (hb2/hb3/hb40) in a future combined analysis
#
# Outcome variable — OPEN QUESTION (see DATA_MIGRATION.md):
#   All three label signals confirmed present in data:
#     shb74  → raw glucose reading (WHO 2019 threshold rule)
#     shb57  → currently taking diabetes medication
#     shb56  → self-reported / doctor-diagnosed high blood glucose
#   One composite definition must be chosen and documented before training.
#   "outcome" column is computed in spark_pipeline.py during preprocessing.
# ---------------------------------------------------------------------------

# Raw source columns that may carry physiological sentinel zeros/missing
# values and require median imputation before modelling.
# ha40 is included because values 9996/9997/9998/9999 encode special cases
# and must be null-replaced before the ÷100 conversion.
IMPUTE_COLS = [
    "shb18s",  # Systolic BP (first reading)
    "shb18d",  # Diastolic BP (first reading)
    "bmi",     # BMI (pre-computed float in nfhs5_preprocess.py; nulls = not measured)
    "s305",    # Waist circumference
    "s306",    # Hip circumference
    # NOTE: shb74 (glucose) excluded — it is an outcome proxy, not a model input feature.
    # NOTE: ha40 excluded — converted to bmi (÷100) in nfhs5_preprocess.py before inference.
]

# Features fed into the VectorAssembler after imputation and derived-feature
# engineering.  Categorical variables (v025, v190) are treated as ordinal
# integers here; add StringIndexer + OneHotEncoder stages in spark_pipeline.py
# if one-hot encoding is preferred.
# NOTE: waist_hip_ratio is derived from s305/s306 in spark_pipeline.py and
# is NOT present in the raw source file.
FEATURE_COLS = [
    "shb74_imputed",          # Glucose level (imputed)
    "shb18s_imputed",         # Systolic BP (imputed)
    "shb18d_imputed",         # Diastolic BP (imputed)
    "bmi",                    # BMI after ÷100 conversion (from ha40_imputed)
    "s305_imputed",           # Waist circumference (imputed)
    "s306_imputed",           # Hip circumference (imputed)
    "waist_hip_ratio",        # Derived: s305 / s306
    "v012",                   # Age
    "v025",                   # Urban/rural (ordinal: 1 urban, 2 rural)
    "v190",                   # Wealth index quintile (ordinal: 1–5)
]

# User-facing display names corresponding to FEATURE_COLS (in order).
# Used in UI contribution breakdowns, API explanation payloads, and charts.
# NOTE: Glucose Level (shb74) excluded — outcome label is derived from it
#       (near-circular predictor). See GLUCOSE EXCLUSION in spark_pipeline.py.
# NOTE: Waist-Hip Ratio excluded — redundant with Waist + Hip individually
#       (0.017 importance; collinear noise). 8 features remain.
# NOTE: For the NFHS-5 pipeline the authoritative feature name list is
#       NFHS5_FEATURE_NAMES in spark_pipeline.py (25 features including
#       lifestyle and glucose timing context variables shb53/shb54/shb73).
#       This FEATURE_NAMES list is the legacy 8-feature Pima-dataset schema
#       kept for backward-compat with the Streamlit UI and FastAPI schema.
FEATURE_NAMES = [
    "Systolic BP",
    "Diastolic BP",
    "BMI",
    "Waist Circumference",
    "Hip Circumference",
    "Age",
    "Urban/Rural",
    "Wealth Index",
]

# ---------------------------------------------------------------------------
# Inference schema — single-record layout accepted by the Streamlit UI and
# FastAPI /predict endpoint.  Matches FEATURE_COLS inputs (post-engineering).
# NOTE: waist_hip_ratio is NOT in this schema — it is derived inside the
# pipeline from s305 + s306, so callers supply raw waist/hip values only.
# ---------------------------------------------------------------------------
SCHEMA = StructType([
    StructField("shb18s",  DoubleType(),  True),   # Systolic BP (1st reading)
    StructField("shb18d",  DoubleType(),  True),   # Diastolic BP (1st reading)
    StructField("bmi",     DoubleType(),  True),   # BMI (pre-divided ÷100 in preprocessing)
    StructField("s305",    DoubleType(),  True),   # Waist circumference (cm)
    StructField("s306",    DoubleType(),  True),   # Hip circumference (cm)
    StructField("v012",    IntegerType(), True),   # Age (years)
    StructField("v025",    IntegerType(), True),   # Urban/rural (1=urban, 2=rural)
    StructField("v190",    IntegerType(), True),   # Wealth index quintile (1=poorest, 5=richest)
    StructField("sex",     IntegerType(), True),   # Sex (0=Female, 1=Male)
    # Timing and lifestyle variables (added for 24-feature model compatibility)
    StructField("shb53",   DoubleType(),  True),   # Time since last ate (hours)
    StructField("shb54",   DoubleType(),  True),   # Time since last drank (hours)
    StructField("shb73",   DoubleType(),  True),   # Time of reading (hhmm)
    StructField("s731a",   DoubleType(),  True),   # Diet: Milk/Curd
    StructField("s731b",   DoubleType(),  True),   # Diet: Pulses
    StructField("s731c",   DoubleType(),  True),   # Diet: Dark Green Veg
    StructField("s731d",   DoubleType(),  True),   # Diet: Fruits
    StructField("s731e",   DoubleType(),  True),   # Diet: Eggs
    StructField("s731f",   DoubleType(),  True),   # Diet: Fish
    StructField("s731g",   DoubleType(),  True),   # Diet: Chicken/Meat
    StructField("s731h",   DoubleType(),  True),   # Diet: Fried Food
    StructField("s731i",   DoubleType(),  True),   # Diet: Aerated Drinks
    StructField("s708",    DoubleType(),  True),   # Tobacco: Bidi Smoking
    StructField("s711",    DoubleType(),  True),   # Tobacco: Other Use
    StructField("s720",    DoubleType(),  True),   # Alcohol Use
    StructField("v463z",   DoubleType(),  True),   # No Tobacco (composite)
])
