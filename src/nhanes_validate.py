"""
src/nhanes_validate.py
-----------------------
External validation of the NFHS-5 trained model on NHANES 2017-2020
pre-pandemic data. Zero retraining — inference only.

DESIGN:
  - Loads the best Spark model saved at models/best_spark_model/
  - Constructs a Spark DataFrame from dataset/nhanes_processed.csv
    aligned to the NFHS-5 feature schema (NFHS5_FEATURE_COLS)
  - Runs prediction; reports ROC-AUC, F1, precision, recall,
    confusion matrix (aggregate counts only), and a generalisation gap

FEATURE ALIGNMENT:
  NHANES variables present (mapped during preprocessing):
    shb18s, shb18d, bmi, s305, s306, waist_hip_ratio, v012, v025, v190, sex
  Absent from NHANES (imputed by Spark Imputer using training-set medians):
    shb53, shb54, shb73  (timing context — women's H04 module only)
    s731a-s731i          (dietary frequency — no NHANES equivalent)
    s708, s711, s720, v463z  (tobacco/alcohol — not in this NHANES extract)
  NOTE: The Spark Imputer in the saved pipeline was fit on NFHS-5 training
  data. Its median values will be applied to all NHANES rows with null
  lifestyle/timing features. This is the correct behaviour for deployment.

GENERALISATION GAP INTERPRETATION:
  If NHANES AUC < NFHS-5 CV AUC, the gap reflects:
    (a) Distribution shift: Indian vs US population
    (b) Measurement shift: random vs fasting glucose in label
    (c) Feature shift: lifestyle/timing features absent in NHANES
    (d) Outcome definition shift: 140 random vs 126 fasting thresholds
  These are all expected and documented below.

PRIVACY RULES:
  - No individual rows or cell values printed. Aggregate only.
  - nhanes_processed.csv is gitignored (local only).

Usage:
    python3 src/nhanes_validate.py
"""

import os
import sys
import json

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Spark imports
# ---------------------------------------------------------------------------
if os.path.isdir("/opt/homebrew/opt/openjdk@17/libexec/openjdk.jdk/Contents/Home"):
    os.environ["JAVA_HOME"] = "/opt/homebrew/opt/openjdk@17/libexec/openjdk.jdk/Contents/Home"
elif os.path.isdir("/usr/local/opt/openjdk@17/libexec/openjdk.jdk/Contents/Home"):
    os.environ["JAVA_HOME"] = "/usr/local/opt/openjdk@17/libexec/openjdk.jdk/Contents/Home"
else:
    os.environ.setdefault("JAVA_HOME", "/Library/Java/JavaVirtualMachines/jdk-17.jdk/Contents/Home")

from pyspark.sql import SparkSession
from pyspark.ml import PipelineModel
from pyspark.ml.evaluation import (
    BinaryClassificationEvaluator,
    MulticlassClassificationEvaluator,
)
from pyspark.sql import functions as F
from pyspark.sql.types import (
    StructType, StructField,
    DoubleType, IntegerType,
)

# ---------------------------------------------------------------------------
# Project imports
# ---------------------------------------------------------------------------
sys.path.insert(0, ".")
from src.spark_pipeline import NFHS5_FEATURE_COLS, NFHS5_FEATURE_NAMES

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
NHANES_CSV      = "dataset/nhanes_processed.csv"
MODEL_PATH      = "models/best_spark_model"
COMPARISON_JSON = "data/processed/model_comparison.json"
LABEL_COL       = "outcome"
PRED_COL        = "prediction"
RAW_COL         = "rawPrediction"

# NFHS-5 baseline CV AUC from July 15 training (8-feature model)
# Updated after timing+lifestyle retrain when that result is available.
NFHS5_BASELINE_CV_AUC = 0.6455   # RandomForest CV AUC from model_comparison.json

# Features that NHANES provides (present in nhanes_processed.csv)
NHANES_AVAILABLE_FEATURES = {
    "shb18s_imputed", "shb18d_imputed",
    "bmi_imputed",
    "s305_imputed", "s306_imputed",
    "v012", "v025", "v190",
    # waist_hip_ratio derived inside the pipeline from s305/s306
}

# Features absent from NHANES — will be imputed by the pipeline
NHANES_ABSENT_FEATURES = {
    "shb53_imputed", "shb54_imputed", "shb73_imputed",   # timing context
    "s731a_imputed", "s731b_imputed", "s731c_imputed",   # dietary
    "s731d_imputed", "s731e_imputed", "s731f_imputed",
    "s731g_imputed", "s731h_imputed", "s731i_imputed",
    "s708_imputed", "s711_imputed", "s720_imputed",      # tobacco/alcohol
    "v463z_imputed",
}


# ===========================================================================
# SECTION 1: Spark session
# ===========================================================================
def get_spark() -> SparkSession:
    return (
        SparkSession.builder
        .master("local[2]")
        .appName("NHANES_Validate")
        .config("spark.driver.memory",              "6g")
        .config("spark.driver.maxResultSize",       "2g")
        .config("spark.network.timeout",            "600s")
        .config("spark.executor.heartbeatInterval", "120s")
        .config("spark.sql.shuffle.partitions",     "8")
        .getOrCreate()
    )


# ===========================================================================
# SECTION 2: Load NHANES CSV and build Spark DataFrame
# ===========================================================================
def build_spark_df(spark: SparkSession) -> "pyspark.sql.DataFrame":
    """
    Reads nhanes_processed.csv into pandas, fills absent NFHS-5 features
    with NaN (the saved Imputer will handle them), then converts to Spark.
    PRIVACY: no individual values printed.
    """
    print("\n[1/4] Loading NHANES processed CSV...")
    if not os.path.isfile(NHANES_CSV):
        print(f"  [ERROR] {NHANES_CSV} not found. Run nhanes_preprocess.py first.")
        sys.exit(1)

    df_pd = pd.read_csv(NHANES_CSV)
    total = len(df_pd)
    print(f"  Loaded: {total:,} rows x {df_pd.shape[1]} cols")

    # The saved pipeline expects the raw (pre-imputed) column names:
    # e.g. "shb18s" (not "shb18s_imputed" — imputation happens inside pipeline)
    # Map output CSV names back to the imputer-input names.
    raw_feature_cols = {
        "shb18s", "shb18d", "bmi", "s305", "s306",
        "v012", "v025", "v190", "sex",
        # absent — will be added as NaN below:
        "shb53", "shb54", "shb73",
        "s731a", "s731b", "s731c", "s731d", "s731e",
        "s731f", "s731g", "s731h", "s731i",
        "s708", "s711", "s720", "v463z",
    }

    # Add absent columns as NaN — the Spark pipeline Imputer will fill them
    absent_added = []
    for col in raw_feature_cols:
        if col not in df_pd.columns:
            df_pd[col] = np.nan
            absent_added.append(col)
    print(f"  Added {len(absent_added)} absent NFHS-5 columns as NaN "
          f"(will be median-imputed by saved pipeline):")
    for c in sorted(absent_added):
        print(f"    {c}")

    # Ensure numeric types
    for col in raw_feature_cols:
        df_pd[col] = pd.to_numeric(df_pd[col], errors="coerce").astype(float)
    df_pd[LABEL_COL] = df_pd[LABEL_COL].astype(float)

    # Build Spark schema — all features as DoubleType, label as DoubleType
    fields = [StructField(LABEL_COL, DoubleType(), True)]
    for col in raw_feature_cols:
        fields.append(StructField(col, DoubleType(), True))

    keep_cols = [LABEL_COL] + list(raw_feature_cols)
    df_pd_out = df_pd[[c for c in keep_cols if c in df_pd.columns]].copy()

    schema = StructType([
        f for f in fields if f.name in df_pd_out.columns
    ])

    sdf = spark.createDataFrame(df_pd_out, schema=schema)
    print(f"\n  Spark DataFrame: {sdf.count():,} rows  "
          f"({sdf.columns.__len__()} cols)")
    return sdf


# ===========================================================================
# SECTION 3: Load model and run inference
# ===========================================================================
def run_inference(spark: SparkSession, sdf) -> tuple:
    """
    Loads the saved PipelineModel and transforms the NHANES Spark DataFrame.
    Returns (predictions_sdf, model).
    PRIVACY: no individual rows returned to caller.
    """
    print(f"\n[2/4] Loading saved model from {MODEL_PATH}...")
    if not os.path.isdir(MODEL_PATH):
        print(f"  [ERROR] {MODEL_PATH} not found. Train the model first.")
        sys.exit(1)

    model = PipelineModel.load(MODEL_PATH)
    print("  Model loaded successfully.")

    # Check last stage type (classifier name)
    last_stage = model.stages[-1]
    model_type = type(last_stage).__name__
    print(f"  Model type: {model_type}")

    print("\n[3/4] Running inference on NHANES data...")
    predictions = model.transform(sdf)
    n_pred = predictions.count()
    print(f"  Predictions generated: {n_pred:,} rows")
    return predictions, model


# ===========================================================================
# SECTION 4: Evaluate and report
# ===========================================================================
def evaluate_and_report(predictions, model):
    """
    Computes evaluation metrics (aggregate only) and prints the
    generalisation gap report. No individual prediction values printed.
    """
    print("\n[4/4] Computing evaluation metrics...")

    # Evaluators
    eval_roc  = BinaryClassificationEvaluator(
        labelCol=LABEL_COL, rawPredictionCol=RAW_COL,
        metricName="areaUnderROC"
    )
    eval_pr   = BinaryClassificationEvaluator(
        labelCol=LABEL_COL, rawPredictionCol=RAW_COL,
        metricName="areaUnderPR"
    )
    eval_acc  = MulticlassClassificationEvaluator(
        labelCol=LABEL_COL, predictionCol=PRED_COL, metricName="accuracy"
    )
    eval_f1   = MulticlassClassificationEvaluator(
        labelCol=LABEL_COL, predictionCol=PRED_COL, metricName="f1"
    )
    eval_prec = MulticlassClassificationEvaluator(
        labelCol=LABEL_COL, predictionCol=PRED_COL, metricName="weightedPrecision"
    )
    eval_rec  = MulticlassClassificationEvaluator(
        labelCol=LABEL_COL, predictionCol=PRED_COL, metricName="weightedRecall"
    )

    roc_auc   = eval_roc.evaluate(predictions)
    pr_auc    = eval_pr.evaluate(predictions)
    accuracy  = eval_acc.evaluate(predictions)
    f1        = eval_f1.evaluate(predictions)
    precision = eval_prec.evaluate(predictions)
    recall    = eval_rec.evaluate(predictions)

    # Confusion matrix (aggregate counts only — no respondent data)
    cm = (
        predictions
        .groupBy(F.col(LABEL_COL).cast("int").alias("actual"),
                 F.col(PRED_COL).cast("int").alias("predicted"))
        .count()
        .collect()
    )
    cm_dict = {(int(r["actual"]), int(r["predicted"])): int(r["count"])
               for r in cm}
    tp = cm_dict.get((1, 1), 0)
    tn = cm_dict.get((0, 0), 0)
    fp = cm_dict.get((0, 1), 0)
    fn = cm_dict.get((1, 0), 0)
    total = tp + tn + fp + fn

    # Load NFHS-5 baseline from comparison JSON
    nfhs5_cv_auc  = NFHS5_BASELINE_CV_AUC
    nfhs5_test_auc = None
    model_name    = "unknown"
    if os.path.isfile(COMPARISON_JSON):
        with open(COMPARISON_JSON) as f:
            comp = json.load(f)
        meta = comp.get("meta", {})
        model_name     = meta.get("best_model_name", "unknown")
        nfhs5_test_auc = meta.get("best_roc_auc", None)
        nfhs5_cv_auc   = meta.get("best_cv_roc_auc", NFHS5_BASELINE_CV_AUC)

    gap_vs_cv   = roc_auc - nfhs5_cv_auc
    gap_vs_test = roc_auc - nfhs5_test_auc if nfhs5_test_auc else None

    # Recover feature importances if RandomForest/GBT
    importances = None
    last_stage  = model.stages[-1]
    if hasattr(last_stage, "featureImportances"):
        importances = last_stage.featureImportances.toArray()

    # -----------------------------------------------------------------------
    # Print report (aggregate only)
    # -----------------------------------------------------------------------
    sep = "=" * 72
    print(f"\n{sep}")
    print("NHANES EXTERNAL VALIDATION REPORT")
    print("NFHS-5 MODEL -> NHANES 2017-2020 (zero retraining)")
    print("No individual respondent data below.")
    print(sep)

    print(f"\n[1] NFHS-5 BASELINE (training domain)")
    print(f"    Model:             {model_name}")
    print(f"    CV ROC-AUC:        {nfhs5_cv_auc:.4f}")
    if nfhs5_test_auc:
        print(f"    Test ROC-AUC:      {nfhs5_test_auc:.4f}")

    print(f"\n[2] NHANES VALIDATION METRICS (external domain)")
    print(f"    ROC-AUC:           {roc_auc:.4f}")
    print(f"    PR-AUC:            {pr_auc:.4f}")
    print(f"    Accuracy:          {accuracy:.4f}")
    print(f"    F1-Score:          {f1:.4f}")
    print(f"    Weighted Precision:{precision:.4f}")
    print(f"    Weighted Recall:   {recall:.4f}")

    print(f"\n[3] GENERALISATION GAP")
    print(f"    NFHS-5 CV  AUC:    {nfhs5_cv_auc:.4f}")
    print(f"    NHANES test AUC:   {roc_auc:.4f}")
    print(f"    Gap (NHANES - CV): {gap_vs_cv:+.4f}  "
          f"({'BETTER' if gap_vs_cv > 0 else 'WORSE'} on NHANES)")
    if gap_vs_test is not None:
        print(f"    Gap (vs test):     {gap_vs_test:+.4f}")
    print()
    print("    Gap decomposition (expected sources):")
    print("      (a) Population shift:  Indian NFHS-5 vs US NHANES population")
    print("      (b) Measurement shift: auscultatory BP (NFHS-5) vs oscillometric (NHANES)")
    print("      (c) Outcome shift:     random glucose >=140 vs fasting >=126")
    print("      (d) Feature shift:     timing/lifestyle vars absent => median-imputed")

    print(f"\n[4] CONFUSION MATRIX (aggregate counts only)")
    print(f"    Total predictions: {total:,}")
    print(f"    TP (correctly predicted diabetic):     {tp:,}  ({tp/max(total,1)*100:.1f}%)")
    print(f"    TN (correctly predicted non-diabetic): {tn:,}  ({tn/max(total,1)*100:.1f}%)")
    print(f"    FP (false alarm — predicted diabetic): {fp:,}  ({fp/max(total,1)*100:.1f}%)")
    print(f"    FN (missed diabetic):                  {fn:,}  ({fn/max(total,1)*100:.1f}%)")
    sens  = tp / max(tp + fn, 1)
    spec  = tn / max(tn + fp, 1)
    ppv   = tp / max(tp + fp, 1)
    npv   = tn / max(tn + fn, 1)
    print(f"    Sensitivity (recall):  {sens:.4f}")
    print(f"    Specificity:           {spec:.4f}")
    print(f"    PPV (precision):       {ppv:.4f}")
    print(f"    NPV:                   {npv:.4f}")

    if importances is not None and len(importances) == len(NFHS5_FEATURE_NAMES):
        print(f"\n[5] FEATURE IMPORTANCES (from NFHS-5 trained model)")
        print("    Note: importances are fixed — they reflect NFHS-5 training,")
        print("    not the NHANES domain. This shows what the model 'looks at'.")
        imp_pairs = sorted(
            zip(NFHS5_FEATURE_NAMES, importances),
            key=lambda x: x[1], reverse=True
        )
        print(f"    {'Feature':<30} {'Importance':>12}")
        print(f"    {'-'*30} {'-'*12}")
        for feat, imp in imp_pairs:
            bar = "█" * int(imp * 50)
            print(f"    {feat:<30} {imp:>12.4f}  {bar}")
        print()
        wealth_imp = dict(imp_pairs).get("Wealth Index", None)
        if wealth_imp is not None:
            print(f"    Wealth Index importance: {wealth_imp:.4f}  "
                  f"({'< 0.10 target met' if wealth_imp < 0.10 else '> 0.10 IPW target not met'})")

    print(f"\n[6] METHODOLOGICAL CAVEATS")
    print("    1. Glucose threshold mismatch: 126 mg/dL fasting (NHANES) vs")
    print("       140 mg/dL random (NFHS-5). This is the largest single")
    print("       source of outcome non-comparability.")
    print("    2. Lifestyle features (diet, tobacco, alcohol) all median-imputed")
    print("       for NHANES. Their NFHS-5-derived median values may not reflect")
    print("       US population lifestyle patterns.")
    print("    3. BP measurement protocol differs: oscillometric vs auscultatory")
    print("       readings tend to differ by ~2-5 mmHg systematically.")
    print("    4. BMI: direct measure in NHANES vs derived from ha40 (÷100) in NFHS-5.")
    print("       Both are kg/m² post-processing; no conversion needed.")
    print("    5. Urban/rural (v025) set to 1 for all NHANES rows — no variance.")
    print("       This feature will be non-informative for NHANES predictions.")

    print(f"\n{sep}")
    print("END OF REPORT — no respondent-level data printed.")
    print(sep)


# ===========================================================================
# Entry point
# ===========================================================================
if __name__ == "__main__":
    print("=" * 72)
    print("NHANES EXTERNAL VALIDATION")
    print("=" * 72)

    spark = get_spark()
    try:
        sdf              = build_spark_df(spark)
        predictions, mdl = run_inference(spark, sdf)
        evaluate_and_report(predictions, mdl)
    finally:
        spark.stop()
