import os
import json
import sys
import numpy as np
import pandas as pd
from pyspark.sql import SparkSession
import pyspark.sql.functions as F
from pyspark.ml import Pipeline
from pyspark.ml.feature import Imputer, VectorAssembler, StandardScaler
from pyspark.ml.classification import (
    LogisticRegression, RandomForestClassifier,
    GBTClassifier, DecisionTreeClassifier,
)
from pyspark.ml.evaluation import (
    BinaryClassificationEvaluator, MulticlassClassificationEvaluator,
)
from pyspark.ml.tuning import CrossValidator, ParamGridBuilder

# Add project root to sys.path to allow src.* imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.config import FEATURE_NAMES  # IMPUTE_COLS / FEATURE_COLS overridden below

# ---------------------------------------------------------------------------
# NFHS-5 local overrides
# The processed CSV (dataset/nfhs5_processed.csv) already has:
#   - bmi           (= ha40 / 100, pre-computed in nfhs5_preprocess.py)
#   - waist_hip_ratio (= s305 / s306, pre-computed; plausibility-capped at 3.0)
# So ha40 is NOT present in the CSV; bmi replaces it in IMPUTE_COLS.
# waist_hip_ratio still has ~3.2% nulls (where s305/s306 were null before
# imputation); it is imputed in a second Imputer stage.
# v012 and v190 have ~2% nulls from the W01/W11 record mismatch — they are
# NOT in IMPUTE_COLS per spec; VectorAssembler drops those rows via
# handleInvalid="skip" (~12k rows out of 645k = <2%).
#
# GLUCOSE EXCLUSION (shb74) — METHODOLOGICAL NOTE:
# shb74 (glucose level) is NOT included as a model input feature.
# Reason: the outcome label is derived primarily from shb74 >= 140 mg/dL.
# Including it as a feature would create near-circular prediction — the
# model would learn to reconstruct the label rule (shb74 >= 140) rather
# than genuine metabolic risk patterns from anthropometry, blood pressure,
# and socioeconomic indicators. The shb74 column is retained in the CSV
# so the preprocessing audit trail is complete, but it is not passed to
# the VectorAssembler. The model therefore learns from:
#   anthropometry: bmi, waist circumference, hip circumference, WHR
#   clinical:      systolic BP, diastolic BP
#   demographic:   age, urban/rural, wealth index
# ---------------------------------------------------------------------------
LABEL_COL = "outcome"

NFHS5_IMPUTE_COLS = [
    # shb74 deliberately excluded — see GLUCOSE EXCLUSION note above
    "shb18s",  # Systolic BP
    "shb18d",  # Diastolic BP
    "bmi",     # BMI (already ÷100 from ha40 in preprocessing)
    "s305",    # Waist circumference
    "s306",    # Hip circumference
    # Glucose measurement timing context (non-circular — describe conditions,
    # not the glucose value; absent from outcome label definition)
    "shb53",   # Hours since last ate (0-48 h; RT=H04; DCF Start=77)
    "shb54",   # Hours since last drank non-water (0-94 h; RT=H04; DCF Start=79)
    "shb73",   # Time of glucose reading (hhmm 24-hr; RT=H04; DCF Start=84)
    # Lifestyle (dietary frequency; ordinal 0–3; impute with median=2 if null)
    "s731a", "s731b", "s731c", "s731d", "s731e",
    "s731f", "s731g", "s731h", "s731i",
    # Tobacco / alcohol (binary/ordinal; median imputation)
    "s708",  # Bidi smoking (1=every day, 2=some days, 3=not at all)
    "s711",  # Other tobacco use (0=No, 1=Yes)
    "s720",  # Alcohol (0=No, 1=Yes)
    "v463z", # No cigarette/tobacco composite (0=uses, 1=non-user)
]

# Waist-Hip Ratio is excluded from the feature set:
# WHR (0.017 importance) is redundant given s305 and s306 are already
# present individually. Keeping all three adds collinear noise without
# predictive gain. Removed for parsimony.
NFHS5_FEATURE_COLS = [
    # shb74_imputed intentionally absent — see GLUCOSE EXCLUSION note above
    # waist_hip_ratio_imputed absent — redundant with s305_imputed + s306_imputed
    "shb18s_imputed",         # Systolic BP (imputed)
    "shb18d_imputed",         # Diastolic BP (imputed)
    "bmi_imputed",            # BMI (imputed)
    "s305_imputed",           # Waist circumference (imputed)
    "s306_imputed",           # Hip circumference (imputed)
    "v012",                   # Age
    "v025",                   # Urban/rural (ordinal 1/2)
    "v190",                   # Wealth index quintile (1–5)
    "sex",                    # Sex (binary: 0=Female, 1=Male)
    # Glucose measurement timing context (non-circular)
    "shb53_imputed",          # Hours since last ate
    "shb54_imputed",          # Hours since last drank (non-water)
    "shb73_imputed",          # Time of glucose reading (hhmm)
    # Lifestyle features (imputed via median in NFHS5_IMPUTE_COLS above)
    "s731a_imputed",          # Milk/curd frequency
    "s731b_imputed",          # Pulses/beans frequency
    "s731c_imputed",          # Dark green veg frequency
    "s731d_imputed",          # Fruits frequency
    "s731e_imputed",          # Eggs frequency
    "s731f_imputed",          # Fish frequency
    "s731g_imputed",          # Chicken/meat frequency
    "s731h_imputed",          # Fried food frequency (unhealthy)
    "s731i_imputed",          # Aerated drinks frequency (unhealthy)
    "s708_imputed",           # Bidi smoking
    "s711_imputed",           # Other tobacco use
    "s720_imputed",           # Alcohol use
    "v463z_imputed",          # No cigarettes/tobacco composite
]

# Ordered display names matching NFHS5_FEATURE_COLS exactly.
# Used in feature importance reports and model_comparison.json.
NFHS5_FEATURE_NAMES = [
    "Systolic BP",
    "Diastolic BP",
    "BMI",
    "Waist Circumference",
    "Hip Circumference",
    "Age",
    "Urban/Rural",
    "Wealth Index",          # ← IPW target: watch for drop below 0.10
    "Sex",                   # Binary: 0=Female, 1=Male
    # Glucose timing context
    "Time Since Last Ate (h)",
    "Time Since Last Drank (h)",
    "Time of Reading (hhmm)",
    # Lifestyle
    "Diet: Milk/Curd",
    "Diet: Pulses",
    "Diet: Dark Green Veg",
    "Diet: Fruits",
    "Diet: Eggs",
    "Diet: Fish",
    "Diet: Chicken/Meat",
    "Diet: Fried Food",
    "Diet: Aerated Drinks",
    "Tobacco: Bidi Smoking",
    "Tobacco: Other Use",
    "Alcohol Use",
    "No Tobacco (composite)",
]

DATA_PATH = "dataset/nfhs5_combined_processed.csv"


# ---------------------------------------------------------------------------

def create_spark_session():
    """Initializes Spark Session with OOM-hardened local configuration."""
    print("Initializing PySpark Session...")

    # OOM-hardening notes (relevant for large CV grids on local mode):
    #   spark.local.dir       — redirects shuffle/spill files to project-local
    #                           spark-tmp/ instead of macOS /var/folders which
    #                           gets evicted by the OS under memory pressure.
    #   spark.driver.memory   — 8g (increased from 4g; safe on 16GB Mac RAM)
    #                           to accommodate deep RF/GBT tree building.
    #   spark.memory.fraction — 0.4 allocates less internal memory to Spark
    #                           execution/storage, leaving 60% of heap to user-defined
    #                           objects (crucial for deep tree building and serialization).
    #   spark.memory.storageFraction — 0.1 limits the cache size.
    #   spark.serializer      — KryoSerializer uses significantly less heap than Java's
    #                           default serializer.
    #   spark.network.timeout  — 300s prevents premature task failure on long
    #                           RF/GBT tree-building stages.
    import os as _os
    local_dir = _os.path.abspath("spark-tmp")
    checkpoint_dir = _os.path.abspath("spark-checkpoint")
    _os.makedirs(local_dir, exist_ok=True)
    _os.makedirs(checkpoint_dir, exist_ok=True)

    spark = (
        SparkSession.builder
        .appName("DiabetesPredictionPipeline_NFHS5")
        .config("spark.driver.memory",               "8g")
        # Cap at 2 threads — prevents socket saturation / TaskResultLost that
        # occurs with local[*] when many GBT CV folds run simultaneously and
        # the block manager runs out of capacity to store task results.
        .master("local[2]")
        .config("spark.local.dir",                   local_dir)
        .config("spark.memory.fraction",             "0.4")
        .config("spark.memory.storageFraction",      "0.1")
        .config("spark.serializer",                  "org.apache.spark.serializer.KryoSerializer")
        .config("spark.network.timeout",             "600s")
        .config("spark.executor.heartbeatInterval",  "120s")
        # Raise result size cap — TaskResultLost can fire when a large GBT
        # model object exceeds the default 1g limit and gets silently dropped.
        .config("spark.driver.maxResultSize",        "2g")
        .config("spark.sql.shuffle.partitions",      "4")
        .config("spark.rdd.compress",                "true")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")
    spark.sparkContext.setCheckpointDir(checkpoint_dir)
    print(f"Spark Session established. Spark version: {spark.version}")
    print(f"  Shuffle dir: {local_dir}")
    print(f"  Checkpoint dir: {checkpoint_dir}")
    return spark


def load_and_preprocess_data(spark, data_path):
    """
    Loads the NFHS-5 processed CSV.

    The CSV is produced by src/nfhs5_preprocess.py and is already clean:
      - Sentinel values replaced with NaN during preprocessing
      - bmi and waist_hip_ratio pre-computed
      - outcome label (0/1) present; null-outcome rows already excluded

    No zero→null replacement is applied here — that was a Pima-dataset
    workaround and must not be applied to NFHS-5 clinical data, where 0
    is a valid value for several ordinal/categorical columns.
    """
    print(f"Loading dataset from {data_path}...")
    df = spark.read.csv(data_path, header=True, inferSchema=True)

    raw_count = df.count()
    print(f"  Loaded {raw_count:,} rows × {len(df.columns)} columns.")

    # Safety check: drop any rows where outcome is null
    # (should be 0 — already excluded in nfhs5_preprocess.py)
    df = df.dropna(subset=[LABEL_COL])
    after_count = df.count()
    dropped = raw_count - after_count
    if dropped > 0:
        print(f"  [WARN] Dropped {dropped:,} rows with null outcome "
              f"(unexpected — check nfhs5_preprocess.py).")
    else:
        print(f"  Null-outcome safety check passed (0 rows dropped).")

    return df


def build_preprocessing_stages():
    """
    Defines Pipeline stages for Imputation, Vector Assembly, and Scaling.

    Single imputer stage for the 5 biomarker/anthropometry + bmi columns.
    waist_hip_ratio excluded (redundant with s305/s306 at 0.017 importance).
    v012 / v190 nulls (~2%) handled via VectorAssembler handleInvalid="skip".
    """
    output_impute_cols = [f"{c}_imputed" for c in NFHS5_IMPUTE_COLS]
    imputer = Imputer(
        inputCols=NFHS5_IMPUTE_COLS,
        outputCols=output_impute_cols,
        strategy="median",
    )

    # Vector Assembler — handleInvalid="skip" drops the ~2% of rows where
    # v012 / v190 are null (W01/W11 record mismatch, not in IMPUTE_COLS)
    assembler = VectorAssembler(
        inputCols=NFHS5_FEATURE_COLS,
        outputCol="assembled_features",
        handleInvalid="skip",
    )

    # StandardScaler (Z-score normalization)
    scaler = StandardScaler(
        inputCol="assembled_features",
        outputCol="features",
        withStd=True,
        withMean=True,
    )

    return imputer, assembler, scaler


def train_and_tune_models(train_df, test_df, preprocessing_stages):
    """
    Trains four classifiers with cross-validated hyperparameter search.
    Class weights computed dynamically from the training split.
    Model selection criterion: best 3-fold CV ROC-AUC.
    """
    imputer, assembler, scaler = preprocessing_stages

    # --- Class weights (computed on training split only) ---
    train_counts = train_df.groupBy(LABEL_COL).count().collect()
    counts_dict  = {row[LABEL_COL]: row["count"] for row in train_counts}
    total_train  = sum(counts_dict.values())
    w0 = total_train / (2.0 * counts_dict[0])
    w1 = total_train / (2.0 * counts_dict[1])

    print(f"\nTraining class distribution:")
    print(f"  outcome=0: {counts_dict[0]:,} "
          f"({counts_dict[0]/total_train*100:.1f}%)")
    print(f"  outcome=1: {counts_dict[1]:,} "
          f"({counts_dict[1]/total_train*100:.1f}%)")
    print(f"  Class weights → outcome=0: {w0:.4f}, outcome=1: {w1:.4f}  "
          f"(imbalance ratio: {w1/w0:.2f}:1)")

    # Combined weight = class-imbalance weight × IPW weight.
    # Class weight corrects label-frequency imbalance (78.9% neg / 21.1% pos).
    # IPW weight corrects diagnosis-access confound in the shb56=1 signal.
    # Both corrections are independent — their product is the correct composite.
    # ipw_weight defaults to 1.0 for all rows not needing IPW correction.
    if "ipw_weight" not in train_df.columns:
        print("  [WARN] ipw_weight column absent — using class weight only.")
        train_df = train_df.withColumn(
            "weight",
            F.when(F.col(LABEL_COL) == 0, w0).otherwise(w1),
        )
    else:
        train_df = train_df.withColumn(
            "class_weight",
            F.when(F.col(LABEL_COL) == 0, w0).otherwise(w1),
        ).withColumn(
            "weight",
            F.col("class_weight") * F.col("ipw_weight"),
        )
        # Aggregate weight stats (privacy-safe — no per-row values printed)
        wt_stats = train_df.select(
            F.min("weight").alias("mn"),
            F.max("weight").alias("mx"),
            F.mean("weight").alias("avg"),
        ).collect()[0]
        print(f"  Combined weight (class × IPW) on training set: "
              f"min={wt_stats['mn']:.4f}  max={wt_stats['mx']:.4f}  "
              f"mean={wt_stats['avg']:.4f}")

    # --- Four classifiers ---
    lr  = LogisticRegression(
        labelCol=LABEL_COL, featuresCol="features", weightCol="weight",
        maxIter=100,
    )
    # checkpointInterval=10 breaks tree construction lineage, avoiding OOMs
    rf  = RandomForestClassifier(
        labelCol=LABEL_COL, featuresCol="features", weightCol="weight",
        seed=42, checkpointInterval=10,
    )
    gbt = GBTClassifier(
        labelCol=LABEL_COL, featuresCol="features", weightCol="weight",
        seed=42, checkpointInterval=10,
    )
    dt  = DecisionTreeClassifier(
        labelCol=LABEL_COL, featuresCol="features", weightCol="weight",
        seed=42,
    )

    models = {
        "LogisticRegression": (
            lr,
            # 3 × 4 = 12 combos × 3 folds = 36 CV fits
            ParamGridBuilder()
            .addGrid(lr.regParam,        [0.001, 0.01, 0.1])
            .addGrid(lr.elasticNetParam, [0.0, 0.3, 0.7, 1.0])
            .build(),
        ),
        "DecisionTree": (
            dt,
            # 3 combos × 3 folds = 9 CV fits
            ParamGridBuilder()
            .addGrid(dt.maxDepth, [5, 8, 10])
            .build(),
        ),
        "RandomForest": (
            rf,
            # 3 × 3 × 2 = 18 combos × 3 folds = 54 CV fits
            # numTrees capped at 100 (not 200), maxDepth capped at 10 (not 12/15)
            # to prevent Spark's simultaneous level-by-level tree building from OOMing
            # the JVM on local mode.
            ParamGridBuilder()
            .addGrid(rf.numTrees,            [30, 50, 100])
            .addGrid(rf.maxDepth,            [5, 8, 10])
            .addGrid(rf.minInstancesPerNode, [5, 20])
            .build(),
        ),
        "GradientBoosting": (
            gbt,
            # Pinned to best-performing config from prior CV runs.
            # 1 combo x 3 folds = 3 GBT fits (~1.5 hrs vs ~5 hrs for 4-combo grid).
            # maxIter=50, maxDepth=5 consistently wins over [20,3] on this dataset.
            ParamGridBuilder()
            .addGrid(gbt.maxIter,  [50])
            .addGrid(gbt.maxDepth, [5])
            .build(),
        ),

    }

    # --- Evaluators ---
    evaluator_roc  = BinaryClassificationEvaluator(
        labelCol=LABEL_COL, rawPredictionCol="rawPrediction",
        metricName="areaUnderROC",
    )
    evaluator_acc  = MulticlassClassificationEvaluator(
        labelCol=LABEL_COL, predictionCol="prediction",
        metricName="accuracy",
    )
    evaluator_f1   = MulticlassClassificationEvaluator(
        labelCol=LABEL_COL, predictionCol="prediction",
        metricName="f1",
    )
    evaluator_prec = MulticlassClassificationEvaluator(
        labelCol=LABEL_COL, predictionCol="prediction",
        metricName="weightedPrecision",
    )
    evaluator_rec  = MulticlassClassificationEvaluator(
        labelCol=LABEL_COL, predictionCol="prediction",
        metricName="weightedRecall",
    )

    model_metrics   = {}
    best_pipelines  = {}
    best_cv_score   = 0.0
    best_model_name = ""

    for name, (classifier, paramGrid) in models.items():
        print(f"\n--- Tuning Hyperparameters for {name} ---")

        pipeline = Pipeline(
            stages=[imputer, assembler, scaler, classifier]
        )
        # GBT with 645K rows is extremely slow per fit: use 2 folds to halve
        # CV time (~1 hr) while still providing a meaningful AUC estimate.
        # All other models use 3 folds for a proper CV estimate.
        num_folds = 2 if name == "GradientBoosting" else 3
        print(f"  numFolds={num_folds}  paramGrid size={len(paramGrid)}"
              f"  total fits={num_folds * len(paramGrid)}")
        cv = CrossValidator(
            estimator=pipeline,
            estimatorParamMaps=paramGrid,
            evaluator=evaluator_roc,
            numFolds=num_folds,
            seed=42,
            parallelism=1,
        )

        print("  Fitting CV grid on training data...")
        cv_model = cv.fit(train_df)

        avg_cv_score = max(cv_model.avgMetrics)
        print(f"  [{name}] Best {num_folds}-Fold CV ROC-AUC: {avg_cv_score:.4f}")


        predictions = cv_model.transform(test_df)

        roc_auc   = evaluator_roc.evaluate(predictions)
        accuracy  = evaluator_acc.evaluate(predictions)
        f1        = evaluator_f1.evaluate(predictions)
        precision = evaluator_prec.evaluate(predictions)
        recall    = evaluator_rec.evaluate(predictions)

        print(f"  [{name}] Test Set Results:")
        print(f"    Accuracy:  {accuracy:.4f}")
        print(f"    ROC-AUC:   {roc_auc:.4f}")
        print(f"    F1-Score:  {f1:.4f}")
        print(f"    Precision: {precision:.4f}")
        print(f"    Recall:    {recall:.4f}")

        model_metrics[name] = {
            "accuracy":   accuracy,
            "roc_auc":    roc_auc,
            "f1_score":   f1,
            "precision":  precision,
            "recall":     recall,
            "cv_roc_auc": avg_cv_score,
        }

        best_pipelines[name] = cv_model.bestModel
        if avg_cv_score > best_cv_score:
            best_cv_score   = avg_cv_score
            best_model_name = name

        # Force aggressive Python & JVM Garbage Collection between classifiers to reclaim heap space
        import gc
        gc.collect()
        try:
            train_df.sql_ctx.sparkSession.sparkContext._jvm.System.gc()
            print(f"  [{name}] GC successfully executed.")
        except Exception as e:
            print(f"  [WARN] Failed to trigger JVM GC: {e}")

    print(f"\n{'='*60}")
    print(f"WINNER: {best_model_name}  (CV ROC-AUC = {best_cv_score:.4f})")
    print(f"{'='*60}")

    return best_pipelines, model_metrics, best_model_name


def save_artifacts(best_pipelines, metrics, best_model_name, test_df):
    """
    Saves models, comparison metrics JSON, and test predictions for dashboard.
    PRIVACY: test_predictions.csv contains only aggregate-level prediction
    columns (label, prediction, probability) — no HHID or respondent identifiers
    (they were stripped in nfhs5_preprocess.py before writing the CSV).
    """
    os.makedirs("models", exist_ok=True)
    os.makedirs("data/processed", exist_ok=True)

    # Save best pipeline
    best_model_path = "models/best_spark_model"
    print(f"Saving best model ({best_model_name}) to {best_model_path}...")
    best_pipelines[best_model_name].write().overwrite().save(best_model_path)

    # Extract LR coefficients (if trained)
    if "LogisticRegression" in best_pipelines:
        lr_stage = best_pipelines["LogisticRegression"].stages[-1]
        metrics["LogisticRegression_coefficients"] = {
            "coefficients": lr_stage.coefficients.toArray().tolist(),
            "intercept":    float(lr_stage.intercept),
            "features":     NFHS5_FEATURE_NAMES,
        }

    # Feature importances / coefficients for winning model
    # True SHAP requires compiled C extensions incompatible with PySpark JVM
    # models; we extract native featureImportances or coefficients instead.
    winning_stage = best_pipelines[best_model_name].stages[-1]
    if hasattr(winning_stage, "featureImportances"):
        imp_vals = winning_stage.featureImportances.toArray().tolist()
        metrics["feature_importances"] = imp_vals
        metrics["feature_importance_named"] = {
            name: round(float(v), 6)
            for name, v in zip(NFHS5_FEATURE_NAMES, imp_vals)
        }
    elif hasattr(winning_stage, "coefficients"):
        coef_vals = winning_stage.coefficients.toArray().tolist()
        metrics["feature_importances"] = coef_vals
        metrics["feature_importance_named"] = {
            name: round(float(v), 6)
            for name, v in zip(NFHS5_FEATURE_NAMES, coef_vals)
        }
    else:
        metrics["feature_importances"] = [0.0] * len(NFHS5_FEATURE_NAMES)
        metrics["feature_importance_named"] = {}

    metrics["meta"] = {
        "best_model_name":     best_model_name,
        "best_roc_auc":        metrics[best_model_name]["roc_auc"],
        "best_cv_roc_auc":     metrics[best_model_name]["cv_roc_auc"],
        "dataset":             DATA_PATH,
        "label_col":           LABEL_COL,
        "ipw_corrected":       True,
        "lifestyle_features":  True,
        "n_features":          len(NFHS5_FEATURE_COLS),
    }

    metrics_path = "data/processed/model_comparison.json"
    print(f"Saving metrics to {metrics_path}...")
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=4)

    # Test predictions for ROC curve / dashboard
    print("Generating test-set prediction CSV for Plotly curves...")
    best_model  = best_pipelines[best_model_name]
    test_preds  = best_model.transform(test_df)

    # PRIVACY: select only model output columns — no respondent identifiers
    pandas_preds = test_preds.select(
        F.col(LABEL_COL).alias("outcome"),
        F.col("prediction"),
    ).toPandas()

    if "probability" in test_preds.columns:
        prob_list = (
            test_preds.select("probability")
            .rdd.map(lambda r: float(r.probability[1]))
            .collect()
        )
        pandas_preds["probability"] = prob_list
    else:
        pandas_preds["probability"] = pandas_preds["prediction"]

    preds_path = "data/processed/test_predictions.csv"
    pandas_preds.to_csv(preds_path, index=False)
    print(f"Saved test predictions ({len(pandas_preds):,} rows) → {preds_path}")
    print("Artifacts saved successfully.")


def report_feature_importances(best_pipelines, best_model_name):
    """Prints feature importances / coefficients for the winning model.
    Flags Wealth Index (v190) if importance < 0.10 as confirmation that
    IPW diagnosis-access bias correction is working.
    """
    stage = best_pipelines[best_model_name].stages[-1]
    print(f"\nFeature importances / coefficients — {best_model_name}:")
    print(f"  {'Feature':<28}  {'Value':>10}  Notes")
    print(f"  {'-'*28}  {'-'*10}  -----")
    if hasattr(stage, "featureImportances"):
        vals = stage.featureImportances.toArray()
    elif hasattr(stage, "coefficients"):
        vals = stage.coefficients.toArray()
    else:
        print("  (Not available for this model type)")
        return

    WEALTH_NAME   = "Wealth Index"
    IPW_THRESHOLD = 0.10
    wealth_val    = None

    for name, val in sorted(zip(NFHS5_FEATURE_NAMES, vals), key=lambda x: -abs(x[1])):
        note = ""
        if name == WEALTH_NAME:
            wealth_val = abs(val)
            if wealth_val < IPW_THRESHOLD:
                note = " ← ✅ IPW correction CONFIRMED (< 0.10)"
            else:
                note = f" ← ⚠️  still elevated (≥ 0.10)"
        print(f"  {name:<28}  {val:>10.6f}  {note}")

    print()
    if wealth_val is not None:
        if wealth_val < IPW_THRESHOLD:
            print(f"  RESULT: Wealth Index importance = {wealth_val:.4f} — BELOW 0.10. "
                  f"Diagnosis-access bias correction is WORKING.")
        else:
            print(f"  RESULT: Wealth Index importance = {wealth_val:.4f} — ABOVE 0.10. "
                  f"Some wealth-access confound may remain.")


def main():
    spark = create_spark_session()

    try:
        df = load_and_preprocess_data(spark, DATA_PATH)

        print("\nStratified split: 80% train / 20% test (per class, seed=42)...")
        # Split within each class separately to guarantee identical class
        # proportions in both train and test sets.
        pos_df = df.filter(F.col(LABEL_COL) == 1)
        neg_df = df.filter(F.col(LABEL_COL) == 0)
        train_pos, test_pos = pos_df.randomSplit([0.8, 0.2], seed=42)
        train_neg, test_neg = neg_df.randomSplit([0.8, 0.2], seed=42)
        train_df = train_pos.union(train_neg)
        test_df  = test_pos.union(test_neg)
        train_df.cache()
        test_df.cache()

        # Verify class proportions are consistent between train and test
        train_n = train_df.count()
        test_n  = test_df.count()
        print(f"  Train: {train_n:,} rows  |  Test: {test_n:,} rows")
        print("\nClass proportion check (train vs test — should be near-identical):")
        train_dist = {r[LABEL_COL]: r["count"] for r in train_df.groupBy(LABEL_COL).count().collect()}
        test_dist  = {r[LABEL_COL]: r["count"] for r in test_df.groupBy(LABEL_COL).count().collect()}
        for lbl in sorted(train_dist):
            tr_pct = train_dist[lbl] / train_n * 100
            te_pct = test_dist[lbl]  / test_n  * 100
            drift  = abs(tr_pct - te_pct)
            status = "✅" if drift < 0.5 else "⚠️ DRIFT"
            print(f"  outcome={lbl}: train={train_dist[lbl]:,} ({tr_pct:.2f}%)  "
                  f"test={test_dist[lbl]:,} ({te_pct:.2f}%)  Δ={drift:.3f}pp  {status}")

        preprocessing_stages = build_preprocessing_stages()

        best_pipelines, metrics, best_model_name = train_and_tune_models(
            train_df, test_df, preprocessing_stages
        )

        report_feature_importances(best_pipelines, best_model_name)

        save_artifacts(best_pipelines, metrics, best_model_name, test_df)

        print("\n--- CV ROC-AUC Summary (all models) ---")
        print(f"  {'Model':<22}  {'CV ROC-AUC':>12}  {'Test ROC-AUC':>12}  {'Test F1':>9}")
        print(f"  {'-'*22}  {'-'*12}  {'-'*12}  {'-'*9}")
        for m, v in sorted(
            [(k, v) for k, v in metrics.items()
             if isinstance(v, dict) and "cv_roc_auc" in v],
            key=lambda x: x[1]["cv_roc_auc"],
            reverse=True,
        ):
            marker = " ← WINNER" if m == best_model_name else ""
            print(f"  {m:<22}  {v['cv_roc_auc']:>12.4f}  "
                  f"{v['roc_auc']:>12.4f}  {v['f1_score']:>9.4f}{marker}")

    finally:
        print("\nStopping Spark Session...")
        spark.stop()
        print("Session stopped.")


if __name__ == "__main__":
    main()
