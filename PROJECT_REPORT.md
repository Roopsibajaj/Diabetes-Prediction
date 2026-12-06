# METABOLIC RISK STRATIFICATION AND DIABETES PREDICTION USING APACHE PYSPARK MACHINE LEARNING PIPELINES

**Technical Evaluation Report**

---

## 1. ABSTRACT
This technical report evaluates an early-stage research prototype designed as a clinician-facing decision-support tool for diabetes risk screening in the Indian population. The prototype leverages **Apache PySpark ML Pipelines** to train, tune, and evaluate classification models on the **NFHS-5 (National Family Health Survey, India 2019–21)** Women’s Recode dataset (IAIR7E). This software is not a validated clinical product and is structured to align with the Non-Device Clinical Decision Support (CDS) exemption framework. It analyses existing physiological and socioeconomic measurements only, serves strictly to support rather than replace independent clinician judgment, and provides per-feature contribution estimates (heuristic approximation, not SHAP) to facilitate independent clinical review.

The analytical pipeline performs NFHS-5-specific data cleaning (sentinel value masking, anthropometric unit conversion, plausibility capping) in `src/nfhs5_preprocess.py`, followed by automated median imputation, vector assembly, and Z-score standardization within the Spark ML Pipeline. We evaluate four candidate estimators (Logistic Regression, Decision Tree, Random Forest, GBT) using a **stratified 80/20 train/test split** and **3-Fold Cross-Validation** grid search on **645,921 respondents aged 15–49**. The champion model selected on CV ROC-AUC is **Random Forest** at **0.6441**, trained on 8 non-glucose physiological and socioeconomic features. Glucose (`shb74`) is excluded from model inputs by design — the binary outcome label is derived in part from a glucose threshold, and including it creates a near-circular predictor (CV AUC 0.9624 when included).

---

## 2. SYSTEM ARCHITECTURE & METHODOLOGY
The workflow follows a rigorous pipeline architecture to eliminate data leakage and ensure reproducibility in distributed environments.

```
       [Raw Patient EHR CSV]
                 │
                 ▼
       [Data Ingestion Stage]
 (Cast schemas, label targets, isolate features)
                 │
                 ▼
        [Spark ML Pipeline]
 ┌───────────────────────────────────────────┐
 │ 1. Imputer (Replace 0s with median values)│
 │                                           │
 │ 2. VectorAssembler (Feature aggregation)  │
 │                                           │
 │ 3. StandardScaler (Z-score normalization) │
 │                                           │
 │ 4. Estimator Stage (Grid Tuned Classifier)│
 └───────────────────────────────────────────┘
                 │
                 ▼
      [Hyperparameter Tuning]
 (ParamGridBuilder & 3-Fold CrossValidator)
                 │
                 ▼
       [Evaluation & Selection]
(Binary & Multiclass Metrics Comparison)
                 │
                 ▼
      [Model Serialization]
 (Pipeline Save & Load for Live Inference)
```

### 2.1 Data Source — NFHS-5 (DHS-VII) Women’s Recode
- **Source**: India’s National Family Health Survey, fifth round (2019–21), Women’s Recode flat file (IAIR7E).
- **Population**: 645,921 women aged 15–49 across all Indian states and Union Territories.
- **Outcome definition** (composite): respondent classified as diabetic if `shb74 ≥ 140 mg/dL` (random glucose) OR `shb57 = 1` (currently on diabetes medication) OR `shb56 = 1` (self-reported/doctor-diagnosed high blood glucose). Prevalence: **21.09%** positive (136,194 cases / 509,727 controls).

### 2.2 Data Preprocessing (`src/nfhs5_preprocess.py`)
NFHS-5 data requires multi-stage cleaning before modelling:
1. **Sentinel masking**: DHS surveys encode non-response as 996, 997, 998, 999. All such values are replaced with `NaN` before any computation.
2. **Anthropometric conversion**: `ha40` (BMI × 100, integer) is divided by 100 to yield float `bmi`.
3. **Plausibility caps**: glucose capped at 600 mg/dL; waist-hip ratio capped at 3.0 to remove data-entry errors that survived sentinel masking.
4. **Median Imputation** (inside Spark ML Pipeline): `shb18s`, `shb18d`, `bmi`, `s305`, `s306` nulls replaced with training-partition medians — no leakage into validation folds.

### 2.3 Feature Engineering and Scaling
- **Input features** (8): `shb18s` (Systolic BP), `shb18d` (Diastolic BP), `bmi`, `s305` (Waist circumference), `s306` (Hip circumference), `v012` (Age), `v025` (Urban/Rural), `v190` (Wealth Index quintile).
- **Glucose excluded by design**: `shb74` defines the outcome label; including it as a feature produces a near-circular predictor (CV AUC = 0.9624 vs. 0.6441 without).
- **VectorAssembler**: Aggregates the 8 imputed feature columns into a single dense vector column.
- **StandardScaler**: Performs Z-score normalization per feature:
  $$Z = \frac{X - \mu}{\sigma}$$
  Ensures features with larger magnitudes (BP in mmHg, waist in cm) do not dominate gradient-based and distance-based estimators.

### 2.4 Evaluated Classifiers
1. **Logistic Regression (LR)**: Re-scales probabilities using a logistic function. Includes Ridge (L2) and ElasticNet regularization tuning.
2. **Decision Tree**: Single CART tree with depth-based regularization. Serves as an interpretable baseline model.
3. **Random Forest Classifier (RF)**: Ensemble of decision trees using bootstrap aggregation (bagging) to minimize overfitting. Class weights applied to address the 3.74:1 negative:positive imbalance.
4. **Gradient Boosted Trees (GBT)**: Sequentially trains shallow trees to minimize residual errors from the prior stage. Step size and iteration count tuned via grid search.

---

## 3. RESULTS & BENCHMARKING ANALYSIS

### 3.1 Training Run Progression

Three sequential training runs were conducted to identify and eliminate methodological issues:

| Run | Configuration | Winner CV ROC-AUC | Status |
| :--- | :--- | :---: | :--- |
| Run 1 | 9 features **including** `shb74` (glucose) | **0.9624** | ❌ Circular — model reconstructed the label rule |
| Run 2 | 9 features, glucose removed, random split | **0.6439** | ⚠️ Clean signal but unstratified train/test split |
| **Run 3** | **8 features, glucose removed, stratified split** | **0.6441** | ✅ Current clean baseline |

Run 1’s 0.9624 AUC was not genuine generalisation — including `shb74` allowed the model to reconstruct the label rule rather than learn clinical risk patterns. Removing glucose reduced AUC to 0.6441, which represents genuine discriminative power from anthropometric and socioeconomic signals.

### 3.2 Model Performance — Run 3 (NFHS-5, 8 features, stratified 80/20 split)

| Model Pipeline | CV ROC-AUC | Test ROC-AUC | Test Accuracy | Test F1 | Test Precision | Test Recall |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random Forest** ← Winner | **0.6441** | **0.6459** | **63.09%** | **0.6629** | 0.7333 | 63.09% |
| Gradient Boosting | 0.6441 | 0.6465 | 62.13% | 0.6551 | 0.7337 | 62.13% |
| Logistic Regression | 0.6199 | 0.6173 | 59.74% | 0.6340 | 0.7210 | 59.74% |
| Decision Tree | 0.5009 | 0.5507 | 61.59% | 0.6503 | 0.7295 | 61.59% |

*Winner selected on CV ROC-AUC; test metrics reported for transparency only and not used for model selection.*

### 3.3 Feature Importance — GBT (from final training run)

| Rank | Feature | Importance | Clinical Interpretation |
| ---: | :--- | :---: | :--- |
| 1 | Systolic BP (`shb18s`) | 0.259 | Hypertension is the dominant diabetes co-morbidity signal in the NFHS-5 cohort |
| 2 | BMI (`bmi`) | 0.254 | Overweight (≥23 kg/m² Indian threshold) is strongly predictive of metabolic risk |
| 3 | Diastolic BP (`shb18d`) | 0.112 | Secondary BP signal; concurrent with systolic hypertension |
| 4 | Age (`v012`) | 0.109 | Gradual metabolic risk accumulation with age (15–49 range) |
| 5 | Wealth Index (`v190`) | 0.107 | Socioeconomic access to food quality, physical activity, and healthcare |
| 6 | Waist Circumference (`s305`) | 0.063 | Abdominal fat distribution — key marker of central obesity |
| 7 | Hip Circumference (`s306`) | 0.049 | Central obesity proxy; complements waist signal |
| 8 | Urban/Rural (`v025`) | 0.047 | Lifestyle, dietary access, and physical-activity differential |

### 3.4 Key Engineering Takeaways
- **Circular Predictor Removal**: Excluding glucose reduced CV AUC from 0.9624 to 0.6441. This 0.32 drop *was the correct outcome* — the lower figure reflects genuine out-of-sample discrimination; the higher was a methodological artefact.
- **Stratified Split Integrity**: Class proportions in train (78.90% / 21.10%) and test (78.97% / 21.03%) differ by only 0.07 pp, confirming no class leakage across the split boundary.
- **AUC Ceiling for this Feature Class**: The 0.641–0.646 range aligns with published literature for non-glucose, non-HbA1c diabetes screening models on population surveys. Expanding the hyperparameter grid to 135 combinations yielded only +0.0014 gain, confirming this is the practical ceiling for the current feature set.
- **Pipeline Integrity**: All imputation and scaling stages are contained within the Spark ML Pipeline, making the model immune to target leakage during cross-validation.

---

## 4. DECISION SUPPORT PORTAL (WEB APP)
To bridge the gap between machine learning code and utility, we developed an interactive user interface using **Streamlit**.

### 4.1 Features of the Portal:
1. **Exploratory Data Analysis (NFHS-5)**: Interactive histograms showing NFHS-5 feature distributions (Systolic BP, BMI, Waist, Age, etc.) grouped by outcome class, and a Pearson correlation heatmap with Indian-population-specific interpretations.
2. **Live Benchmark Visualization**: Interactive grouped bar charts comparing CV and test metrics across all four models, plus a full ROC curve rendered from held-out test predictions.
3. **Real-Time Patient Risk Assessment**:
   - Accepts 8 NFHS-5 clinical inputs: Systolic BP (70–220 mmHg), Diastolic BP (40–130 mmHg), BMI (12–55 kg/m²), Waist circumference (50–150 cm), Hip circumference (60–160 cm), Age (15–54), Residence type (Urban/Rural), Wealth quintile (1–5).
   - Utilises a **cached Spark instance** (`@st.cache_resource`) for instantaneous inference without cold-start latency.
   - Provides a risk probability gauge (Green → Low Risk / Red → Flag for Follow-Up) and a per-feature XAI contribution breakdown.
   - Applies NFHS-5-appropriate clinical thresholds: BP > 130/80 hypertension alert, BMI ≥ 23 Indian overweight threshold, WHR > 0.85 central obesity flag.
   - Generates a downloadable clinician review report including all measurements, risk score, model metadata, and clinical guidance.

---

## 5. CONCLUSION AND FUTURE SCOPE
This project demonstrates the deployment of a scalable machine learning pipeline for medical diagnosis using Apache PySpark. The pipeline effectively handles missing data, scales features, and identifies the best predictive model. 

### Future Extensions:
- **Streaming Ingestion**: Expand the pipeline using **Spark Structured Streaming** to process real-time patient vitals from wearable IoT sensors.
- **DL Integration**: Connect the pipeline to deep learning models (such as PyTorch or TensorFlow) via Spark DL pipelines to classify medical images alongside tabular metrics.
- **Explainable AI (XAI)**: Integrate true SHAP or LIME explanation models (replacing the current heuristic approximation) to provide validated local explanation vectors for predictions, allowing clinicians to see *why* the model predicts a specific risk level.
