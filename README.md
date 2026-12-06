# Diabetes Risk Stratification Decision Support Portal

**A scalable machine learning pipeline and interactive clinician decision-support interface built with Apache PySpark and Streamlit.**

---

## ⚖️ DHS Program — Data Use Agreement

This project uses NFHS-5 microdata from [The DHS Program](https://www.dhsprogram.com). Access requires registration and agreement to the following conditions:

| # | Condition |
|:--|:----------|
| 1 | Use data **only** for the registered research/study |
| 2 | Submit a new project request for any other purpose |
| 3 | Do **not share** datasets without DHS written consent |
| 4 | Keep data files in a **secure location** |
| 5 | Treat all data as **confidential** — no effort to identify any individual, household, or enumeration area |
| 6 | Publish **no results** in which communities or individuals can be identified |
| 7 | Do **not use** data for marketing or commercial ventures |
| 8 | ⚠️ Do **not re-distribute** DHS micro-level data — either directly or within any tool/dashboard |
| 9 | Submit reports/publications to: references@dhsprogram.com |

> [!CAUTION]
> `dataset/IAIR7E.zip` and `dataset/nfhs5_processed.csv` are listed in `.gitignore` and must **never** be committed to any public repository, shared via cloud storage, or bundled into any public deployment. This directly implements **Condition 8**. The dashboard exposes only aggregate statistics — no individual respondent records are rendered or transmitted.

📄 Full compliance details: [`DATA_USE_AGREEMENT.md`](DATA_USE_AGREEMENT.md)

---

## 🚀 Project Overview

> [!IMPORTANT]
> **Regulatory Notice & Clinical Intended Use**:
> - **Research Prototype Only**: This software is an early-stage research prototype and is not a validated clinical product or medical device. It is not intended for direct-to-consumer use or automated patient diagnosis.
> - **Non-Device Clinical Decision Support (CDS) Design**: The system is designed to align with Non-Device CDS exemption guidelines. It processes existing physiological measurements only, serves strictly to support rather than replace independent clinician judgment, and outputs feature contribution estimates (heuristic approximation, not SHAP) to enable clinicians to review and verify risk factors independently.
> - **Dataset**: Retrained on the **NFHS-5 (National Family Health Survey, India 2019–21)** Women’s Recode (IAIR7E) — **645,921 respondents aged 15–49**, a nationally representative probability sample of the Indian female population.
> - **Current Model**: The champion model selected under stratified 3-Fold Cross-Validation is **Random Forest** (CV ROC-AUC: **0.6441**). Glucose (`shb74`) is intentionally excluded from model inputs — the outcome label is derived in part from a glucose threshold, and including it creates a near-circular predictor (observed CV AUC 0.9624 when included).

### 🛠️ Technology Stack
- **Data Engine**: Apache PySpark (Spark SQL & Spark ML)
- **Programming Language**: Python 3.9+
- **Inference App & UI**: Streamlit (Dashboard with custom typography and CSS)
- **Visualizations**: Plotly (EDA charts, metric comparison, risk gauge)
- **Environment Management**: Homebrew (for OpenJDK 17) & pip

---

## 🧬 System Architecture
The system consists of a data ingestion layer, a structured PySpark ML pipeline, and an interactive prediction front-end:

```
[nfhs5_preprocess.py] ─► [nfhs5_processed.csv] ─► [PySpark DataFrame] ─► [ML Pipeline (Imputer, Assembler, Scaler)]
                                                                               │
[Streamlit App + FastAPI] ◄─── [Saved Model Pipeline] ◄────────────────┼─── [CrossValidator Tuning]
```

### Key Stages inside the Spark ML Pipeline:
1. **Median Imputer**: Replaces `null` values in physiological measurement columns (`shb18s`, `shb18d`, `bmi`, `s305`, `s306`) with column-wise medians computed from the training partition only — no leakage into validation folds.
2. **VectorAssembler**: Aggregates all 8 NFHS-5 feature columns into a single dense vector column.
3. **StandardScaler**: Performs Z-score standardization ($\mu=0, \sigma=1$) so features with larger magnitudes do not dominate gradient-based and distance-based models.
4. **Tuned Classifier**: Leverages Grid Search + 3-Fold Cross-Validation to tune hyperparameters for **Logistic Regression**, **Random Forest**, **Gradient Boosted Trees (GBT)**, and **Decision Tree**.

---

## 📁 Directory Structure
```
├── api/
│   └── main.py                     # FastAPI REST inference microservice
├── app/
│   └── main.py                     # Streamlit dashboard & live clinician interface
├── dataset/
│   ├── IAIR7E.zip                  # NFHS-5 DHS flat file (Women's Recode, raw)
│   └── nfhs5_processed.csv         # Cleaned NFHS-5 dataset (645,921 rows × 9 cols)
├── data/
│   └── processed/
│       ├── model_comparison.json   # Model benchmarking report (JSON)
│       └── test_predictions.csv    # Hold-out predictions for ROC visualisation
├── models/
│   └── best_spark_model/           # Saved champion PySpark PipelineModel (RandomForest)
├── notebooks/
│   └── diabetes_pyspark_pipeline.ipynb # Step-by-step walkthrough notebook
├── src/
│   ├── config.py                   # SCHEMA, IMPUTE_COLS, FEATURE_NAMES registry
│   ├── nfhs5_preprocess.py         # NFHS-5 data cleaning & feature engineering
│   ├── spark_pipeline.py           # Training, CV tuning & evaluation
│   └── predict.py                  # Standalone CLI inference helper
├── PROJECT_REPORT.md               # Formal technical evaluation report
├── README.md                       # Setup and execution guide
├── requirements.txt                # Python package list
└── setup_and_run.sh                # Automated setup, training, and launch script
```

---

## ⚡ Quick Start: Setup and Execution

To run the entire system in one command (including dependency installation, Java 17 detection, model training, and web dashboard launch), execute the automated shell script:

```bash
./setup_and_run.sh
```

### Manual Execution Steps:

#### 1. Configure Java 17 and Python Environment
PySpark requires JDK 8, 11, or 17. If you have Java 17 installed via Homebrew (`brew install openjdk@17`), configure your environment variables:
```bash
export JAVA_HOME="/opt/homebrew/opt/openjdk@17/libexec/openjdk.jdk/Contents/Home"
export PATH="$JAVA_HOME/bin:$PATH"
```

Install python packages:
```bash
python3 -m pip install -r requirements.txt
```

#### 2. Run the PySpark ML Training Pipeline
This script processes the raw CSV, performs K-Fold Cross-Validation tuning, benchmarks 4 classifiers, saves the winner model pipeline to `models/`, and writes the comparison metrics:
```bash
python3 src/spark_pipeline.py
```

#### 3. Test CLI Single Inference
Make a standalone prediction using the saved pipeline model:
```bash
python3 src/predict.py
```

#### 4. Launch the Web Application Portal
Open the interactive medical visualization dashboard in your browser:
```bash
streamlit run app/main.py
```

---

## 📊 Model Evaluation Summary

Retrained on **645,921 NFHS-5 respondents** (India 2019–21, women aged 15–49) with a **stratified 80/20 split** and **3-Fold Cross-Validation** grid search. The champion model selected on CV ROC-AUC is **Random Forest** (CV ROC-AUC: **0.6441**).

### NFHS-5 Input Features (8 total)

| # | Column | Description | Unit |
|:--|:-------|:------------|:-----|
| 1 | `shb18s` | Systolic blood pressure (1st reading) | mmHg |
| 2 | `shb18d` | Diastolic blood pressure (1st reading) | mmHg |
| 3 | `bmi` | Body mass index | kg/m² |
| 4 | `s305` | Waist circumference | cm |
| 5 | `s306` | Hip circumference | cm |
| 6 | `v012` | Age of respondent | years |
| 7 | `v025` | Residence type (1=Urban, 2=Rural) | ordinal |
| 8 | `v190` | Wealth index quintile (1=Poorest, 5=Richest) | ordinal |

> [!NOTE]
> **Glucose excluded by design.** `shb74` (random blood glucose) is used to define the composite binary outcome label. Including it as a model input creates a near-circular predictor (CV AUC 0.9624 when included vs. 0.6441 without). The 8-feature model learns clinically meaningful risk patterns from anthropometric and socioeconomic signals alone.

### Model Performance — NFHS-5 Run 3 (8 features, stratified split, 3-Fold CV)

| Model Pipeline | CV ROC-AUC | Test ROC-AUC | Test Accuracy | Test F1 | Test Precision | Test Recall |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random Forest** ← Winner | **0.6441** | **0.6459** | **63.09%** | **0.6629** | 0.7333 | 63.09% |
| Gradient Boosting | 0.6441 | 0.6465 | 62.13% | 0.6551 | 0.7337 | 62.13% |
| Logistic Regression | 0.6199 | 0.6173 | 59.74% | 0.6340 | 0.7210 | 59.74% |
| Decision Tree | 0.5009 | 0.5507 | 61.59% | 0.6503 | 0.7295 | 61.59% |

*Winner selected on 3-Fold CV ROC-AUC; test metrics reported for transparency only and not used for model selection.*