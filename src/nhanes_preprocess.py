"""
src/nhanes_preprocess.py
------------------------
Preprocesses NHANES 2017-2020 pre-pandemic data for external validation
of the NFHS-5 trained diabetes screening model.

INPUT FILES (dataset/nhanes/):
  P_DEMO.xpt   Demographics (15,560 rows): SEQN, RIAGENDR, RIDAGEYR, INDFMPIR
  P_BMX.xpt    Body Measurements (14,300): BMXBMI, BMXWAIST, BMXHIP
  P_BPXO.xpt   Blood Pressure oscillometric (11,656): BPXOSY1, BPXODI1
                NOTE: The 2017-2020 pre-pandemic cycle uses BPXO* (oscillometric)
                not BPX* (auscultatory). Column names differ from user spec.
  P_DIQ.xpt    Diabetes questionnaire (14,986): DIQ010
  P_GLU.xpt    Fasting glucose (5,090): LBXGLU (fasting; subsample only)

OUTPUT: dataset/nhanes_processed.csv

COLUMN ALIGNMENT TO NFHS-5 SCHEMA:
  NFHS-5 col  <- NHANES source    Notes
  shb18s      <- BPXOSY1          Systolic BP, first oscillometric reading
  shb18d      <- BPXODI1          Diastolic BP, first oscillometric reading
  bmi         <- BMXBMI           Already in kg/m² (no ÷100 needed)
  s305        <- BMXWAIST         Waist circumference (cm)
  s306        <- BMXHIP           Hip circumference (cm)
  v012        <- RIDAGEYR         Age in years (filtered to 15-54)
  sex         <- RIAGENDR         Recode: NHANES 1=Male->1, 2=Female->0
  v190        <- INDFMPIR         Income-poverty ratio; binned into 1-5 quintiles
  v025        <- (absent)         No clean urban/rural in NHANES; set to 1 (urban)
                                  NHANES oversamples metropolitan areas.

OUTCOME DERIVATION (NHANES):
  outcome = 1 if LBXGLU >= 126  (fasting glucose >= 126 mg/dL; WHO DM criterion)
              OR DIQ010 == 1     (self-reported diabetes diagnosis by a doctor)
  outcome = 0 otherwise
  outcome = NaN if both LBXGLU and DIQ010 are null (row excluded)

CRITICAL METHODOLOGICAL NOTE — GLUCOSE THRESHOLD DIFFERENCE:
  NFHS-5 used LBXGLU >= 140 mg/dL (random/post-prandial glucose; WHO 2-hr OGTT
  equivalent). NHANES uses LBXGLU >= 126 mg/dL (fasting glucose; stricter WHO
  fasting criterion). These are NOT directly comparable thresholds:
    - 126 mg/dL fasting  = diagnostic for diabetes (WHO fasting criterion)
    - 140 mg/dL random   = suggestive of diabetes (WHO 2-hr post-glucose criterion)
  The NFHS-5 threshold is MORE permissive (catches more pre-diabetics via random
  glucose), while the NHANES threshold is the stricter gold-standard fasting test.
  This difference WILL affect prevalence estimates and model calibration.
  See: WHO 2019 Guidelines on diabetes diagnosis (ISBN 978-92-4-155024-8).

  Consequence for validation: lower prevalence in NHANES expected due to stricter
  fasting criterion, even if true underlying rates were equal.

IPW: NOT applied to NHANES. This is a test set only — never used for training.
     The NFHS-5 IPW corrects for diagnosis-access confound in Indian survey data;
     it is not applicable to NHANES which uses a probability sample design.

DATA PRIVACY RULES:
  - No individual rows or cell values printed. Aggregate stats only.
  - nhanes_processed.csv is listed in .gitignore (local only).
  - No external API calls made with individual respondent data.

Usage:
    python3 src/nhanes_preprocess.py
"""

import os
import sys
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
NHANES_DIR  = "dataset/nhanes"
OUTPUT_CSV  = "dataset/nhanes_processed.csv"

# Age filter to match NFHS-5 coverage (women 15-49, men 15-54)
AGE_MIN, AGE_MAX = 15, 54

# Income-poverty ratio (INDFMPIR) -> wealth quintile (1-5)
# INDFMPIR: 0.0 = below poverty, 5.0 = 5x poverty line
IPR_QUINTILE_BINS   = [0, 1.0, 2.0, 3.0, 4.0, 6.0]
IPR_QUINTILE_LABELS = [1, 2, 3, 4, 5]

# Plausibility caps matching NFHS-5 preprocessing
BMI_MAX       = 80.0    # kg/m² — above this is implausible/error
WAIST_MAX     = 200.0   # cm
HIP_MAX       = 200.0   # cm
SBP_MAX       = 300.0   # mmHg
DBP_MAX       = 200.0   # mmHg
GLUCOSE_MAX   = 600.0   # mg/dL (fasting)

# Fasting glucose threshold for diabetes (WHO fasting criterion)
FASTING_DM_THRESHOLD = 126.0  # mg/dL

# DIQ010 response codes
DIQ_YES        = 1   # "Yes" — doctor told you that you have diabetes
DIQ_NO         = 2   # "No"
DIQ_BORDERLINE = 3   # "Borderline" — treated as negative
DIQ_REFUSED    = 7
DIQ_DONTKNOW   = 9

# RIAGENDR codes
NHANES_MALE   = 1
NHANES_FEMALE = 2

# Output column order — matches NFHS-5 combined schema (minus timing and lifestyle)
OUTPUT_COLS = [
    "sex",           # 0=female, 1=male  (recoded from RIAGENDR)
    "shb18s",        # Systolic BP (from BPXOSY1)
    "shb18d",        # Diastolic BP (from BPXODI1)
    "bmi",           # BMI kg/m² (from BMXBMI)
    "s305",          # Waist circumference cm (from BMXWAIST)
    "s306",          # Hip circumference cm (from BMXHIP)
    "waist_hip_ratio",
    "v012",          # Age (from RIDAGEYR)
    "v025",          # Urban/rural proxy (set to 1=urban for all rows)
    "v190",          # Wealth quintile 1-5 (from INDFMPIR)
    "outcome",       # 0/1 composite
    # Source signals kept for audit — not fed into model
    "_lbxglu",       # Raw fasting glucose (mg/dL); audit only
    "_diq010",       # Raw DIQ010 code; audit only
]


# ===========================================================================
# SECTION 1: Load and merge all NHANES files
# ===========================================================================
def load_nhanes() -> pd.DataFrame:
    """
    Loads the 5 XPT files and merges on SEQN (respondent sequence number).
    Left-join on DEMO (largest file) to preserve all respondents.
    PRIVACY: no individual values printed.
    """
    print("[1/5] Loading NHANES XPT files...")
    files = {
        "demo": "P_DEMO.XPT",
        "bmx":  "P_BMX.XPT",
        "bpx":  "P_BPX.XPT",
        "diq":  "P_DIQ.XPT",
        "glu":  "P_GLU.XPT",
    }

    dfs = {}
    for key, fname in files.items():
        path = os.path.join(NHANES_DIR, fname)
        if not os.path.isfile(path):
            print(f"  [ERROR] {path} not found. Re-run download step.")
            sys.exit(1)
        df = pd.read_sas(path, format="xport", encoding="latin-1")
        df.columns = df.columns.str.upper()
        print(f"  {fname:<16}: {df.shape[0]:,} rows x {df.shape[1]} cols")
        dfs[key] = df

    # Merge on SEQN — left on demo to preserve all respondents
    df = dfs["demo"][["SEQN", "RIAGENDR", "RIDAGEYR", "INDFMPIR"]].copy()
    df = df.merge(
        dfs["bmx"][["SEQN", "BMXBMI", "BMXWAIST", "BMXHIP"]],
        on="SEQN", how="left"
    )
    
    # Dynamically select available BP columns
    bp_cols = ["SEQN"]
    for col in ["BPXSY1", "BPXOSY1", "BPXDI1", "BPXODI1"]:
        if col in dfs["bpx"].columns:
            bp_cols.append(col)
            
    df = df.merge(
        dfs["bpx"][bp_cols],
        on="SEQN", how="left"
    )
    df = df.merge(
        dfs["diq"][["SEQN", "DIQ010"]],
        on="SEQN", how="left"
    )
    df = df.merge(
        dfs["glu"][["SEQN", "LBXGLU"]],
        on="SEQN", how="left"
    )
    df.drop(columns=["SEQN"], inplace=True)

    print(f"\n  Merged: {df.shape[0]:,} rows x {df.shape[1]} cols")
    print(f"  Fasting glucose (LBXGLU) available for "
          f"{df['LBXGLU'].notna().sum():,} / {len(df):,} rows "
          f"({df['LBXGLU'].notna().sum()/len(df)*100:.1f}%)")
    return df


# ===========================================================================
# SECTION 2: Age filter
# ===========================================================================
def filter_age(df: pd.DataFrame) -> pd.DataFrame:
    """Restricts to 15–54 years to match NFHS-5 age coverage."""
    print(f"\n[2/5] Filtering to age {AGE_MIN}–{AGE_MAX} years...")
    before = len(df)
    df = df[df["RIDAGEYR"].between(AGE_MIN, AGE_MAX)].copy()
    after  = len(df)
    print(f"  Retained: {after:,} / {before:,} rows  "
          f"(dropped {before-after:,} outside age range)")
    return df


# ===========================================================================
# SECTION 3: Recode and rename columns
# ===========================================================================
def recode_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Renames NHANES columns to NFHS-5 schema and recodes categorical variables.
    """
    print("\n[3/5] Recoding and renaming columns to NFHS-5 schema...")

    # Sex: NHANES 1=Male->1, 2=Female->0
    df["sex"] = np.where(df["RIAGENDR"] == NHANES_MALE, 1,
                np.where(df["RIAGENDR"] == NHANES_FEMALE, 0, np.nan))
    n_male   = (df["sex"] == 1).sum()
    n_female = (df["sex"] == 0).sum()
    print(f"  sex: male={n_male:,}  female={n_female:,}  "
          f"null={df['sex'].isna().sum():,}")

    # Rename BP columns dynamically based on availability (mapping BPXSY1 or BPXOSY1 to shb18s, etc.)
    rename_dict = {
        "BMXBMI":   "bmi",      # BMI (kg/m²)
        "BMXWAIST": "s305",     # Waist circumference (cm)
        "BMXHIP":   "s306",     # Hip circumference (cm)
        "RIDAGEYR": "v012",     # Age (years)
    }
    if "BPXSY1" in df.columns:
        rename_dict["BPXSY1"] = "shb18s"
    elif "BPXOSY1" in df.columns:
        rename_dict["BPXOSY1"] = "shb18s"
        
    if "BPXDI1" in df.columns:
        rename_dict["BPXDI1"] = "shb18d"
    elif "BPXODI1" in df.columns:
        rename_dict["BPXODI1"] = "shb18d"

    df = df.rename(columns=rename_dict)

    # Urban/rural: no clean urban/rural variable available in NHANES public files.
    # Set all to 1 (urban proxy) because NHANES oversamples metropolitan statistical areas.
    df["v025"] = 1
    print("  v025: set to 1 (urban proxy) for all rows — "
          "no NHANES urban/rural variable available")

    # Wealth quintile: bin INDFMPIR (income-poverty ratio) into quintiles 1-5 using pd.qcut
    # This creates equal-frequency groups based on sample quantiles.
    df["v190"] = pd.qcut(
        df["INDFMPIR"],
        q=5,
        labels=[1, 2, 3, 4, 5]
    ).astype("float64")
    n_v190_null = df["v190"].isna().sum()
    print(f"  v190 (wealth quintile from INDFMPIR via pd.qcut): "
          f"{df['v190'].notna().sum():,} non-null  {n_v190_null:,} null")

    # Keep raw outcome signals under audit names
    df["_lbxglu"] = df["LBXGLU"].copy()
    df["_diq010"] = df["DIQ010"].copy()

    # Drop original NHANES-named columns
    df.drop(columns=["RIAGENDR", "INDFMPIR", "LBXGLU", "DIQ010"],
            inplace=True, errors="ignore")

    return df


# ===========================================================================
# SECTION 4: Quality fixes
# ===========================================================================
def apply_quality_fixes(df: pd.DataFrame) -> pd.DataFrame:
    """
    Plausibility caps and sentinel masking, matching NFHS-5 preprocessing.
    Note: NHANES uses a stricter data collection protocol (trained examiners,
    calibrated equipment) so sentinel-value contamination is rare. We still
    apply caps to handle any edge cases.
    """
    print("\n[4/5] Applying quality fixes...")

    # BP = 0 sentinel (physiologically impossible)
    for col, label in [("shb18s", "SBP"), ("shb18d", "DBP")]:
        before = df[col].isna().sum()
        df[col] = df[col].where(df[col] != 0, np.nan)
        masked  = df[col].isna().sum() - before
        if masked > 0:
            print(f"  {col}: masked {masked:,} zero-BP values -> NaN")

    # Plausibility caps
    caps = [
        ("shb18s", SBP_MAX,   "SBP > 300 mmHg"),
        ("shb18d", DBP_MAX,   "DBP > 200 mmHg"),
        ("bmi",    BMI_MAX,   "BMI > 80 kg/m²"),
        ("s305",   WAIST_MAX, "Waist > 200 cm"),
        ("s306",   HIP_MAX,   "Hip > 200 cm"),
        ("_lbxglu", GLUCOSE_MAX, "Fasting glucose > 600 mg/dL"),
    ]
    for col, cap, desc in caps:
        if col not in df.columns:
            continue
        above = (df[col] > cap).sum()
        df[col] = df[col].where(df[col] <= cap, np.nan)
        if above > 0:
            print(f"  {col}: capped {above:,} values ({desc}) -> NaN")

    # Derived: waist_hip_ratio (cap at 3.0 as in NFHS-5)
    s306_safe = df["s306"].where(df["s306"] > 0, np.nan)
    df["waist_hip_ratio"] = df["s305"] / s306_safe
    valid_whr = df["waist_hip_ratio"].notna().sum()
    above_cap = (df["waist_hip_ratio"] > 3.0).sum(skipna=True)
    df["waist_hip_ratio"] = df["waist_hip_ratio"].where(
        df["waist_hip_ratio"] <= 3.0, np.nan)
    print(f"  waist_hip_ratio: {valid_whr:,} non-null  "
          f"{above_cap:,} capped at 3.0")

    return df


# ===========================================================================
# SECTION 5: Outcome derivation
# ===========================================================================
def derive_outcome(df: pd.DataFrame) -> pd.DataFrame:
    """
    NHANES outcome: fasting glucose OR self-reported diagnosis.

    THRESHOLD DIFFERENCE (documented for methodological transparency):
      NFHS-5:  shb74 >= 140 mg/dL  (random/post-prandial; more permissive)
      NHANES:  LBXGLU >= 126 mg/dL (fasting; gold-standard WHO criterion)

    Because NHANES measures FASTING glucose, the 126 mg/dL threshold is
    correct and comparable to clinical guidelines. The NFHS-5 measurement
    was random/non-fasting, so a higher threshold (140) was required to
    avoid over-diagnosis of post-prandial spikes.

    The net effect: NHANES prevalence will likely be LOWER than NFHS-5
    (fasting 126 catches only true diabetics; random 140 catches some
    normal post-prandial responses in pre-diabetics).
    """
    print("\n[5/5] Deriving outcome label...")
    print("  NHANES rule: outcome=1 if (LBXGLU>=126) OR (DIQ010==1)")
    print("  NFHS-5 rule: outcome=1 if (shb74>=140)  OR (shb56==1) OR (shb57==1)")
    print("  THRESHOLD NOTE: 126 mg/dL fasting != 140 mg/dL random — see module docstring.")

    # NHANES uses fasting glucose ≥126 mg/dL vs NFHS-5 random glucose ≥140 mg/dL — key methodological difference documented in paper Section 8
    glucose_pos  = df["_lbxglu"] >= FASTING_DM_THRESHOLD
    diagnosed    = df["_diq010"] == DIQ_YES

    # Mask DIQ010 non-diagnostic codes as null
    diq_valid    = df["_diq010"].isin([DIQ_YES, DIQ_NO, DIQ_BORDERLINE])
    diagnosed    = diagnosed & diq_valid

    any_positive = glucose_pos | diagnosed
    all_null     = df["_lbxglu"].isna() & ~diq_valid
    df["outcome"] = np.where(all_null, np.nan, any_positive.astype(float))

    total      = len(df)
    null_n     = df["outcome"].isna().sum()
    valid_n    = total - null_n
    positive_n = (df["outcome"] == 1).sum()
    negative_n = (df["outcome"] == 0).sum()

    print(f"\n  Total rows:           {total:,}")
    print(f"  Null outcome (excl):  {null_n:,}  ({null_n/total*100:.1f}%)")
    print(f"  Rows with outcome:    {valid_n:,}")
    print(f"  outcome=0 (negative): {negative_n:,}  ({negative_n/valid_n*100:.2f}%)")
    print(f"  outcome=1 (positive): {positive_n:,}  ({positive_n/valid_n*100:.2f}%)")
    print(f"  Diabetic prevalence:  {positive_n/valid_n*100:.2f}%")

    # Signal breakdown
    pos_mask     = df["outcome"] == 1
    gluc_only    = (glucose_pos  & ~diagnosed & pos_mask).sum()
    diag_only    = (~glucose_pos & diagnosed  & pos_mask).sum()
    both         = (glucose_pos  & diagnosed  & pos_mask).sum()
    gluc_na_diag = (~glucose_pos & diagnosed  & pos_mask & df["_lbxglu"].isna()).sum()
    print(f"\n  Signal breakdown (outcome=1):")
    print(f"    LBXGLU>=126 only:  {gluc_only:,}")
    print(f"    DIQ010=1 only:     {diag_only:,}  (incl. {gluc_na_diag:,} with no glucose data)")
    print(f"    Both signals:      {both:,}")

    return df.dropna(subset=["outcome"]).copy()


# ===========================================================================
# SECTION 6: Save and report
# ===========================================================================
def save_and_report(df: pd.DataFrame):
    """Selects output columns, saves CSV, prints aggregate stats only."""
    df["outcome"] = df["outcome"].astype(int)

    missing = [c for c in OUTPUT_COLS if c not in df.columns]
    if missing:
        print(f"[WARN] Missing output columns: {missing}")
    avail = [c for c in OUTPUT_COLS if c in df.columns]
    df_out = df[avail].copy()

    df_out.to_csv(OUTPUT_CSV, index=False)
    size_mb = os.path.getsize(OUTPUT_CSV) / 1024**2
    print(f"\n[SAVE] {OUTPUT_CSV}  —  "
          f"{df_out.shape[0]:,} rows x {df_out.shape[1]} cols  ({size_mb:.1f} MB)")

    sep = "=" * 72
    total = len(df_out)
    print(f"\n{sep}")
    print("NHANES 2017-2020 PREPROCESSED — AGGREGATE REPORT")
    print("No individual respondent data printed below.")
    print(sep)

    print(f"\n[1] SHAPE")
    print(f"    Rows: {total:,}   Cols: {df_out.shape[1]}")
    female = (df_out["sex"] == 0).sum()
    male   = (df_out["sex"] == 1).sum()
    print(f"    Female (sex=0): {female:,}  ({female/total*100:.1f}%)")
    print(f"    Male   (sex=1): {male:,}  ({male/total*100:.1f}%)")

    print(f"\n[2] CLASS DISTRIBUTION")
    vc = df_out["outcome"].value_counts().sort_index()
    for lbl, cnt in vc.items():
        print(f"    outcome={int(lbl)}: {cnt:,}  ({cnt/total*100:.2f}%)")
    print(f"    Diabetic prevalence:   {vc.get(1,0)/total*100:.2f}%")
    print(f"    Class imbalance (0:1): {vc.get(0,0)/max(vc.get(1,1),1):.2f}:1")

    print(f"\n[3] CLASS DISTRIBUTION BY SEX")
    for sv, sl in [(0, "Female"), (1, "Male")]:
        g = df_out[df_out["sex"] == sv]
        n = len(g)
        if n == 0:
            continue
        p = (g["outcome"] == 1).sum()
        print(f"    {sl} (n={n:,}): positive={p:,}  prevalence={p/n*100:.2f}%")

    print(f"\n[4] NULL COUNTS PER COLUMN")
    nc  = df_out.isnull().sum()
    np_ = (nc / total * 100).round(2)
    print(pd.DataFrame({"null_count": nc, "null_%": np_,
                        "non_null": total - nc}).to_string())

    print(f"\n[5] BIOMARKER SUMMARY STATISTICS")
    bio = ["shb18s", "shb18d", "bmi", "s305", "s306", "waist_hip_ratio"]
    for col in bio:
        if col not in df_out.columns:
            continue
        s = df_out[col].dropna()
        if len(s) == 0:
            print(f"  {col}: all NaN")
            continue
        print(f"  {col:<20}: n={len(s):,}  mean={s.mean():.2f}  "
              f"median={s.median():.2f}  std={s.std():.2f}  "
              f"[{s.min():.1f}, {s.max():.1f}]")

    print(f"\n[6] FASTING GLUCOSE DISTRIBUTION (_lbxglu, audit only)")
    if "_lbxglu" in df_out.columns:
        bins   = [0, 70, 100, 126, 200, 600]
        labels = ["<70 (hypoglycaemic)", "70-99 (normal)",
                  "100-125 (pre-diabetic IFG)", "126-199 (DM fasting threshold+)",
                  "200-600 (very high)"]
        try:
            cuts = pd.cut(df_out["_lbxglu"], bins=bins, labels=labels, right=False)
            print(cuts.value_counts().sort_index().to_string())
        except Exception as e:
            print(f"  (binning failed: {e})")

    print(f"\n[7] METHODOLOGICAL NOTES")
    print("  - Glucose threshold: 126 mg/dL FASTING (NHANES) vs 140 mg/dL RANDOM (NFHS-5)")
    print("  - BP instrument: oscillometric (BPXOSY1/BPXODI1) vs auscultatory (NFHS-5)")
    print("  - Urban/rural: all set to 1 (no NHANES equivalent for v025)")
    print("  - BMI: direct measure (no x100 scaling unlike NFHS-5 ha40)")
    print("  - Timing vars shb53/54/73 absent — imputed as median in Spark pipeline")
    print("  - Lifestyle vars s731a-i, s708, s711, s720, v463z absent — median imputed")
    print("  - IPW: not applied (NHANES is test set only)")
    print("  - Age: restricted to 15-54 to match NFHS-5 women+men combined range")

    print(f"\n{sep}")
    print("END OF REPORT — no respondent-level data printed.")
    print(sep)


if __name__ == "__main__":
    print("=" * 72)
    print("NHANES 2017-2020 PREPROCESSING PIPELINE")
    print("=" * 72)

    df = load_nhanes()
    df = filter_age(df)
    df = recode_columns(df)
    df = apply_quality_fixes(df)
    df = derive_outcome(df)
    save_and_report(df)
