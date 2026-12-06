"""
src/nfhs5_preprocess_men.py
---------------------------
NFHS-5 IAMR7EDT (Men's Individual Recode) preprocessing pipeline.

Reads IAMR7EFL.DTA (Stata format) from dataset/IAMR7EDT/ or IAMR7EDT.zip,
applies data quality fixes, derives the composite outcome label, and writes:

    dataset/nfhs5_men_processed.csv

KEY DIFFERENCES FROM WOMEN'S PIPELINE (nfhs5_preprocess.py):
  - Input format: Stata .DTA (not flat ASCII .DAT) — read via pd.read_stata()
  - BMI:          NOT available in Men's Recode (no hb40/ha40 equivalent)
  - Biomarkers:   SMB prefix: smb74 (glucose), smb18s/d (BP), smb56/57 (diag/meds)
  - Demographics: mv012 (age), mv025 (urban/rural), mv190 (wealth)
  - Dietary vars: sm630a-sm630i  (women's pipeline uses s731a-i)
  - Tobacco:      sm607 (bidis), mv463z (smokes nothing composite)
                  sm711 in men = "wife employed for cash" — excluded
  - Alcohol:      sm619 (do you drink alcohol)

VARIABLE INVENTORY (confirmed from IAMR7EFL.DCT / .DO / .MAP):
  smb74   Glucose level (mg/dL)
  smb18s  First systolic BP reading (mmHg)
  smb18d  First diastolic BP reading (mmHg)
  smb305  Waist circumference (cm)
  smb306  Hip circumference (cm)
  smb56   Told high blood glucose by doctor (2+ occasions)
  smb57   Currently taking prescribed glucose-lowering medicine
  mv012   Current age (years)
  mv025   Type of place of residence (1=urban, 2=rural)
  mv190   Wealth index combined (1=poorest...5=richest)
  mv463z  Smokes nothing (1=smokes nothing)
  sm607   Currently smokes bidis (1=every day, 2=some days, 3=not at all)
  sm619   Drinks alcohol (0=No, 1=Yes)
  sm630a  Frequency: milk or curd
  sm630b  Frequency: pulses or beans
  sm630c  Frequency: dark green leafy vegetable
  sm630d  Frequency: fruits
  sm630e  Frequency: eggs
  sm630f  Frequency: fish
  sm630g  Frequency: chicken or meat
  sm630h  Frequency: fried food (unhealthy)
  sm630i  Frequency: aerated drinks (unhealthy)

DATA PRIVACY RULES:
  - Never print df.head(), individual rows, or any respondent values.
  - All output is aggregate only. Complies with DHS DUA.

Usage (from project root):
    python3 src/nfhs5_preprocess_men.py

Output:
    dataset/nfhs5_men_processed.csv
"""

import os
import sys
import zipfile
import io
import numpy as np
import pandas as pd

try:
    from sklearn.linear_model import LogisticRegression as _SklearnLR
    from sklearn.preprocessing import StandardScaler as _SklearnScaler
    _SKLEARN_AVAILABLE = True
except ImportError:
    _SKLEARN_AVAILABLE = False
    print("[WARN] scikit-learn not found — IPW weights will default to 1.0.")

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
ZIP_PATH    = "dataset/IAMR7EDT.zip"
DTA_DIR     = "dataset/IAMR7EDT"
DTA_NAME    = "IAMR7EFL.DTA"
OUTPUT_PATH = "dataset/nfhs5_men_processed.csv"

# All target variables to load from the DTA
LOAD_COLS = [
    # Biomarkers
    "smb74", "smb18s", "smb18d", "smb305", "smb306",
    # Outcome signals
    "smb56", "smb57",
    # Demographics
    "mv012", "mv025", "mv190",
    # Tobacco
    "mv463z", "sm607",
    # Alcohol
    "sm619",
    # Dietary frequency (0=Never,1=Daily,2=Weekly,3=Occasionally)
    "sm630a", "sm630b", "sm630c", "sm630d", "sm630e",
    "sm630f", "sm630g", "sm630h", "sm630i",
]

# Final output columns — no identifiers
OUTPUT_COLS = [
    "smb74", "smb18s", "smb18d",
    "smb305", "smb306", "waist_hip_ratio",
    "mv012", "mv025", "mv190",
    "sm630a", "sm630b", "sm630c", "sm630d", "sm630e",
    "sm630f", "sm630g", "sm630h", "sm630i",
    "sm607", "sm619", "mv463z",
    "ipw_weight",
    "outcome",
]

MISSING_SENTINELS  = {9, 99, 999, 996, 997, 998, 9996, 9997, 9998, 9999}
BP_ZERO_SENTINEL_COLS = {"smb18s", "smb18d"}
GLUCOSE_CAP = 600.0
WHR_CAP     = 3.0


# ===========================================================================
# SECTION 0: Variable inventory report (metadata only — no data loaded)
# ===========================================================================
def report_variable_inventory():
    sep = "-" * 72
    print(f"\n{sep}")
    print("MEN'S RECODE VARIABLE INVENTORY (IAMR7EDT — IAMR7EFL.DCT/DO/MAP)")
    print(sep)
    inventory = [
        ("smb74",  "Glucose level (mg/dL)"),
        ("smb18s", "First systolic BP reading (mmHg)"),
        ("smb18d", "First diastolic BP reading (mmHg)"),
        ("smb305", "Waist circumference (cm)"),
        ("smb306", "Hip circumference (cm)"),
        ("smb56",  "Told high blood glucose by doctor (2+ occasions)"),
        ("smb57",  "Currently taking prescribed glucose-lowering medicine"),
        ("mv012",  "Current age (years)"),
        ("mv025",  "Type of place of residence (1=urban, 2=rural)"),
        ("mv190",  "Wealth index combined (1=poorest...5=richest)"),
        ("mv463z", "Smokes nothing (1=yes)"),
        ("sm607",  "Currently smokes bidis (1=every day, 2=some days, 3=not at all)"),
        ("sm619",  "Drinks alcohol (0=No, 1=Yes)"),
        ("sm630a", "Diet frequency: milk or curd"),
        ("sm630b", "Diet frequency: pulses or beans"),
        ("sm630c", "Diet frequency: dark green leafy vegetable"),
        ("sm630d", "Diet frequency: fruits"),
        ("sm630e", "Diet frequency: eggs"),
        ("sm630f", "Diet frequency: fish"),
        ("sm630g", "Diet frequency: chicken or meat"),
        ("sm630h", "Diet frequency: fried food (unhealthy)"),
        ("sm630i", "Diet frequency: aerated drinks (unhealthy)"),
    ]
    print(f"  Total records: 111,179 men (from IAMR7EFL.FRQ CSPro summary)")
    print(f"  Input format:  Stata .DTA (pd.read_stata)")
    print()
    for vname, label in inventory:
        print(f"  {vname:<10} {label}")
    print()
    print("  ABSENT: hb40/ha40 (BMI x100) — NOT in Men's Recode.")
    print("  ABSENT: s731a-i — men's dietary equivalent is sm630a-i.")
    print("  ABSENT: s711   — men's sm711 = 'wife employed for cash', excluded.")
    print(sep)


# ===========================================================================
# SECTION 1: Load Stata DTA
# ===========================================================================
def load_stata(missing_cols_ok=True) -> pd.DataFrame:
    """
    Loads IAMR7EFL.DTA via pd.read_stata, selecting only LOAD_COLS.
    Tries the pre-extracted directory first, then falls back to the zip.
    PRIVACY: no individual cell values printed.
    """
    dta_path = os.path.join(DTA_DIR, DTA_NAME)

    def _read(fh_or_path, label):
        print(f"  Reading from: {label}")
        # convert_categoricals=False: keep raw numeric codes, not string labels
        df = pd.read_stata(
            fh_or_path,
            columns=LOAD_COLS,
            convert_categoricals=False,
            convert_dates=False,
            preserve_dtypes=False,
        )
        return df

    if os.path.isfile(dta_path):
        size_mb = os.path.getsize(dta_path) / 1024**2
        print(f"  Found DTA: {dta_path}  ({size_mb:.0f} MB)")
        df = _read(dta_path, dta_path)
    elif os.path.isfile(ZIP_PATH):
        print(f"  DTA not in directory — reading from zip: {ZIP_PATH}")
        with zipfile.ZipFile(ZIP_PATH) as z:
            with z.open(DTA_NAME) as fh:
                data = fh.read()
        df = _read(io.BytesIO(data), f"{ZIP_PATH}/{DTA_NAME}")
    else:
        print(f"[ERROR] Neither {dta_path} nor {ZIP_PATH} found.")
        sys.exit(1)

    print(f"  Loaded: {df.shape[0]:,} rows x {df.shape[1]} columns")

    # Report which requested columns were actually loaded
    loaded   = set(df.columns.str.lower())
    missing  = [c for c in LOAD_COLS if c not in loaded]
    if missing:
        print(f"  [WARN] {len(missing)} requested columns absent from DTA: {missing}")
    else:
        print(f"  All {len(LOAD_COLS)} requested columns loaded successfully.")

    # Normalise column names to lowercase
    df.columns = df.columns.str.lower()
    return df


# ===========================================================================
# SECTION 2: Data quality fixes
# ===========================================================================
def apply_quality_fixes(df: pd.DataFrame) -> pd.DataFrame:
    """
    Sentinel masking, BP-zero fix, glucose cap.
    Mirrors women's pipeline. Float sentinel codes (999.5, 999.6) handled
    for smb305/smb306 (waist/hip stored with 1 decimal in Stata).
    """
    print("\n[FIX a] Applying sentinel -> NaN masking...")
    for col in LOAD_COLS:
        if col not in df.columns:
            continue
        df[col] = pd.to_numeric(df[col], errors="coerce")
        col_max = df[col].max(skipna=True)
        if pd.isna(col_max):
            continue
        n_digits  = len(str(int(col_max)))
        sentinels = [v for v in MISSING_SENTINELS if len(str(v)) <= n_digits]
        before    = df[col].isna().sum()
        df[col]   = df[col].replace(sentinels, np.nan)
        # Float sentinel codes for waist/hip
        if col in ("smb305", "smb306"):
            df[col] = df[col].where(~df[col].between(999.0, 999.9), np.nan)
        masked = df[col].isna().sum() - before
        if masked > 0:
            print(f"    {col:12s}: masked {masked:,} sentinel values -> NaN")

    print("\n[FIX b] Replacing BP=0 with NaN (physiologically impossible)...")
    for col in BP_ZERO_SENTINEL_COLS:
        if col in df.columns:
            before  = df[col].isna().sum()
            df[col] = df[col].where(df[col] != 0, np.nan)
            masked  = df[col].isna().sum() - before
            print(f"    {col:12s}: masked {masked:,} zero-BP values -> NaN")

    print(f"\n[FIX c] Capping smb74 at {GLUCOSE_CAP:.0f} mg/dL...")
    if "smb74" in df.columns:
        above = (df["smb74"] > GLUCOSE_CAP).sum()
        df["smb74"] = df["smb74"].where(df["smb74"] <= GLUCOSE_CAP, np.nan)
        print(f"    smb74: capped {above:,} values -> NaN")
        new_max = df["smb74"].max(skipna=True)
        print(f"    smb74 new max: {new_max:.1f} mg/dL")
    return df


# ===========================================================================
# SECTION 3: Derived features
# ===========================================================================
def derive_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Derives waist_hip_ratio from smb305/smb306.
    BMI is NOT derived — it is not available in the Men's Recode.
    """
    print("\n[DERIVE] Computing waist_hip_ratio = smb305 / smb306...")
    s306_safe = df["smb306"].where(df["smb306"] > 0, np.nan)
    df["waist_hip_ratio"] = df["smb305"] / s306_safe
    valid = df["waist_hip_ratio"].notna().sum()
    print(f"    waist_hip_ratio: {valid:,} non-null  "
          f"(mean={df['waist_hip_ratio'].mean():.4f}, "
          f"median={df['waist_hip_ratio'].median():.4f})")
    above = (df["waist_hip_ratio"] > WHR_CAP).sum(skipna=True)
    df["waist_hip_ratio"] = df["waist_hip_ratio"].where(
        df["waist_hip_ratio"] <= WHR_CAP, np.nan)
    print(f"    [FIX] WHR cap at {WHR_CAP}: {above:,} values -> NaN  "
          f"(new max={df['waist_hip_ratio'].max(skipna=True):.4f})")
    return df


# ===========================================================================
# SECTION 4: Outcome label derivation
# ===========================================================================
def derive_outcome(df: pd.DataFrame) -> pd.DataFrame:
    """
    outcome=1 if smb74>=140 OR smb57==1 OR smb56==1
    outcome=0 if none of the above
    outcome=NaN if all three signals are null (row excluded from training)
    Identical logic to women's pipeline.
    """
    print("\n[OUTCOME] Deriving outcome label...")
    glucose_positive = df["smb74"] >= 140
    medicated        = df["smb57"] == 1
    diagnosed        = df["smb56"] == 1
    any_positive     = glucose_positive | medicated | diagnosed
    all_null         = df["smb74"].isna() & df["smb57"].isna() & df["smb56"].isna()
    df["outcome"]    = np.where(all_null, np.nan, any_positive.astype(float))

    total      = len(df)
    null_outcm = df["outcome"].isna().sum()
    valid_rows = total - null_outcm
    positive   = (df["outcome"] == 1).sum()
    negative   = (df["outcome"] == 0).sum()
    prevalence = positive / valid_rows * 100 if valid_rows > 0 else 0.0

    print(f"  Total rows:           {total:,}")
    print(f"  Null outcome (excl):  {null_outcm:,}  "
          f"({null_outcm / total * 100:.1f}%)")
    print(f"  Rows with outcome:    {valid_rows:,}")
    print(f"  outcome=0 (negative): {negative:,}  "
          f"({negative / valid_rows * 100:.1f}%)")
    print(f"  outcome=1 (positive): {positive:,}  "
          f"({positive / valid_rows * 100:.1f}%)")
    print(f"  Diabetic prevalence:  {prevalence:.2f}%")

    pos_mask     = df["outcome"] == 1
    glucose_only = (glucose_positive & ~medicated & ~diagnosed & pos_mask).sum()
    meds_only    = (~glucose_positive & medicated & ~diagnosed & pos_mask).sum()
    diag_only    = (~glucose_positive & ~medicated & diagnosed & pos_mask).sum()
    multi        = positive - glucose_only - meds_only - diag_only
    print(f"  Signal breakdown (outcome=1 rows):")
    print(f"    smb74>=140 only:     {glucose_only:,}")
    print(f"    smb57=1 only (meds): {meds_only:,}")
    print(f"    smb56=1 only (diag): {diag_only:,}")
    print(f"    Multiple signals:    {multi:,}")
    return df


# ===========================================================================
# SECTION 5: IPW weight computation
# ===========================================================================
def compute_ipw_weights(df: pd.DataFrame) -> pd.DataFrame:
    """
    P(smb56=1 | mv190, mv025) propensity model to correct diagnosis-access
    confound. Diagnosis-only positives: smb56=1 AND smb74<140 AND smb57!=1.
    IPW cap: 10x. Mirrors women's pipeline exactly.
    PRIVACY: no individual values printed.
    """
    IPW_CAP = 10.0
    print("\n[IPW] Computing diagnosis-access propensity weights...")
    df["ipw_weight"] = 1.0

    if not _SKLEARN_AVAILABLE:
        print("  [SKIP] sklearn unavailable — ipw_weight=1.0 for all rows.")
        return df

    fit_mask = df["smb56"].notna() & df["mv190"].notna() & df["mv025"].notna()
    n_fit    = fit_mask.sum()
    print(f"  Fit rows (non-null smb56/mv190/mv025): {n_fit:,}")
    if n_fit < 100:
        print("  [SKIP] Insufficient rows.")
        return df

    X_fit   = df.loc[fit_mask, ["mv190", "mv025"]].values.astype(float)
    y_fit   = (df.loc[fit_mask, "smb56"] == 1).astype(int).values
    n_pos   = y_fit.sum()
    print(f"  Propensity target: smb56=1 count={n_pos:,}  "
          f"smb56!=1 count={len(y_fit)-n_pos:,}")

    scaler   = _SklearnScaler()
    X_fit_s  = scaler.fit_transform(X_fit)
    lr_prop  = _SklearnLR(max_iter=500, class_weight="balanced",
                          solver="lbfgs", random_state=42)
    lr_prop.fit(X_fit_s, y_fit)

    c_v190, c_v025 = lr_prop.coef_[0]
    print(f"  Propensity LR: intercept={lr_prop.intercept_[0]:.4f}, "
          f"mv190={c_v190:.4f}, mv025={c_v025:.4f}")
    print(f"  (Positive mv190 coef => higher wealth => higher P(diagnosed))")

    score_mask = df["mv190"].notna() & df["mv025"].notna()
    X_all      = df.loc[score_mask, ["mv190", "mv025"]].values.astype(float)
    p_diag     = np.clip(
        lr_prop.predict_proba(scaler.transform(X_all))[:, 1], 0.01, 0.99
    )

    glucose_elevated = df["smb74"] >= 140
    medicated        = df["smb57"] == 1
    diagnosed_only   = (df["smb56"] == 1) & ~glucose_elevated & ~medicated
    diag_only_local  = diagnosed_only[score_mask].values
    n_diag_only      = diag_only_local.sum()
    print(f"  Diagnosis-only rows (to re-weight): {n_diag_only:,}")

    ipw_vals = np.ones(score_mask.sum())
    ipw_vals[ diag_only_local] = 1.0 / p_diag[ diag_only_local]
    ipw_vals[~diag_only_local] = 1.0 / (1.0 - p_diag[~diag_only_local])
    ipw_vals = np.clip(ipw_vals, 1.0, IPW_CAP)
    df.loc[df.index[score_mask], "ipw_weight"] = ipw_vals

    wts = df["ipw_weight"]
    q75, q90, q99 = wts.quantile([0.75, 0.90, 0.99])
    print(f"  IPW distribution: min={wts.min():.4f}  max={wts.max():.4f}  "
          f"mean={wts.mean():.4f}  median={wts.median():.4f}")
    print(f"  p75={q75:.4f}  p90={q90:.4f}  p99={q99:.4f}")
    print(f"  Rows re-weighted (>1.0): {(wts > 1.0).sum():,} "
          f"({(wts > 1.0).sum()/len(df)*100:.1f}%)")
    print(f"  Rows at cap ({IPW_CAP:.0f}x): {(wts >= IPW_CAP).sum():,}")
    return df


# ===========================================================================
# SECTION 6: Save and final aggregate report
# ===========================================================================
def save_and_report(df: pd.DataFrame):
    """Drops null-outcome rows, saves CSV, prints aggregate stats only."""
    df_valid = df.dropna(subset=["outcome"]).copy()
    df_valid["outcome"] = df_valid["outcome"].astype(int)

    missing   = [c for c in OUTPUT_COLS if c not in df_valid.columns]
    if missing:
        print(f"[WARN] Missing output columns: {missing}")
    avail_out = [c for c in OUTPUT_COLS if c in df_valid.columns]
    df_out    = df_valid[avail_out]

    out_dir = os.path.dirname(OUTPUT_PATH)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    print(f"\n[SAVE] Writing {df_out.shape[0]:,} rows x "
          f"{df_out.shape[1]} cols -> {OUTPUT_PATH}")
    df_out.to_csv(OUTPUT_PATH, index=False)
    print(f"       Saved successfully.")

    sep = "=" * 72
    total_valid = len(df_out)
    print(f"\n{sep}")
    print("NFHS-5 MEN'S RECODE — FINAL AGGREGATE REPORT")
    print("No individual respondent data printed below.")
    print(sep)

    print(f"\n[1] FINAL DATASET SHAPE")
    print(f"    Rows:    {total_valid:,}")
    print(f"    Columns: {df_out.shape[1]}")
    print(f"    NOTE: BMI not available in Men's Recode — omitted.")

    print(f"\n[2] CLASS DISTRIBUTION")
    vc = df_out["outcome"].value_counts().sort_index()
    for label, count in vc.items():
        print(f"    outcome={int(label)}: {count:,}  ({count/total_valid*100:.2f}%)")
    print(f"    Diabetic prevalence:   {vc.get(1,0)/total_valid*100:.2f}%")
    print(f"    Class imbalance (0:1): {vc.get(0,0)/max(vc.get(1,1),1):.2f}:1")

    print(f"\n[3] NULL COUNTS PER FEATURE COLUMN")
    feat_cols = [c for c in avail_out if c != "outcome"]
    null_ct   = df_out[feat_cols].isnull().sum()
    null_pct  = (null_ct / total_valid * 100).round(2)
    print(pd.DataFrame({"null_count": null_ct, "null_%": null_pct,
                        "non_null": total_valid - null_ct}).to_string())

    print(f"\n[4] smb74 (Glucose mg/dL) SUMMARY STATISTICS")
    print(df_out[["smb74"]].describe().round(3).to_string())

    print(f"\n[5] Blood Pressure SUMMARY STATISTICS")
    bp_cols = [c for c in ["smb18s", "smb18d"] if c in df_out.columns]
    if bp_cols:
        print(df_out[bp_cols].describe().round(2).to_string())

    print(f"\n[6] waist_hip_ratio SUMMARY STATISTICS")
    if "waist_hip_ratio" in df_out.columns:
        print(df_out[["waist_hip_ratio"]].describe().round(4).to_string())

    print(f"\n[7] GLUCOSE RANGE DISTRIBUTION (smb74, mg/dL)")
    bins   = [0, 70, 100, 126, 140, 200, 500, 999]
    labels = ["<70 (hypoglycaemic)", "70-99 (normal)", "100-125 (pre-diabetic)",
              "126-139 (WHO fasting DM threshold)", "140-199 (outcome positive zone)",
              "200-499 (high random glucose)", ">=500 (check sentinels)"]
    try:
        cuts = pd.cut(df_out["smb74"], bins=bins, labels=labels, right=False)
        print(cuts.value_counts().sort_index().to_string())
    except Exception as e:
        print(f"    (Could not bin smb74: {e})")

    LIFESTYLE = {
        "sm630a": "Milk/curd freq",           "sm630b": "Pulses freq",
        "sm630c": "Dark green veg freq",       "sm630d": "Fruits freq",
        "sm630e": "Eggs freq",                 "sm630f": "Fish freq",
        "sm630g": "Chicken/meat freq",         "sm630h": "Fried food freq",
        "sm630i": "Aerated drinks freq",       "sm607":  "Smokes bidis",
        "sm619":  "Drinks alcohol",            "mv463z": "Smokes nothing (composite)",
    }
    FREQ_LABELS = {0: "Never", 1: "Daily", 2: "Weekly", 3: "Occasionally"}

    print(f"\n[8] LIFESTYLE VARIABLE AGGREGATE REPORT")
    print(f"    Total rows: {total_valid:,}")
    for col, desc in LIFESTYLE.items():
        if col not in df_out.columns:
            print(f"    {col:<8}: NOT IN OUTPUT")
            continue
        non_null = df_out[col].notna().sum()
        null_n   = df_out[col].isna().sum()
        print(f"    {col:<8}: non-null={non_null:,}  null={null_n:,}  "
              f"null_rate={null_n/total_valid*100:.1f}%  | {desc}")
        for val, cnt in df_out[col].value_counts(dropna=True).sort_index().items():
            try:
                lbl = FREQ_LABELS.get(int(val), str(int(val)))
                pct = cnt / non_null * 100 if non_null > 0 else 0
                print(f"               {int(val)}={lbl:<14} {cnt:>8,}  ({pct:.1f}%)")
            except Exception:
                pass

    print(f"\n[9] IPW WEIGHT DISTRIBUTION")
    if "ipw_weight" in df_out.columns:
        wts = df_out["ipw_weight"]
        q75, q90, q99 = wts.quantile([0.75, 0.90, 0.99])
        print(f"    Rows re-weighted: {(wts > 1.0).sum():,} "
              f"({(wts > 1.0).sum()/total_valid*100:.1f}%)")
        print(f"    min={wts.min():.4f}  max={wts.max():.4f}  "
              f"mean={wts.mean():.4f}  median={wts.median():.4f}")
        print(f"    p75={q75:.4f}  p90={q90:.4f}  p99={q99:.4f}")
        print(f"    Rows at cap (10x): {(wts >= 10.0).sum():,}")

    print(f"\n{sep}")
    print("END OF REPORT — no respondent-level data printed.")
    print(sep)


# ===========================================================================
# Entry point
# ===========================================================================
if __name__ == "__main__":
    print("=" * 72)
    print("NFHS-5 MEN'S RECODE PREPROCESSING PIPELINE")
    print("=" * 72)

    print("\n[0/6] Variable inventory (confirmed from IAMR7EFL.DCT/DO/MAP)...")
    report_variable_inventory()

    print("\n[1/6] Loading Stata DTA file...")
    df = load_stata()
    print(f"  Loaded: {df.shape[0]:,} rows x {df.shape[1]} columns")

    print("\n[2/6] Applying data quality fixes...")
    df = apply_quality_fixes(df)

    print("\n[3/6] Deriving computed features...")
    df = derive_features(df)

    print("\n[4/6] Deriving outcome label...")
    df = derive_outcome(df)

    print("\n[5/6] Computing IPW weights...")
    df = compute_ipw_weights(df)

    print("\n[6/6] Saving and reporting...")
    save_and_report(df)
