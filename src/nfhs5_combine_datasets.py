"""
src/nfhs5_combine_datasets.py
------------------------------
Merges the women's and men's NFHS-5 processed CSVs into a single
combined training dataset, adding a binary `sex` column.

Input files:
    dataset/nfhs5_processed.csv          — women (645,921 rows, 28 cols)
    dataset/nfhs5_men_processed.csv      — men   (94,822 rows,  23 cols)

Output file:
    dataset/nfhs5_combined_processed.csv

COLUMN ALIGNMENT STRATEGY
--------------------------
Women's and men's recodes use different variable prefixes (SHB vs SMB,
v vs mv, s vs sm). This script renames men's columns to match the
women's schema, which is what config.py and spark_pipeline.py expect.

Explicit rename map (men's col -> combined col):
    smb74   -> shb74       Glucose level (mg/dL)
    smb18s  -> shb18s      First systolic BP reading
    smb18d  -> shb18d      First diastolic BP reading
    smb305  -> s305        Waist circumference (cm)
    smb306  -> s306        Hip circumference (cm)
    mv012   -> v012        Current age
    mv025   -> v025        Urban/rural residence
    mv190   -> v190        Wealth index combined
    mv463z  -> v463z       No tobacco composite
    sm607   -> s708        Bidi/tobacco smoking
    sm619   -> s720        Alcohol use
    sm630a  -> s731a       Diet: milk/curd frequency
    sm630b  -> s731b       Diet: pulses frequency
    sm630c  -> s731c       Diet: dark green veg frequency
    sm630d  -> s731d       Diet: fruits frequency
    sm630e  -> s731e       Diet: eggs frequency
    sm630f  -> s731f       Diet: fish frequency
    sm630g  -> s731g       Diet: chicken/meat frequency
    sm630h  -> s731h       Diet: fried food frequency
    sm630i  -> s731i       Diet: aerated drinks frequency

Columns absent in men's recode (set to NaN for all male rows):
    bmi        — no BMI module in Men's Recode (hb40/ha40 absent)
    shb53      — time since last ate (women's H04 record only)
    shb54      — time since last drank (women's H04 record only)
    shb73      — time of glucose reading (women's H04 record only)
    s711       — other tobacco use (women's W91 record module only)

Sex encoding:
    sex = 0   women (from nfhs5_processed.csv)
    sex = 1   men   (from nfhs5_men_processed.csv)

DATA PRIVACY RULES:
    - No individual row values printed. Aggregate stats only.
    - Complies with DHS Program DUA. See DUA_COMPLIANCE.md.

Usage (from project root):
    python3 src/nfhs5_combine_datasets.py
"""

import os
import sys
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
WOMEN_CSV   = "dataset/nfhs5_processed.csv"
MEN_CSV     = "dataset/nfhs5_men_processed.csv"
OUTPUT_CSV  = "dataset/nfhs5_combined_processed.csv"

# Men's column -> combined (women's-schema) column name
MEN_RENAME_MAP = {
    "smb74":  "shb74",   # Glucose
    "smb18s": "shb18s",  # Systolic BP
    "smb18d": "shb18d",  # Diastolic BP
    "smb305": "s305",    # Waist circumference
    "smb306": "s306",    # Hip circumference
    "mv012":  "v012",    # Age
    "mv025":  "v025",    # Urban/rural
    "mv190":  "v190",    # Wealth index
    "mv463z": "v463z",   # No-tobacco composite
    "sm607":  "s708",    # Bidi/tobacco smoking
    "sm619":  "s720",    # Alcohol use
    "sm630a": "s731a",   # Diet: milk/curd
    "sm630b": "s731b",   # Diet: pulses
    "sm630c": "s731c",   # Diet: dark green veg
    "sm630d": "s731d",   # Diet: fruits
    "sm630e": "s731e",   # Diet: eggs
    "sm630f": "s731f",   # Diet: fish
    "sm630g": "s731g",   # Diet: chicken/meat
    "sm630h": "s731h",   # Diet: fried food
    "sm630i": "s731i",   # Diet: aerated drinks
}

# Columns in combined schema that are absent from men's recode -> NaN for men
WOMEN_ONLY_COLS = {
    "bmi":   "No BMI module in Men's Recode (hb40/ha40 absent)",
    "shb53": "Time-since-ate (H04 record; women-only biomarker module)",
    "shb54": "Time-since-drank (H04 record; women-only biomarker module)",
    "shb73": "Time of glucose reading (H04 record; women-only)",
    "s711":  "Other tobacco use (W91 module; no male equivalent extracted)",
}

# Final column order for the combined CSV (matches women's schema + sex)
COMBINED_COLS = [
    "sex",           # NEW: 0=woman, 1=man
    # Biomarkers
    "shb74",         # Glucose (mg/dL)
    "shb18s",        # Systolic BP
    "shb18d",        # Diastolic BP
    "bmi",           # BMI (NaN for all men)
    "s305",          # Waist circumference
    "s306",          # Hip circumference
    "waist_hip_ratio",
    # Demographics
    "v012",          # Age
    "v025",          # Urban/rural
    "v190",          # Wealth index
    # Timing context (NaN for all men — women's H04 record only)
    "shb53",         # Hours since last ate
    "shb54",         # Hours since last drank (non-water)
    "shb73",         # Time of glucose reading (hhmm)
    # Dietary frequency
    "s731a", "s731b", "s731c", "s731d", "s731e",
    "s731f", "s731g", "s731h", "s731i",
    # Tobacco / alcohol
    "s708",          # Bidi smoking
    "s711",          # Other tobacco use (NaN for men)
    "s720",          # Alcohol use
    "v463z",         # No-tobacco composite
    # Weights and label
    "ipw_weight",
    "outcome",
]


# ===========================================================================
# Step 1: Load both files
# ===========================================================================
def load_files():
    print("[1/5] Loading input files...")
    if not os.path.isfile(WOMEN_CSV):
        print(f"  [ERROR] {WOMEN_CSV} not found. Run nfhs5_preprocess.py first.")
        sys.exit(1)
    if not os.path.isfile(MEN_CSV):
        print(f"  [ERROR] {MEN_CSV} not found. Run nfhs5_preprocess_men.py first.")
        sys.exit(1)

    df_w = pd.read_csv(WOMEN_CSV)
    df_m = pd.read_csv(MEN_CSV)

    print(f"  Women: {df_w.shape[0]:,} rows x {df_w.shape[1]} cols  ({WOMEN_CSV})")
    print(f"  Men:   {df_m.shape[0]:,} rows x {df_m.shape[1]} cols  ({MEN_CSV})")
    return df_w, df_m


# ===========================================================================
# Step 2: Add sex flag
# ===========================================================================
def add_sex_flag(df_w, df_m):
    print("\n[2/5] Adding sex flag (0=woman, 1=man)...")
    df_w = df_w.copy()
    df_m = df_m.copy()
    df_w["sex"] = 0
    df_m["sex"] = 1
    print(f"  Women: sex=0 assigned to {len(df_w):,} rows")
    print(f"  Men:   sex=1 assigned to {len(df_m):,} rows")
    return df_w, df_m


# ===========================================================================
# Step 3: Align men's schema to women's schema
# ===========================================================================
def align_men_schema(df_m):
    print("\n[3/5] Aligning men's column names to women's schema...")

    # Rename known mappings
    df_m = df_m.rename(columns=MEN_RENAME_MAP)
    renamed = list(MEN_RENAME_MAP.keys())
    print(f"  Renamed {len(renamed)} columns:")
    for old, new in MEN_RENAME_MAP.items():
        print(f"    {old:<12} -> {new}")

    # Add women-only columns as NaN for all male rows
    print(f"\n  Adding {len(WOMEN_ONLY_COLS)} women-only columns as NaN for men:")
    for col, reason in WOMEN_ONLY_COLS.items():
        df_m[col] = np.nan
        print(f"    {col:<10}: NaN  [{reason}]")

    return df_m


# ===========================================================================
# Step 4: Concatenate and finalise
# ===========================================================================
def concatenate(df_w, df_m):
    print("\n[4/5] Concatenating and finalising combined dataset...")

    # Validate both frames have all combined cols before concat
    missing_w = [c for c in COMBINED_COLS if c not in df_w.columns]
    missing_m = [c for c in COMBINED_COLS if c not in df_m.columns]
    if missing_w:
        print(f"  [WARN] Women's frame missing cols: {missing_w}")
    if missing_m:
        print(f"  [WARN] Men's frame missing cols (unexpected): {missing_m}")

    df_w_out = df_w[COMBINED_COLS].copy()
    df_m_out = df_m[COMBINED_COLS].copy()

    df_combined = pd.concat([df_w_out, df_m_out], ignore_index=True)

    # Enforce types
    df_combined["sex"]     = df_combined["sex"].astype(int)
    df_combined["outcome"] = df_combined["outcome"].astype(int)
    df_combined["v012"]    = pd.to_numeric(df_combined["v012"],  errors="coerce")
    df_combined["v025"]    = pd.to_numeric(df_combined["v025"],  errors="coerce")
    df_combined["v190"]    = pd.to_numeric(df_combined["v190"],  errors="coerce")

    print(f"  Combined shape: {df_combined.shape[0]:,} rows x {df_combined.shape[1]} cols")
    return df_combined


# ===========================================================================
# Step 5: Save and report
# ===========================================================================
def save_and_report(df):
    print(f"\n[5/5] Saving to {OUTPUT_CSV}...")
    df.to_csv(OUTPUT_CSV, index=False)
    size_mb = os.path.getsize(OUTPUT_CSV) / 1024**2
    print(f"  Saved: {df.shape[0]:,} rows x {df.shape[1]} cols  ({size_mb:.1f} MB)")

    sep = "=" * 72
    total = len(df)
    print(f"\n{sep}")
    print("NFHS-5 COMBINED DATASET — AGGREGATE REPORT")
    print("No individual respondent data printed below.")
    print(sep)

    # [1] Shape
    print(f"\n[1] SHAPE")
    print(f"    Total rows:    {total:,}")
    print(f"    Women (sex=0): {(df['sex']==0).sum():,}  "
          f"({(df['sex']==0).sum()/total*100:.1f}%)")
    print(f"    Men   (sex=1): {(df['sex']==1).sum():,}  "
          f"({(df['sex']==1).sum()/total*100:.1f}%)")
    print(f"    Columns:       {df.shape[1]}")

    # [2] Class distribution overall
    print(f"\n[2] CLASS DISTRIBUTION (overall)")
    vc = df["outcome"].value_counts().sort_index()
    for lbl, cnt in vc.items():
        print(f"    outcome={int(lbl)}: {cnt:,}  ({cnt/total*100:.2f}%)")
    prev = vc.get(1,0)/total*100
    ratio = vc.get(0,0)/max(vc.get(1,1),1)
    print(f"    Diabetic prevalence:   {prev:.2f}%")
    print(f"    Class imbalance (0:1): {ratio:.2f}:1")

    # [3] Class distribution by sex
    print(f"\n[3] CLASS DISTRIBUTION BY SEX")
    for sex_val, sex_label in [(0, "Women"), (1, "Men")]:
        grp   = df[df["sex"] == sex_val]
        n     = len(grp)
        n_pos = (grp["outcome"] == 1).sum()
        n_neg = (grp["outcome"] == 0).sum()
        print(f"    {sex_label} (n={n:,}):")
        print(f"      outcome=0: {n_neg:,}  ({n_neg/n*100:.2f}%)")
        print(f"      outcome=1: {n_pos:,}  ({n_pos/n*100:.2f}%)")
        print(f"      Prevalence: {n_pos/n*100:.2f}%")

    # [4] Null counts per column
    print(f"\n[4] NULL COUNTS PER COLUMN")
    null_ct  = df.isnull().sum()
    null_pct = (null_ct / total * 100).round(2)
    null_df  = pd.DataFrame({
        "null_count": null_ct,
        "null_%":     null_pct,
        "non_null":   total - null_ct,
    })
    print(null_df.to_string())

    # [5] Women-only column null audit (should be 100% null for men)
    print(f"\n[5] WOMEN-ONLY COLUMNS — NULL AUDIT")
    print("    (These should show ~12.7% null [=men/total] for cols set NaN for men)")
    men_n = (df["sex"] == 1).sum()
    for col in WOMEN_ONLY_COLS:
        if col not in df.columns:
            continue
        null_total  = df[col].isna().sum()
        null_men    = df.loc[df["sex"]==1, col].isna().sum()
        null_women  = df.loc[df["sex"]==0, col].isna().sum()
        pct_total   = null_total / total * 100
        pct_men_col = null_men / men_n * 100 if men_n > 0 else 0
        print(f"    {col:<10}: total_null={null_total:,} ({pct_total:.1f}%)  "
              f"men_null={null_men:,}/{men_n:,} ({pct_men_col:.1f}%)"
              f"  women_null={null_women:,}")

    # [6] Biomarker summary stats by sex (aggregate only)
    print(f"\n[6] BIOMARKER SUMMARY BY SEX")
    bio_cols = ["shb74", "shb18s", "shb18d", "s305", "s306", "waist_hip_ratio", "bmi"]
    for col in bio_cols:
        if col not in df.columns:
            continue
        print(f"\n  {col}:")
        for sex_val, sex_label in [(0,"Women"), (1,"Men")]:
            s = df.loc[df["sex"]==sex_val, col].dropna()
            if len(s) == 0:
                print(f"    {sex_label}: all NaN")
            else:
                print(f"    {sex_label}: n={len(s):,}  "
                      f"mean={s.mean():.3f}  median={s.median():.3f}  "
                      f"std={s.std():.3f}  min={s.min():.1f}  max={s.max():.1f}")

    # [7] IPW weight distribution
    print(f"\n[7] IPW WEIGHT DISTRIBUTION (combined)")
    wts = df["ipw_weight"]
    q25, q75, q90, q99 = wts.quantile([0.25, 0.75, 0.90, 0.99])
    print(f"    min={wts.min():.4f}  max={wts.max():.4f}  "
          f"mean={wts.mean():.4f}  median={wts.median():.4f}")
    print(f"    p25={q25:.4f}  p75={q75:.4f}  p90={q90:.4f}  p99={q99:.4f}")
    print(f"    Rows at cap (10x): {(wts >= 10.0).sum():,}")

    # [8] Lifestyle variable coverage
    print(f"\n[8] LIFESTYLE VARIABLE COVERAGE (non-null counts by sex)")
    lifestyle = ["s731a","s731b","s731c","s731d","s731e",
                 "s731f","s731g","s731h","s731i",
                 "s708","s711","s720","v463z"]
    print(f"    {'Col':<10} {'Women non-null':>18} {'Men non-null':>15} {'Total non-null':>16}")
    print(f"    {'-'*10} {'-'*18} {'-'*15} {'-'*16}")
    for col in lifestyle:
        if col not in df.columns:
            continue
        w_nn = df.loc[df["sex"]==0, col].notna().sum()
        m_nn = df.loc[df["sex"]==1, col].notna().sum()
        t_nn = df[col].notna().sum()
        print(f"    {col:<10} {w_nn:>18,} {m_nn:>15,} {t_nn:>16,}")

    print(f"\n{sep}")
    print("END OF REPORT — no respondent-level data printed.")
    print(sep)


# ===========================================================================
# Entry point
# ===========================================================================
if __name__ == "__main__":
    print("=" * 72)
    print("NFHS-5 COMBINE DATASETS: WOMEN + MEN")
    print("=" * 72)
    print(f"\n  Input (women): {WOMEN_CSV}")
    print(f"  Input (men):   {MEN_CSV}")
    print(f"  Output:        {OUTPUT_CSV}")

    df_w, df_m        = load_files()
    df_w, df_m        = add_sex_flag(df_w, df_m)
    df_m              = align_men_schema(df_m)
    df_combined       = concatenate(df_w, df_m)
    save_and_report(df_combined)
