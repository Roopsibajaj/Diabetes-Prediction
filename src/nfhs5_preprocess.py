"""
src/nfhs5_preprocess.py
-----------------------
NFHS-5 IAIR7E preprocessing pipeline.

Reads the flat-ASCII IAIR7E.DAT from dataset/IAIR7E.zip, applies data quality
fixes confirmed from verify_load.py, derives computed features and the outcome
label, and writes a privacy-safe processed CSV to dataset/nfhs5_processed.csv.

DATA PRIVACY RULES — NON-NEGOTIABLE:
  - Never print df.head(), individual rows, or any respondent values.
  - All print/log output is aggregate only (counts, means, distributions).
  - Script runs entirely locally — no external API calls, no cloud uploads.
  - Output CSV contains no household identifiers or line numbers.
  - Complies with DHS Program DUA. See DUA_COMPLIANCE.md.

Usage (from project root):
    python3 src/nfhs5_preprocess.py

Output:
    dataset/nfhs5_processed.csv  — final feature set + outcome, no PII columns

Requirements:
    pip install pandas numpy
"""

import zipfile
import re
import sys
import os
import pandas as pd
import numpy as np
# sklearn used ONLY in preprocessing (pandas environment) to fit
# the propensity logistic regression for IPW weight computation.
# Not imported inside Spark — no PySpark/JVM dependency introduced.
try:
    from sklearn.linear_model import LogisticRegression as _SklearnLR
    from sklearn.preprocessing import StandardScaler as _SklearnScaler
    _SKLEARN_AVAILABLE = True
except ImportError:
    _SKLEARN_AVAILABLE = False
    print("[WARN] scikit-learn not found — IPW weights will default to 1.0 for all rows.")

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
ZIP_PATH     = "dataset/IAIR7E.zip"
DAT_NAME     = "IAIR7E.DAT"
DCF_NAME     = "IAIR7E.DCF"
OUTPUT_PATH  = "dataset/nfhs5_processed.csv"

# Record type field: RecordTypeStart=16 (1-indexed) → 15:18 (0-indexed)
RECTYPE_START = 15
RECTYPE_END   = 18

# Columns to load from the flat file
LOAD_COLS = [
    "shb74",   # Glucose level (mg/dL)
    "shb18s",  # First systolic BP reading (mmHg)
    "shb18d",  # First diastolic BP reading (mmHg)
    "ha40",    # Body Mass Index ×100 (raw DHS; /100 → bmi)
    "s305",    # Waist circumference (cm)
    "s306",    # Hip circumference (cm)
    "v012",    # Respondent's current age (years)
    "v025",    # Type of place of residence (1=urban, 2=rural)
    "v190",    # Wealth index combined (1=poorest … 5=richest)
    "shb57",   # Currently taking prescribed medicine to lower blood glucose
    "shb56",   # Told high blood glucose by doctor (2+ occasions)
    # --- Glucose measurement timing context (RT=H04, confirmed in IAIR7E.DCF) ---
    # These describe the CONDITIONS of the glucose reading, not the reading itself.
    # They do NOT appear in the outcome label (outcome uses only shb74/shb56/shb57)
    # and are therefore non-circular model features.
    # Clinically: a reading taken 8+ hours post-meal is closer to fasting glucose
    # (more stringent WHO criterion) than one taken 30 min post-meal.
    "shb53",   # Time since last ate (hours; 0–48; DCF: Start=77, Len=2)
    "shb54",   # Time since last drank something other than water (hours; 0–94)
    "shb73",   # Time of blood glucose reading (hhmm 24-hr clock; 200–2359)
    # --- Lifestyle variables (NFHS-5 Women's Recode, confirmed in IAIR7E.DCF) ---
    # Dietary frequency (s731a–s731i): 0=Never, 1=Daily, 2=Weekly, 3=Occasionally
    # All in RT=W91 (Country specific single variables, RecordLen=563)
    "s731a",   # Frequency takes milk or curd
    "s731b",   # Frequency eats pulses or beans
    "s731c",   # Frequency eats dark green leafy vegetable
    "s731d",   # Frequency eats fruits
    "s731e",   # Frequency eats eggs
    "s731f",   # Frequency eats fish
    "s731g",   # Frequency eats chicken or meat
    "s731h",   # Frequency eats fried food (unhealthy)
    "s731i",   # Frequency takes aerated drinks (unhealthy)
    # Tobacco / smoking (RT=W91)
    "s708",    # Currently smoke bidis (1=Every day, 2=Some days, 3=Not at all)
    "s711",    # Currently smokes or uses tobacco besides cigarettes (0=No, 1=Yes)
    # Alcohol (RT=W91)
    "s720",    # Do you drink alcohol (0=No, 1=Yes)
    # Tobacco composite flag (RT=W42, Health and Breastfeeding, RecordLen=255)
    # v463z: Does not use cigarettes and tobacco (standard DHS flag)
    "v463z",   # Does not use cigarettes and tobacco (0=uses, 1=non-user)
]

# Final output columns written to CSV — no identifiers
OUTPUT_COLS = [
    "shb74", "shb18s", "shb18d", "bmi",
    "s305", "s306", "waist_hip_ratio",
    "v012", "v025", "v190",
    # Glucose measurement timing context (non-circular — do not define the label)
    "shb53",   # Hours since last ate
    "shb54",   # Hours since last drank (other than water)
    "shb73",   # Time of glucose reading (hhmm 24-hr clock)
    # Lifestyle features
    "s731a", "s731b", "s731c", "s731d", "s731e",
    "s731f", "s731g", "s731h", "s731i",
    "s708", "s711", "s720", "v463z",
    # IPW debiasing weight (diagnosis-access propensity correction)
    "ipw_weight",
    "outcome",
]

# ---------------------------------------------------------------------------
# Missing/sentinel value handling
# ---------------------------------------------------------------------------
# Updated based on verify_load.py findings:
#   - 998/997/996 confirmed present as sentinels (shb74 max=998, shb18s max=996)
#   - 9996-9999 cover ha40 and other wide fields
# All are replaced with NaN before any analysis.
# 9696 added for shb73 (blood glucose reading time): DCF codes 9696="Not tested",
# 9999="Missing". 9696 would otherwise survive the 4-digit sentinel mask.
MISSING_SENTINELS = {9, 99, 999, 996, 997, 998, 9696, 9996, 9997, 9998, 9999}

# BP-specific additional sentinel: 0 mmHg is physiologically impossible
# and indicates the measurement was not taken.
BP_ZERO_SENTINEL_COLS = {"shb18s", "shb18d"}

# NOTE on 23,061 null rows in v012/v190 (W01/W11 record mismatch):
# W01 has 747,176 rows, W11 has 724,115 rows. The 23,061 difference are
# women present in the individual questionnaire (W01) with no corresponding
# W11 record — expected non-response. These NaN values are left as-is;
# the Spark Imputer in spark_pipeline.py handles missing feature values
# via median imputation. DO NOT drop these rows at this stage.

# ---------------------------------------------------------------------------
# H04/H05 record types use HHID-only keys (lineno field is blank in the DAT)
# W01/W11/W91 use HHID + line-number keys
# ---------------------------------------------------------------------------
HHID_ONLY_RTS = {"H04", "H05"}

# ---------------------------------------------------------------------------
# Hardcoded fallback: confirmed positions from IAIR7E.DCF (0-indexed start)
# Used when the DCF parser cannot resolve a variable's record type/position.
# ---------------------------------------------------------------------------
FALLBACK_RT = {
    "shb74":  "H04",  "shb18s": "H04",  "shb18d": "H04",
    "s305":   "W91",  "s306":   "W91",  "shb57":  "H04",
    "shb56":  "H04",  "shb73":  "H04",  "shb53":  "H04",
    "shb54":  "H04",
    "ha40":   "H05",
    "v012":   "W01",  "v025":   "W01",  "v190":   "W11",
    # Lifestyle variables confirmed from IAIR7E.DCF
    # Dietary frequency (RT=W91, RecordLen=563)
    "s731a": "W91",  "s731b": "W91",  "s731c": "W91",
    "s731d": "W91",  "s731e": "W91",  "s731f": "W91",
    "s731g": "W91",  "s731h": "W91",  "s731i": "W91",
    # Tobacco / alcohol (RT=W91)
    "s708":  "W91",  "s711":  "W91",  "s720":  "W91",
    # Tobacco composite flag (RT=W42, Health and Breastfeeding, RecordLen=255)
    "v463z": "W42",
}

FALLBACK_POS = {
    # col      (start_0idx, len)   — positions are 0-indexed (DCF Start is 1-indexed)
    "shb74":   (87,   3),
    "shb18s":  (47,   3),
    "shb18d":  (50,   3),
    "ha40":    (75,   4),
    "s305":    (524,  5),
    "s306":    (529,  5),
    "v012":    (75,   2),
    "v025":    (110,  1),
    "v190":    (120,  1),
    "shb57":   (82,   1),
    "shb56":   (81,   1),
    # Glucose measurement timing context (DCF-confirmed, RT=H04)
    # shb53: DCF Start=77, Len=2 → 0-indexed: (76, 2); valid 0–48 h; sentinel=99
    # shb54: DCF Start=79, Len=2 → 0-indexed: (78, 2); valid 0–94 h; sentinels=95,99
    # shb73: DCF Start=84, Len=4 → 0-indexed: (83, 4); valid 200–2359 hhmm;
    #        sentinels: 9696=Not tested, 9999=Missing (both in MISSING_SENTINELS)
    "shb53":   (76,   2),
    "shb54":   (78,   2),
    "shb73":   (83,   4),
    # Dietary frequency (DCF Start values: 323–331 → 0-indexed: 322–330)
    "s731a":   (322,  1),
    "s731b":   (323,  1),
    "s731c":   (324,  1),
    "s731d":   (325,  1),
    "s731e":   (326,  1),
    "s731f":   (327,  1),
    "s731g":   (328,  1),
    "s731h":   (329,  1),
    "s731i":   (330,  1),
    # Tobacco / alcohol (DCF Start: 281, 287, 298 → 0-indexed: 280, 286, 297)
    "s708":    (280,  1),
    "s711":    (286,  1),
    "s720":    (297,  1),
    # Tobacco composite (DCF Start: 166 → 0-indexed: 165, RT=W42)
    "v463z":   (165,  1),
}


# ===========================================================================
# SECTION 1: DCF parser (line-by-line state machine — fixed from verify v2)
# ===========================================================================
def parse_dcf(dcf_text: str) -> dict:
    """
    Robust line-by-line DCF parser.
    Returns dict: varname (lower) → {label, start (0-indexed), len,
                                     dtype, record, record_type}
    """
    # Pass 1: record name → RecordTypeValue
    record_type_map = {}
    for m in re.finditer(
        r"\[Record\].*?Name=(\S+).*?RecordTypeValue='([^']+)'",
        dcf_text, re.DOTALL
    ):
        record_type_map[m.group(1).strip()] = m.group(2).strip()

    # Pass 2: line-by-line state machine
    items = {}
    current_record   = None
    current_record_t = "???"
    in_item          = False
    item_buf         = []

    def flush_item(buf, record, rec_type):
        block = "\n".join(buf)
        nm = re.search(r"Name=(\S+)",       block)
        st = re.search(r"Start=(\d+)",      block)
        ln = re.search(r"Len=(\d+)",        block)
        lb = re.search(r"Label=([^\r\n]+)", block)
        dt = re.search(r"DataType=(\S+)",   block)
        if nm and st and ln:
            vname = nm.group(1).strip().lower()
            items[vname] = {
                "label":       lb.group(1).strip() if lb else "",
                "start":       int(st.group(1)) - 1,   # 1-indexed → 0-indexed
                "len":         int(ln.group(1)),
                "dtype":       dt.group(1).strip() if dt else "Numeric",
                "record":      record,
                "record_type": rec_type,
            }

    section_header = re.compile(r"^\[(\w+)\]\s*$")

    for raw_line in dcf_text.splitlines():
        line = raw_line.strip()
        m = section_header.match(line)
        if m:
            section = m.group(1)
            if in_item:
                flush_item(item_buf, current_record, current_record_t)
                item_buf = []
                in_item  = False
            if section == "Item":
                in_item  = True
                item_buf = []
        elif line.startswith("Name=") and not in_item:
            nm = re.match(r"Name=(\S+)", line)
            if nm:
                rec_name = nm.group(1).strip()
                if rec_name in record_type_map:
                    current_record   = rec_name
                    current_record_t = record_type_map[rec_name]
        elif in_item:
            item_buf.append(line)

    if in_item and item_buf:
        flush_item(item_buf, current_record, current_record_t)

    return items


# ===========================================================================
# SECTION 2: Column resolution (DCF result + hardcoded fallback)
# ===========================================================================
def resolve_targets(dcf_items: dict, target_cols: list) -> dict:
    """
    Returns: col_lower → {record_type, start, len, label}
    Falls back to FALLBACK_POS / FALLBACK_RT for any column not resolved by DCF.
    """
    resolved = {}
    for col in target_cols:
        col_l  = col.lower()
        info   = dcf_items.get(col_l)
        rt     = info["record_type"] if info else None
        start  = info["start"]       if info else None
        length = info["len"]         if info else None
        label  = info["label"]       if info else "—"

        if not rt or rt == "???":
            rt = FALLBACK_RT.get(col_l, "???")
        if start is None or length is None:
            if col_l in FALLBACK_POS:
                start, length = FALLBACK_POS[col_l]

        if rt == "???" or start is None:
            print(f"  [WARN] Cannot resolve position for '{col}' — will be absent.")
            continue

        resolved[col_l] = {
            "record_type": rt,
            "start":       start,
            "len":         length,
            "label":       label,
        }
    return resolved


# ===========================================================================
# SECTION 3: Multi-record fixed-width DAT reader
# ===========================================================================
def read_flat_dat(zip_path: str, resolved: dict) -> pd.DataFrame:
    """
    Single-pass scan of the flat DAT file inside the zip.
    Joins H04/H05 (household-level, HHID-only key) and W11/W91
    (person-level, HHID+lineno key) left onto W01 spine.

    PRIVACY: no individual cell values are printed at any point.
    """
    needed = {}
    for col_l, info in resolved.items():
        rt = info["record_type"]
        needed.setdefault(rt, []).append((col_l, info["start"], info["len"]))

    print("  Record types needed:")
    for rt, cols in sorted(needed.items()):
        print(f"    RT '{rt}': {[c[0] for c in cols]}")

    HHID_S, HHID_E = 0,  12
    LINE_S, LINE_E = 12, 15

    buffers    = {rt: [] for rt in needed}
    row_counts = {}

    with zipfile.ZipFile(zip_path) as z:
        with z.open(DAT_NAME) as f:
            for raw in f:
                try:
                    line = raw.decode("latin-1")
                except Exception:
                    continue
                if len(line) < RECTYPE_END:
                    continue

                rt = line[RECTYPE_START:RECTYPE_END].rstrip()
                row_counts[rt] = row_counts.get(rt, 0) + 1

                if rt not in needed:
                    continue

                hhid   = line[HHID_S:HHID_E].strip()
                lineno = line[LINE_S:LINE_E].strip()
                key    = hhid if rt in HHID_ONLY_RTS else hhid + "|" + lineno

                row = {"__key__": key}
                for (vname, start, length) in needed[rt]:
                    raw_val = line[start: start + length].strip()
                    if raw_val in ("", "."):
                        row[vname] = np.nan
                    else:
                        try:
                            row[vname] = int(raw_val)
                        except ValueError:
                            row[vname] = raw_val
                buffers[rt].append(row)

    print("  Record type row counts (all types in file):")
    for rt in sorted(row_counts):
        print(f"    '{rt}': {row_counts[rt]:,}")

    # Build per-RT DataFrames
    rt_dfs = {}
    for rt, rows in buffers.items():
        if rows:
            rt_dfs[rt] = pd.DataFrame(rows)
            print(f"  RT='{rt}': {rt_dfs[rt].shape[0]:,} rows loaded")

    if "W01" not in rt_dfs:
        print("[ERROR] W01 spine not found in buffers.")
        sys.exit(1)

    df = rt_dfs["W01"].copy()
    df["__hhid__"] = df["__key__"].str.split("|").str[0]
    print(f"  Spine (W01): {df.shape[0]:,} rows")

    for rt, rdf in rt_dfs.items():
        if rt == "W01":
            continue
        merge_cols = [c for c in rdf.columns if c != "__key__"]
        before = df.shape[0]

        if rt in HHID_ONLY_RTS:
            rdf_dedup = rdf.drop_duplicates(subset="__key__", keep="first")
            rdf_dedup = rdf_dedup.rename(columns={"__key__": "__hhid__"})
            df = df.merge(
                rdf_dedup[["__hhid__"] + merge_cols],
                on="__hhid__", how="left",
                suffixes=("", f"_{rt}")
            )
            print(f"  Left-join RT='{rt}' (HHID-only, "
                  f"dedup {rdf.shape[0]:,}→{rdf_dedup.shape[0]:,}): "
                  f"{df.shape[0]:,} rows "
                  f"{'✅ OK' if df.shape[0] == before else '⚠ ROW COUNT CHANGED'}")
        else:
            df = df.merge(
                rdf[["__key__"] + merge_cols],
                on="__key__", how="left",
                suffixes=("", f"_{rt}")
            )
            print(f"  Left-join RT='{rt}': {df.shape[0]:,} rows "
                  f"{'✅ OK' if df.shape[0] == before else '⚠ ROW COUNT CHANGED'}")

    # Drop all key columns — no identifiers in output
    df.drop(columns=["__key__", "__hhid__"], inplace=True, errors="ignore")
    return df


# ===========================================================================
# SECTION 4: Data quality fixes (confirmed from verify_load.py output)
# ===========================================================================
def apply_quality_fixes(df: pd.DataFrame, load_cols: list) -> pd.DataFrame:
    """
    Applies all four confirmed data quality fixes:
      a) Replace MISSING_SENTINELS with NaN across numeric columns
         (includes 996/997/998 added based on shb18s max=996, shb74 max=998)
      b) Replace BP of 0 with NaN (physiologically impossible = not measured)
      c) Cast s305/s306 to numeric (came in as object dtype)
      d) v012/v190 NaN rows from W01/W11 mismatch: left as-is for imputer
    """
    print("\n[FIX a] Applying sentinel → NaN masking…")
    for col in load_cols:
        col_l = col.lower()
        if col_l not in df.columns:
            continue
        # Cast to numeric first (handles s305/s306 object issue)
        df[col_l] = pd.to_numeric(df[col_l], errors="coerce")

        if not pd.api.types.is_numeric_dtype(df[col_l]):
            continue

        # Determine which sentinels are plausible for this field's scale
        col_max = df[col_l].max(skipna=True)
        if pd.isna(col_max):
            continue
        n_digits = len(str(int(col_max)))
        sentinels = [v for v in MISSING_SENTINELS if len(str(v)) <= n_digits]
        before_null = df[col_l].isna().sum()
        df[col_l]  = df[col_l].replace(sentinels, np.nan)
        after_null  = df[col_l].isna().sum()
        masked = after_null - before_null
        if masked > 0:
            print(f"    {col_l:12s}: masked {masked:,} sentinel values → NaN")

    print("\n[FIX b] Replacing BP=0 sentinel with NaN…")
    for col in BP_ZERO_SENTINEL_COLS:
        if col in df.columns:
            before = df[col].isna().sum()
            df[col] = df[col].where(df[col] != 0, np.nan)
            masked = df[col].isna().sum() - before
            print(f"    {col:12s}: masked {masked:,} zero-BP values → NaN")

    print("\n[FIX c] Casting s305/s306 to numeric…")
    for col in ["s305", "s306"]:
        if col in df.columns:
            before_dtype = df[col].dtype
            df[col] = pd.to_numeric(df[col], errors="coerce")
            print(f"    {col}: {before_dtype} \u2192 {df[col].dtype}  "
                  f"({df[col].isna().sum():,} NaN after cast)")

    # Fix d is handled by comment above — W01/W11 NaN rows left intact

    print("\n[FIX e] Capping shb74 at 600 mg/dL (physiological plausibility)…")
    # 995 mg/dL survived the sentinel masking (998/997/996 were masked, but
    # values like 990/991/995 remain). 600 mg/dL is a safe upper bound:
    # severe but survivable hyperglycaemia. Values above this are artifacts.
    if "shb74" in df.columns:
        above_cap = (df["shb74"] > 600).sum()
        df["shb74"] = df["shb74"].where(df["shb74"] <= 600, np.nan)
        print(f"    shb74: capped {above_cap:,} values > 600 mg/dL \u2192 NaN")
        print(f"    shb74 new max: {df['shb74'].max(skipna=True):.1f} mg/dL")

    print("\n[FIX f] Capping waist_hip_ratio at 3.0 (physiological plausibility)…")
    print("\n[FIX f] waist_hip_ratio cap at 3.0 — applied AFTER derive_features…")
    print("    (Cap applied in derive_features() post-computation)")

    print("\n[FIX g] Glucose timing variable plausibility caps…")
    # shb73: hhmm 24-hr clock — valid range 200 (= 02:00) to 2359 (= 23:59).
    # Values below 200 are implausible clock readings; values above 2359 are
    # impossible. 9696 ("Not tested") and 9999 ("Missing") already caught by
    # MISSING_SENTINELS, but sub-200 values (e.g. 100 = 01:00 AM) may survive.
    if "shb73" in df.columns:
        before = df["shb73"].isna().sum()
        df["shb73"] = df["shb73"].where(
            df["shb73"].isna() | ((df["shb73"] >= 200) & (df["shb73"] <= 2359)),
            np.nan
        )
        masked = df["shb73"].isna().sum() - before
        print(f"    shb73: capped {masked:,} out-of-range hhmm values → NaN  "
              f"(valid 200–2359; new max={df['shb73'].max(skipna=True):.0f})")

    # shb54: "time since last drank non-water" — valid 0–94 hours.
    # DCF sentinel 95 = "95+ hours ago" (not covered by the generic 99 sentinel).
    if "shb54" in df.columns:
        before = df["shb54"].isna().sum()
        df["shb54"] = df["shb54"].replace(95, np.nan)
        masked = df["shb54"].isna().sum() - before
        print(f"    shb54: masked {masked:,} sentinel-95 (95+ hours) values → NaN")

    return df


# ===========================================================================
# SECTION 5: Derived features
# ===========================================================================
def derive_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Derives bmi and waist_hip_ratio, then applies physiological plausibility
    caps (Fix e for shb74, Fix f for waist_hip_ratio) on the derived columns.
    Both derived columns are NaN where source column(s) are NaN — the Spark
    Imputer handles missing values via median imputation.
    """
    print("\n[DERIVE] Computing bmi = ha40 / 100…")
    df["bmi"] = df["ha40"] / 100.0
    valid_bmi = df["bmi"].notna().sum()
    print(f"    bmi: {valid_bmi:,} non-null values  "
          f"(mean={df['bmi'].mean():.2f}, median={df['bmi'].median():.2f})")

    print("[DERIVE] Computing waist_hip_ratio = s305 / s306…")
    # Guard against division by zero (s306 == 0 is implausible — treat as NaN)
    s306_safe = df["s306"].where(df["s306"] > 0, np.nan)
    df["waist_hip_ratio"] = df["s305"] / s306_safe
    valid_whr = df["waist_hip_ratio"].notna().sum()
    print(f"    waist_hip_ratio: {valid_whr:,} non-null values  "
          f"(mean={df['waist_hip_ratio'].mean():.4f}, "
          f"median={df['waist_hip_ratio'].median():.4f})")

    # Fix f applied here (post-derivation): cap WHR at physiologically
    # plausible maximum of 3.0. waist_hip_ratio max was 33.32 in raw data —
    # physically impossible; caused by data-entry errors or unmasked sentinels
    # that survived the s305/s306 numeric cast in apply_quality_fixes().
    above_cap = (df["waist_hip_ratio"] > 3.0).sum(skipna=True)
    df["waist_hip_ratio"] = df["waist_hip_ratio"].where(
        df["waist_hip_ratio"] <= 3.0, np.nan
    )
    print(f"    [FIX f] WHR cap: {above_cap:,} values > 3.0 → NaN  "
          f"(new max={df['waist_hip_ratio'].max(skipna=True):.4f})")

    return df


# ===========================================================================
# SECTION 6: Outcome label derivation
# ===========================================================================
def derive_outcome(df: pd.DataFrame) -> pd.DataFrame:
    """
    Composite outcome definition (chosen based on verify_load.py distribution
    showing shb74 median=118 → consistent with random glucose, not fasting):

        outcome = 1  if  shb74 >= 140  OR  shb57 == 1  OR  shb56 == 1
        outcome = 0  if  none of the above conditions are met
        outcome = NaN  if  ALL THREE signals are null (no information)

    Rows with outcome=NaN are EXCLUDED from training (not imputed —
    imputing a label would introduce circular bias).

    Reference: DATA_MIGRATION.md — Outcome Label Derivation section.
    """
    print("\n[OUTCOME] Deriving outcome label…")
    print("  Rule: outcome=1 if (shb74 ≥ 140) OR (shb57=1) OR (shb56=1)")
    print("        outcome=NaN if all three signals are null")

    # Condition flags (NaN inputs yield False in pandas comparisons — correct)
    glucose_positive  = df["shb74"] >= 140
    medicated         = df["shb57"] == 1
    diagnosed         = df["shb56"] == 1

    any_positive  = glucose_positive | medicated | diagnosed

    # Identify rows where we have literally no outcome information
    all_null = df["shb74"].isna() & df["shb57"].isna() & df["shb56"].isna()

    df["outcome"] = np.where(all_null, np.nan, any_positive.astype(float))

    total       = len(df)
    null_outcm  = df["outcome"].isna().sum()
    valid_rows  = total - null_outcm
    positive    = (df["outcome"] == 1).sum()
    negative    = (df["outcome"] == 0).sum()
    prevalence  = positive / valid_rows * 100 if valid_rows > 0 else 0.0

    print(f"\n  Total rows:           {total:,}")
    print(f"  Null outcome (excl):  {null_outcm:,}  "
          f"({null_outcm / total * 100:.1f}% — all three signals missing)")
    print(f"  Rows with outcome:    {valid_rows:,}")
    print(f"  outcome = 0 (negative): {negative:,}  "
          f"({negative / valid_rows * 100:.1f}%)")
    print(f"  outcome = 1 (positive): {positive:,}  "
          f"({positive / valid_rows * 100:.1f}%)")
    print(f"  Diabetic prevalence:    {prevalence:.2f}%")

    # Breakdown of which signals drove the positive cases
    print("\n  Signal breakdown (among outcome=1 rows):")
    pos_mask = df["outcome"] == 1
    driven_glucose  = (glucose_positive & pos_mask).sum()
    driven_meds     = (medicated        & pos_mask).sum()
    driven_diag     = (diagnosed        & pos_mask).sum()
    print(f"    shb74 ≥ 140 only:      {(glucose_positive & ~medicated & ~diagnosed & pos_mask).sum():,}")
    print(f"    shb57=1 only (meds):   {(~glucose_positive & medicated & ~diagnosed & pos_mask).sum():,}")
    print(f"    shb56=1 only (diag):   {(~glucose_positive & ~medicated & diagnosed & pos_mask).sum():,}")
    print(f"    Multiple signals:      "
          f"{positive - (glucose_positive & ~medicated & ~diagnosed & pos_mask).sum() - (~glucose_positive & medicated & ~diagnosed & pos_mask).sum() - (~glucose_positive & ~medicated & diagnosed & pos_mask).sum():,}")

    return df


# ===========================================================================
# SECTION 6.5: Diagnosis-access IPW weight computation
# ===========================================================================
def compute_ipw_weights(df: pd.DataFrame) -> pd.DataFrame:
    """
    Computes Inverse Probability Weights (IPW) to correct for the
    diagnosis-access confound in the shb56=1 (doctor-diagnosed) signal.

    Problem:
      Wealthier / urban respondents are more likely to have visited a doctor
      and received a formal diabetes diagnosis (shb56=1), creating a spurious
      correlation: wealth → doctor access → diagnosis → outcome=1.  This
      inflates the Wealth Index feature importance for the wrong reason.

    Propensity model:
      Logistic regression: P(shb56=1 | v190, v025)
      Fit only on rows where shb56 is not null.
      Features: [v190 (wealth quintile), v025 (urban=1/rural=2)]

    Re-weighting scope (narrowest correct set):
      - diagnosis-only positives: outcome=1 driven *solely* by shb56=1
        (glucose below threshold AND no medication signal)
      - IPW for diag-only cases = 1 / P(shb56=1 | covariates)   [down-weights
        those whose diagnosis was highly predicted by wealth/residence]
      - IPW for all other rows  = 1 / (1 - P)                   [balances
        representation of the unexposed]
      - Rows with missing v190 or v025 get ipw_weight = 1.0 (no correction).
      - All weights clipped to [1.0, IPW_CAP] to prevent extreme leverage.

    PRIVACY: No individual propensity scores or row-level values are printed.
    Only aggregate weight distribution statistics are logged.
    """
    IPW_CAP = 10.0   # hard cap on maximum weight

    print("\n[IPW] Computing diagnosis-access propensity weights…")

    # Default: no correction
    df["ipw_weight"] = 1.0

    if not _SKLEARN_AVAILABLE:
        print("  [SKIP] scikit-learn unavailable — ipw_weight set to 1.0 for all rows.")
        return df

    # --- Fit propensity model: P(shb56=1 | v190, v025) ---
    fit_mask = df["shb56"].notna() & df["v190"].notna() & df["v025"].notna()
    n_fit    = fit_mask.sum()
    print(f"  Propensity model fit on {n_fit:,} rows with non-null shb56/v190/v025.")

    if n_fit < 100:
        print("  [SKIP] Insufficient rows to fit propensity model.")
        return df

    X_fit = df.loc[fit_mask, ["v190", "v025"]].values.astype(float)
    y_fit = (df.loc[fit_mask, "shb56"] == 1).astype(int).values
    n_pos = y_fit.sum()
    n_neg = len(y_fit) - n_pos
    print(f"  Propensity target: shb56=1 count={n_pos:,}  shb56≠1 count={n_neg:,}")

    # Z-score scale features (important for LR convergence)
    scaler  = _SklearnScaler()
    X_fit_s = scaler.fit_transform(X_fit)

    lr_prop = _SklearnLR(
        max_iter=500,
        class_weight="balanced",
        solver="lbfgs",
        random_state=42,
    )
    lr_prop.fit(X_fit_s, y_fit)

    # Coefficients (aggregate metadata only — no respondent values)
    coef_v190, coef_v025 = lr_prop.coef_[0]
    intercept             = lr_prop.intercept_[0]
    print(f"  Propensity LR coefficients — intercept={intercept:.4f}, "
          f"v190={coef_v190:.4f}, v025={coef_v025:.4f}")
    print(f"  (Positive v190 coef ⇒ higher wealth → higher P(diagnosed))")

    # --- Score all rows with non-null covariates ---
    score_mask = df["v190"].notna() & df["v025"].notna()
    n_score    = score_mask.sum()
    print(f"  Scoring propensity for {n_score:,} rows with non-null v190+v025.")

    X_all = df.loc[score_mask, ["v190", "v025"]].values.astype(float)
    X_all_s = scaler.transform(X_all)
    p_diag  = lr_prop.predict_proba(X_all_s)[:, 1]   # P(shb56=1)

    # Clip probabilities away from 0/1 to ensure IPW is finite
    p_diag = np.clip(p_diag, 0.01, 0.99)

    # --- Identify diagnosis-only positive rows ---
    # These are outcome=1 cases driven *only* by shb56=1:
    #   shb74 below 140 (or null), shb57 not = 1, shb56 = 1
    glucose_elevated = df["shb74"] >= 140    # False where shb74 is NaN (correct)
    medicated        = df["shb57"] == 1      # False where shb57 is NaN (correct)
    diagnosed_only   = (
        (df["shb56"] == 1)
        & ~glucose_elevated
        & ~medicated
    )
    # Only re-weight rows where covariates are present
    diag_only_score  = diagnosed_only & score_mask
    other_score      = ~diagnosed_only & score_mask

    n_diag_only = diag_only_score.sum()
    n_other     = other_score.sum()
    print(f"  Diagnosis-only positive rows (to re-weight): {n_diag_only:,}")
    print(f"  All other scored rows:                       {n_other:,}")

    # Build index arrays for scored rows
    scored_idx          = df.index[score_mask]
    diag_only_local     = diagnosed_only[score_mask].values

    ipw_vals                            = np.ones(n_score)
    ipw_vals[ diag_only_local] = 1.0 / p_diag[ diag_only_local]
    ipw_vals[~diag_only_local] = 1.0 / (1.0 - p_diag[~diag_only_local])

    # Cap at IPW_CAP; floor at 1.0 (no under-weighting relative to baseline)
    ipw_vals = np.clip(ipw_vals, 1.0, IPW_CAP)

    df.loc[scored_idx, "ipw_weight"] = ipw_vals

    # --- Aggregate weight distribution (no individual values printed) ---
    wts = df["ipw_weight"]
    print(f"\n  IPW weight distribution (aggregate, privacy-safe):")
    print(f"    Rows with ipw_weight > 1.0 (re-weighted): "
          f"{(wts > 1.0).sum():,} "
          f"({(wts > 1.0).sum() / len(df) * 100:.1f}% of all rows)")
    print(f"    min={wts.min():.4f}  max={wts.max():.4f}  "
          f"mean={wts.mean():.4f}  median={wts.median():.4f}")
    q75, q90, q99 = wts.quantile([0.75, 0.90, 0.99])
    print(f"    p75={q75:.4f}  p90={q90:.4f}  p99={q99:.4f}")
    print(f"    Rows at cap ({IPW_CAP:.0f}x): {(wts >= IPW_CAP).sum():,}")

    return df



# ===========================================================================
# SECTION 7: Save and final aggregate report
# ===========================================================================
def save_and_report(df: pd.DataFrame):
    """
    Drops null-outcome rows, selects output columns, saves CSV,
    and prints aggregate statistics only.
    """
    # Drop rows where outcome could not be determined
    df_valid = df.dropna(subset=["outcome"]).copy()
    df_valid["outcome"] = df_valid["outcome"].astype(int)

    # Select only the final output columns (no identifiers)
    missing_cols = [c for c in OUTPUT_COLS if c not in df_valid.columns]
    if missing_cols:
        print(f"[WARN] These output columns are missing: {missing_cols}")

    available_out = [c for c in OUTPUT_COLS if c in df_valid.columns]
    df_out = df_valid[available_out]

    print(f"\n[SAVE] Writing {df_out.shape[0]:,} rows × "
          f"{df_out.shape[1]} cols → {OUTPUT_PATH}")
    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    df_out.to_csv(OUTPUT_PATH, index=False)
    print(f"       Saved successfully.")

    # Aggregate report — no individual values
    sep = "=" * 72
    print(f"\n{sep}")
    print("NFHS-5 PREPROCESSING — FINAL AGGREGATE REPORT")
    print("No individual respondent data printed below.")
    print(sep)

    print(f"\n[1] FINAL DATASET SHAPE")
    print(f"    Rows (training-eligible): {df_out.shape[0]:,}")
    print(f"    Columns:                  {df_out.shape[1]}")

    print(f"\n[2] CLASS DISTRIBUTION")
    vc = df_out["outcome"].value_counts().sort_index()
    total_valid = len(df_out)
    for label, count in vc.items():
        print(f"    outcome={int(label)}: {count:,}  ({count/total_valid*100:.2f}%)")
    print(f"    Diabetic prevalence: {vc.get(1, 0) / total_valid * 100:.2f}%")
    print(f"    Class imbalance ratio (0:1): "
          f"{vc.get(0,0) / max(vc.get(1,1),1):.2f}:1")

    print(f"\n[3] NULL COUNTS PER FEATURE COLUMN")
    feature_cols = [c for c in available_out if c != "outcome"]
    null_ct  = df_out[feature_cols].isnull().sum()
    null_pct = (null_ct / total_valid * 100).round(2)
    null_df  = pd.DataFrame({
        "null_count": null_ct,
        "null_%":     null_pct,
        "non_null":   total_valid - null_ct,
    })
    print(null_df.to_string())

    print(f"\n[4] shb74 (Glucose mg/dL) SUMMARY STATISTICS")
    print(df_out[["shb74"]].describe().round(3).to_string())

    print(f"\n[5] bmi SUMMARY STATISTICS")
    print(df_out[["bmi"]].describe().round(3).to_string())

    print(f"\n[6] waist_hip_ratio SUMMARY STATISTICS")
    print(df_out[["waist_hip_ratio"]].describe().round(4).to_string())

    print(f"\n[7] GLUCOSE RANGE DISTRIBUTION (shb74, mg/dL)")
    bins   = [0, 70, 100, 126, 140, 200, 500, 999]
    labels = [
        "<70 (hypoglycaemic)",
        "70–99 (normal)",
        "100–125 (pre-diabetic / IFG)",
        "126–139 (WHO fasting DM threshold)",
        "140–199 (outcome positive zone)",
        "200–499 (high random glucose)",
        "≥500 (check for remaining sentinels)",
    ]
    try:
        cuts = pd.cut(df_out["shb74"], bins=bins, labels=labels, right=False)
        print(cuts.value_counts().sort_index().to_string())
    except Exception as e:
        print(f"    (Could not bin shb74: {e})")

    print(f"\n[8] BMI RANGE DISTRIBUTION")
    bins_bmi   = [0, 15, 18.5, 25, 30, 40, 100]
    labels_bmi = [
        "<15 (implausible)",
        "15–18.5 (underweight)",
        "18.5–25 (normal)",
        "25–30 (overweight)",
        "30–40 (obese)",
        "≥40 (morbid obesity)",
    ]
    try:
        cuts_bmi = pd.cut(df_out["bmi"], bins=bins_bmi,
                          labels=labels_bmi, right=False)
        print(cuts_bmi.value_counts().sort_index().to_string())
    except Exception as e:
        print(f"    (Could not bin bmi: {e})")

    # -----------------------------------------------------------------------
    # Lifestyle variables — aggregate null/non-null report (NEW)
    # -----------------------------------------------------------------------
    LIFESTYLE_COLS = {
        "s731a": "Milk/curd frequency",
        "s731b": "Pulses/beans frequency",
        "s731c": "Dark green veg frequency",
        "s731d": "Fruits frequency",
        "s731e": "Eggs frequency",
        "s731f": "Fish frequency",
        "s731g": "Chicken/meat frequency",
        "s731h": "Fried food frequency (unhealthy)",
        "s731i": "Aerated drinks frequency (unhealthy)",
        "s708":  "Currently smoke bidis",
        "s711":  "Uses tobacco (besides cigarettes)",
        "s720":  "Drinks alcohol",
        "v463z": "Does not use cigarettes/tobacco (composite)",
    }
    FREQ_LABELS = {0: "Never", 1: "Daily", 2: "Weekly", 3: "Occasionally"}

    print(f"\n[9] LIFESTYLE VARIABLE AGGREGATE REPORT")
    print("    (aggregate counts only — no individual respondent data)")
    print(f"    Total rows in output: {total_valid:,}")
    print()
    for col, desc in LIFESTYLE_COLS.items():
        if col not in df_out.columns:
            print(f"    {col:<8}: NOT IN OUTPUT (column missing)")
            continue
        non_null = df_out[col].notna().sum()
        null_n   = df_out[col].isna().sum()
        null_pct = null_n / total_valid * 100
        print(f"    {col:<8}: non-null={non_null:,}  null={null_n:,}  "
              f"null_rate={null_pct:.1f}%  | {desc}")
        # Value distribution (aggregate only)
        vc = df_out[col].value_counts(dropna=True).sort_index()
        for val, cnt in vc.items():
            lbl = FREQ_LABELS.get(int(val), str(int(val))) if pd.notna(val) else "NaN"
            pct = cnt / non_null * 100 if non_null > 0 else 0
            print(f"               {int(val)}={lbl:<14} {cnt:>8,}  ({pct:.1f}% of non-null)")

    # -----------------------------------------------------------------------
    # IPW weight aggregate report
    # -----------------------------------------------------------------------
    print(f"\n[10] IPW WEIGHT DISTRIBUTION (diagnosis-access bias correction)")
    if "ipw_weight" in df_out.columns:
        wts = df_out["ipw_weight"]
        reweighted = (wts > 1.0).sum()
        print(f"    Rows re-weighted (ipw_weight > 1.0): {reweighted:,} "
              f"({reweighted / total_valid * 100:.1f}% of dataset)")
        print(f"    min={wts.min():.4f}  max={wts.max():.4f}  "
              f"mean={wts.mean():.4f}  median={wts.median():.4f}")
        q75, q90, q99 = wts.quantile([0.75, 0.90, 0.99])
        print(f"    p75={q75:.4f}  p90={q90:.4f}  p99={q99:.4f}")
        print(f"    Rows at cap (10x): {(wts >= 10.0).sum():,}")
    else:
        print("    ipw_weight column absent (sklearn unavailable during preprocessing).")

    print(f"\n{sep}")
    print("END OF REPORT — no respondent-level data printed.")
    print(sep)


# ===========================================================================
# Entry point
# ===========================================================================
if __name__ == "__main__":
    print("=" * 72)
    print("NFHS-5 PREPROCESSING PIPELINE")
    print("=" * 72)

    print("\n[1/6] Parsing DCF dictionary…")
    with zipfile.ZipFile(ZIP_PATH) as z:
        dcf_text = z.read(DCF_NAME).decode("latin-1")
    dcf_items = parse_dcf(dcf_text)
    print(f"  DCF parsed: {len(dcf_items)} variables found.")
    if len(dcf_items) < 2000:
        print("  [WARN] Low variable count — fallback positions will be used.")

    print("\n[2/6] Resolving target column positions…")
    resolved = resolve_targets(dcf_items, LOAD_COLS)
    print(f"  Resolved {len(resolved)}/{len(LOAD_COLS)} columns.")

    print("\n[3/6] Loading data from flat DAT file (~3 GB, 5–15 min)…")
    df = read_flat_dat(ZIP_PATH, resolved)
    print(f"  Loaded: {df.shape[0]:,} rows × {df.shape[1]} cols")

    print("\n[4/6] Applying data quality fixes…")
    df = apply_quality_fixes(df, LOAD_COLS)

    print("\n[5/6] Deriving computed features…")
    df = derive_features(df)

    print("\n[6/7] Deriving outcome label…")
    df = derive_outcome(df)

    print("\n[7/7] Computing IPW weights and saving…")
    df = compute_ipw_weights(df)
    save_and_report(df)
