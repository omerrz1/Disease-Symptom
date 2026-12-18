"""
=====================================================================
 Data Preparation
 Dataset: dhivyeshrk/Disease-Symptom-Extensive-Clean (Hugging Face)
=====================================================================

WHERE THIS FITS IN THE PROJECT
------------------------------
Every stage is its own script. Each one reads the previous stage's
output from disk and writes its own output to disk:

    data/raw/  ->  [eda.py]        -> reports/eda_summary.md   (understand)
    data/raw/  ->  [data_prep.py]  -> data/processed/ + artifacts/   (THIS FILE)
                   [train.py]      -> models/          (later)
                   [evaluate.py]   -> reports/         (later)
                   [serve.py]      -> an API           (later)

Because the stages are separate:
  - every model we train later uses the SAME cleaned data and the SAME split,
    so model comparisons are fair
  - we can re-run one stage without re-running everything
  - the test set is created once here and stays untouched until final evaluation

WHAT THIS SCRIPT DOES
---------------------
    1. Load the raw data + record where it came from (lineage)
    2. Validate the raw data (stop early if something is badly wrong)
    3. Clean column names
    4. Merge duplicated columns
    5. Drop symptom columns that are always 0
    6. Drop rows with no symptoms
    7. Drop exact duplicate rows
    8. Drop diseases with too few examples
    9. Split into train / validation / test
   10. Check the splits
   11. Save data, artifacts and a report

WHAT THIS SCRIPT DOES *NOT* DO (on purpose)
-------------------------------------------
Anything the model LEARNS from the data (scaling, balancing classes,
choosing features by how well they predict the disease, encoding labels as
numbers) belongs in the TRAINING pipeline. It must be fitted on the training
set only, and it is saved together with the model so the exact same steps
run at prediction time.
Data prep only does fixed cleaning rules that do not peek at the test set.

HOW TO RUN
----------
    python src/data_prep.py
"""

# ---------------------------------------------------------------------
# 0. IMPORTS & SETTINGS
# ---------------------------------------------------------------------
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

# --- Where things live -------------------------------------------------
PROJECT_DIR = Path(__file__).parent.parent          # src/data_prep.py -> project root
RAW_FILE = PROJECT_DIR / "data" / "raw" / "Final_Augmented_dataset_Diseases_and_Symptoms.csv"
PROCESSED_DIR = PROJECT_DIR / "data" / "processed"  # cleaned train/val/test files
ARTIFACTS_DIR = PROJECT_DIR / "artifacts"           # files the model will need later
REPORT_DIR = PROJECT_DIR / "reports"
for folder in (PROCESSED_DIR, ARTIFACTS_DIR, REPORT_DIR):
    folder.mkdir(parents=True, exist_ok=True)

# --- Settings (CONFIG) ---------------------------------------------------
# Every decision lives here, in one place, so it is easy to see, change and
# record. In bigger projects this block becomes a YAML config file.
TARGET = "diseases"
MIN_ROWS_PER_DISEASE = 30   # from the EDA: keeps 98.7% of rows, drops tiny classes
TEST_SIZE = 0.15            # 15% locked away for the final evaluation
VAL_SIZE = 0.15             # 15% for comparing and tuning models
RANDOM_SEED = 42            # same split every time the script runs

# We log the size of the data after every step (the "data funnel"), so
# anyone can see exactly where rows and columns were lost.
funnel = []


# ---------------------------------------------------------------------
# Small helper functions
# ---------------------------------------------------------------------
def section(title):
    """Print a big header so the console output is easy to follow."""
    print("\n" + "=" * 70)
    print(f" {title}")
    print("=" * 70)


def log_step(step_name, data):
    """Remember the data size after a step and print it."""
    n_features = data.shape[1] - 1  # every column except the target
    funnel.append({"step": step_name, "rows": len(data), "symptoms": n_features,
                   "diseases": data[TARGET].nunique()})
    print(f"   -> {len(data):,} rows | {n_features} symptoms | {data[TARGET].nunique()} diseases")


def file_sha256(path):
    """A fingerprint of the file. If one byte of the raw data changes, this changes."""
    sha = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):  # read 1 MB at a time
            sha.update(chunk)
    return sha.hexdigest()


# =====================================================================
# 1. LOAD RAW DATA + LINEAGE
# =====================================================================
section("1. LOAD RAW DATA")

# The raw file is downloaded by eda.py. Data prep never changes the raw file:
# raw data is read-only, and every change is made in code that can be re-run.
if not RAW_FILE.exists():
    raise FileNotFoundError(f"{RAW_FILE} not found. Run `python src/eda.py` first to download it.")

# Lineage = "which exact data was this built from?"
# Months later, the hash proves which version of the raw file a model was trained on.
raw_hash = file_sha256(RAW_FILE)
print(f"Raw file: {RAW_FILE.name}")
print(f"SHA-256:  {raw_hash[:16]}...")

# Read with small number types (0/1 fits in int8 -> 8x less memory)
header = pd.read_csv(RAW_FILE, nrows=0).columns
dtypes = {col: "int8" for col in header if col != TARGET}
dtypes[TARGET] = "string"
df = pd.read_csv(RAW_FILE, dtype=dtypes)
log_step("raw", df)


# =====================================================================
# 2. VALIDATE RAW DATA
# =====================================================================
section("2. VALIDATE RAW DATA")

# "Fail fast": if the input breaks our basic assumptions, stop NOW with a
# clear message instead of quietly training a broken model later.
# (At work, tools like Great Expectations or pandera do this; plain checks work too.)
symptom_cols = [c for c in df.columns if c != TARGET]

checks = {
    "target column exists": TARGET in df.columns,
    "no missing values": df.isna().sum().sum() == 0,
    "symptoms are only 0/1": df[symptom_cols].isin([0, 1]).all().all(),
    "target has no empty names": (df[TARGET].str.strip() != "").all(),
    "at least 100k rows": len(df) >= 100_000,
}
for name, passed in checks.items():
    print(f"   [{'PASS' if passed else 'FAIL'}] {name}")
if not all(checks.values()):
    raise ValueError("Raw data failed validation; see FAIL lines above.")

# Clean the disease names too: same disease must be spelled the same way
df[TARGET] = df[TARGET].str.strip().str.lower()


# =====================================================================
# 3. CLEAN COLUMN NAMES
# =====================================================================
section("3. CLEAN COLUMN NAMES")

# Consistent names: lower case, no spaces at the ends, single spaces inside.
# Later, the API will receive symptom names from users, and they must match these.
old_names = df.columns.tolist()
df.columns = (
    df.columns.str.strip()
    .str.lower()
    .str.replace(r"\s+", " ", regex=True)  # "back   pain" -> "back pain"
)
n_renamed = sum(old != new for old, new in zip(old_names, df.columns))
print(f"Columns renamed: {n_renamed}")


# =====================================================================
# 4. MERGE DUPLICATED COLUMNS
# =====================================================================
section("4. MERGE DUPLICATED COLUMNS")

# The EDA found 'regurgitation' and 'regurgitation.1': one symptom, two columns.
# We merge them: if EITHER column is 1, the patient has the symptom.
# For 0/1 columns "either is 1" is simply the max of the two.
base_names = pd.Series(df.columns).str.replace(r"\.\d+$", "", regex=True)  # strip ".1", ".2"
for base in base_names[base_names.duplicated()].unique():
    copies = [col for col, b in zip(df.columns, base_names) if b == base]
    print(f"   merging {copies} -> '{base}'")
    # Write the merged values into the first copy (keeps its position),
    # drop the other copies, then give the column its clean base name.
    df[copies[0]] = df[copies].max(axis=1)
    df = df.drop(columns=copies[1:]).rename(columns={copies[0]: base})
log_step("merge duplicated columns", df)


# =====================================================================
# 5. DROP ALWAYS-ZERO SYMPTOM COLUMNS
# =====================================================================
section("5. DROP EMPTY SYMPTOM COLUMNS")

# A column that is always 0 has no information. It only wastes memory and time.
# (Safe to do before the split: a column that is all-zero everywhere tells us
# nothing about the test set.)
symptom_cols = [c for c in df.columns if c != TARGET]
empty_cols = [c for c in symptom_cols if df[c].sum() == 0]
df = df.drop(columns=empty_cols)
print(f"Dropped {len(empty_cols)} columns, e.g. {empty_cols[:3]}")
log_step("drop empty columns", df)


# =====================================================================
# 6. DROP ROWS WITH NO SYMPTOMS
# =====================================================================
section("6. DROP ROWS WITH NO SYMPTOMS")

# A patient record with zero symptoms cannot be diagnosed.
# The EDA found none, but the check stays: the pipeline may run on new data later.
symptom_cols = [c for c in df.columns if c != TARGET]
has_symptoms = df[symptom_cols].sum(axis=1) > 0
print(f"Rows with no symptoms: {(~has_symptoms).sum()}")
df = df[has_symptoms]
log_step("drop rows with no symptoms", df)


# =====================================================================
# 7. DROP EXACT DUPLICATE ROWS
# =====================================================================
section("7. DROP DUPLICATES")

# 23% of rows are exact copies (same symptoms AND same disease).
# If one copy lands in train and another in test, the model is "tested" on
# rows it has already seen, and the score looks better than it really is.
#
# NOTE: rows with the same symptoms but a DIFFERENT disease are kept.
# That ambiguity is real (many diseases cause "headache + nausea"), and the
# model should learn to spread its probability across those diseases.
n_before = len(df)
df = df.drop_duplicates().reset_index(drop=True)
print(f"Removed {n_before - len(df):,} duplicate rows")
log_step("drop duplicates", df)


# =====================================================================
# 8. DROP DISEASES WITH TOO FEW EXAMPLES
# =====================================================================
section("8. DROP RARE DISEASES")

# A disease with 3 examples cannot be learned, and cannot be split into
# train / val / test. This is a business decision, so we record exactly
# which diseases are out: the final model will NOT be able to predict them.
counts = df[TARGET].value_counts()
rare_diseases = counts[counts < MIN_ROWS_PER_DISEASE].index.tolist()
df = df[~df[TARGET].isin(rare_diseases)].reset_index(drop=True)
print(f"Dropped {len(rare_diseases)} diseases with < {MIN_ROWS_PER_DISEASE} rows")
log_step(f"drop diseases with < {MIN_ROWS_PER_DISEASE} rows", df)


# =====================================================================
# 9. SPLIT: TRAIN / VALIDATION / TEST
# =====================================================================
section("9. SPLIT")

# Three sets, three jobs:
#   train      -> the model learns from it
#   validation -> we compare models and tune settings on it
#   test       -> used ONCE at the very end, for the honest final score
#
# stratify=... keeps the same disease mix in every split.
# Done in two steps: first cut off the test set, then split the rest.
train_val, test = train_test_split(
    df, test_size=TEST_SIZE, stratify=df[TARGET], random_state=RANDOM_SEED,
)
# VAL_SIZE is a share of the WHOLE data, so convert it to a share of what's left:
# 0.15 / 0.85 = 0.176 of train_val  ->  15% of the original
val_share_of_rest = VAL_SIZE / (1 - TEST_SIZE)
train, val = train_test_split(
    train_val, test_size=val_share_of_rest, stratify=train_val[TARGET], random_state=RANDOM_SEED,
)

splits = {"train": train, "val": val, "test": test}
for name, part in splits.items():
    print(f"   {name:<5}: {len(part):>7,} rows ({len(part) / len(df):.0%})")


# =====================================================================
# 10. CHECK THE SPLITS
# =====================================================================
section("10. CHECK THE SPLITS")

# 10a. Every disease must appear in every split
all_diseases = set(df[TARGET])
for name, part in splits.items():
    missing = all_diseases - set(part[TARGET])
    print(f"   [{'PASS' if not missing else 'FAIL'}] every disease present in {name}")
    if missing:
        raise ValueError(f"{len(missing)} diseases missing from {name}")

# 10b. Disease mix should be (almost) the same in each split.
# We compare each disease's share in test vs train; stratify should make it tiny.
train_share = train[TARGET].value_counts(normalize=True)
test_share = test[TARGET].value_counts(normalize=True)
max_gap = (train_share - test_share).abs().max()
print(f"   Largest difference in a disease's share (train vs test): {max_gap:.4%}")

# 10c. Overlap: how many test rows have a symptom pattern that also exists in train?
# After de-duplication these rows always have a DIFFERENT disease in train,
# so this is not leakage; it's the ambiguity found in the EDA. We still
# measure it, because it explains part of the error the models will make.
symptom_cols = [c for c in df.columns if c != TARGET]
train_patterns = set(pd.util.hash_pandas_object(train[symptom_cols], index=False))
test_patterns = pd.util.hash_pandas_object(test[symptom_cols], index=False)
overlap = test_patterns.isin(train_patterns).mean()
print(f"   Test rows whose exact symptom pattern is also in train: {overlap:.1%}")

# 10d. No row should be in two splits (the index is the original row number)
no_shared_rows = (
    set(train.index).isdisjoint(val.index)
    and set(train.index).isdisjoint(test.index)
    and set(val.index).isdisjoint(test.index)
)
print(f"   [{'PASS' if no_shared_rows else 'FAIL'}] no row appears in two splits")
if not no_shared_rows:
    raise ValueError("Some rows appear in more than one split")


# =====================================================================
# 11. SAVE DATA, ARTIFACTS AND REPORT
# =====================================================================
section("11. SAVE")

# --- 11a. Data -> Parquet ---------------------------------------------------
# Why Parquet instead of CSV? It keeps the column types (int8 stays int8),
# it is compressed (much smaller) and it loads many times faster.
for name, part in splits.items():
    path = PROCESSED_DIR / f"{name}.parquet"
    part.to_parquet(path, index=False)
    print(f"   saved {path.relative_to(PROJECT_DIR)} ({path.stat().st_size / 1024**2:.1f} MB)")

# --- 11b. Artifacts: the "contract" between data and model ---------------
# At prediction time a user sends something like ["cough", "fever"].
# The API must turn that into a row with the SAME columns in the SAME order
# the model was trained on. So we save the exact list of features...
feature_columns = [c for c in train.columns if c != TARGET]
# ...and the list of diseases the model can predict.
disease_classes = sorted(train[TARGET].unique())

(ARTIFACTS_DIR / "feature_columns.json").write_text(json.dumps(feature_columns, indent=2))
(ARTIFACTS_DIR / "disease_classes.json").write_text(json.dumps(disease_classes, indent=2))
(ARTIFACTS_DIR / "dropped_rare_diseases.json").write_text(json.dumps(sorted(rare_diseases), indent=2))
print(f"   saved artifacts/feature_columns.json ({len(feature_columns)} symptoms)")
print(f"   saved artifacts/disease_classes.json ({len(disease_classes)} diseases)")
print(f"   saved artifacts/dropped_rare_diseases.json ({len(rare_diseases)} diseases)")

# --- 11c. Metadata: everything needed to reproduce this exact output -------
metadata = {
    "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    "raw_file": RAW_FILE.name,
    "raw_file_sha256": raw_hash,
    "config": {
        "min_rows_per_disease": MIN_ROWS_PER_DISEASE,
        "test_size": TEST_SIZE,
        "val_size": VAL_SIZE,
        "random_seed": RANDOM_SEED,
    },
    "rows": {name: len(part) for name, part in splits.items()},
    "n_features": len(feature_columns),
    "n_classes": len(disease_classes),
    "dropped_empty_columns": empty_cols,
    "test_pattern_overlap_with_train": round(float(overlap), 4),
    "funnel": funnel,
}
(ARTIFACTS_DIR / "data_prep_metadata.json").write_text(json.dumps(metadata, indent=2))
print("   saved artifacts/data_prep_metadata.json")

# --- 11d. Human-readable report ------------------------------------------
funnel_table = pd.DataFrame(funnel).to_markdown(index=False, intfmt=",")
split_table = pd.DataFrame({
    "split": list(splits),
    "rows": [len(p) for p in splits.values()],
    "share": [f"{len(p) / len(df):.0%}" for p in splits.values()],
    "smallest disease (rows)": [p[TARGET].value_counts().min() for p in splits.values()],
}).to_markdown(index=False, intfmt=",")

report = f"""# Data Preparation Report

Created: {metadata['created_at']}
Raw file: `{RAW_FILE.name}` (SHA-256 `{raw_hash[:16]}…`)

## Data funnel
How the data shrank at each step:

{funnel_table}

## Splits
{split_table}

- Stratified by disease, seed {RANDOM_SEED}.
- Largest difference in a disease's share between train and test: {max_gap:.4%}.
- {overlap:.1%} of test rows share their exact symptom pattern with a train row of a
  *different* disease (real ambiguity, not leakage).

## Decisions
| Decision | Why |
|---|---|
| Merged duplicated columns (e.g. `regurgitation.1`) | Same symptom stored twice |
| Dropped {len(empty_cols)} always-zero symptom columns | No information |
| Dropped exact duplicate rows | Prevent the same row being in train and test (leakage) |
| Kept same-symptoms/different-disease rows | Real ambiguity; models should output probabilities |
| Dropped {len(rare_diseases)} diseases with < {MIN_ROWS_PER_DISEASE} rows | Too few to learn or to evaluate; the model cannot predict these |
| No scaling, resampling or label encoding here | These are learned from data, so they belong in the training pipeline |

## Outputs
- `data/processed/train.parquet`, `val.parquet`, `test.parquet`
- `artifacts/feature_columns.json`: exact symptom columns and their order
- `artifacts/disease_classes.json`: diseases the model can predict
- `artifacts/dropped_rare_diseases.json`: diseases the model cannot predict
- `artifacts/data_prep_metadata.json`: config, counts and raw-file hash
"""
(REPORT_DIR / "data_prep_report.md").write_text(report)
print("   saved reports/data_prep_report.md")

section("DONE")
print(pd.DataFrame(funnel).to_string(index=False))
