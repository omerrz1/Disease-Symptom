"""
=====================================================================
 Exploratory Data Analysis (EDA)
 Dataset: dhivyeshrk/Disease-Symptom-Extensive-Clean (Hugging Face)
=====================================================================

WHAT THIS SCRIPT DOES
---------------------
A data scientist at work does EDA to answer one question:
    "Can I trust this data, and what will it take to model it?"

So we go through the same checklist used in industry:

    1. Load the data (and make it memory-efficient)
    2. First look            -> shape, types, sample rows
    3. Data quality          -> missing values, invalid values, duplicates,
                                useless columns, messy column names
    4. Target analysis       -> how many diseases? is it balanced?
    5. Feature analysis      -> how common is each symptom?
    6. Row analysis          -> how many symptoms does a patient record have?
    7. Disease vs symptom    -> which symptoms define which disease?
    8. Symptom vs symptom    -> which symptoms appear together (redundancy)?
    9. Label ambiguity       -> same symptoms, different disease? (noise ceiling)
   10. Similar diseases      -> which diseases will a model confuse?
   11. Summary & recommendations -> written to reports/eda_summary.md

HOW TO RUN
----------
    python src/eda.py

Outputs:
    data/raw/   -> the downloaded CSV (cached, only downloaded once)
    figures/    -> all charts as PNG files
    reports/    -> eda_summary.md with every key finding
"""

# ---------------------------------------------------------------------
# 0. IMPORTS & SETTINGS
# ---------------------------------------------------------------------
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # save charts to files instead of opening windows
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from huggingface_hub import hf_hub_download
from sklearn.metrics.pairwise import cosine_similarity

# --- Where things live -------------------------------------------------
PROJECT_DIR = Path(__file__).parent.parent   # src/eda.py -> project root
DATA_DIR = PROJECT_DIR / "data" / "raw"
FIG_DIR = PROJECT_DIR / "figures"
REPORT_DIR = PROJECT_DIR / "reports"
for folder in (DATA_DIR, FIG_DIR, REPORT_DIR):
    folder.mkdir(parents=True, exist_ok=True)

# --- Dataset info --------------------------------------------------------
REPO_ID = "dhivyeshrk/Disease-Symptom-Extensive-Clean"
FILE_NAME = "Final_Augmented_dataset_Diseases_and_Symptoms.csv"
TARGET = "diseases"  # the column we would want to predict

# --- Reproducibility: any random step gives the same result every run ---
RANDOM_SEED = 42

# --- Chart style: one calm look for every figure -------------------------
MAIN_COLOR = "#257de0"     # single blue for all one-series bar charts
TEXT_COLOR = "#191919"
MUTED_COLOR = "#666666"
sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams.update({
    "figure.dpi": 110,
    "savefig.dpi": 150,
    "savefig.bbox": "tight",
    "axes.edgecolor": "#cccccc",
    "axes.labelcolor": TEXT_COLOR,
    "text.color": TEXT_COLOR,
    "xtick.color": MUTED_COLOR,
    "ytick.color": MUTED_COLOR,
    "grid.color": "#eeeeee",
    "axes.titleweight": "bold",
})

# --- Pandas display: show more columns when printing -----------------------
pd.set_option("display.width", 140)
pd.set_option("display.max_columns", 20)

# We collect every important number here, then write it to the report at the end
findings = {}


# ---------------------------------------------------------------------
# Small helper functions (keep the main code readable)
# ---------------------------------------------------------------------
def section(title):
    """Print a big header so the console output is easy to follow."""
    print("\n" + "=" * 70)
    print(f" {title}")
    print("=" * 70)


def save_fig(name):
    """Save the current chart into figures/ and close it (frees memory)."""
    path = FIG_DIR / name
    plt.savefig(path)
    plt.close()
    print(f"   [chart saved] figures/{name}")


# =====================================================================
# 1. LOAD THE DATA
# =====================================================================
section("1. LOAD DATA")

# hf_hub_download downloads the file once and re-uses it on the next run
csv_path = hf_hub_download(
    repo_id=REPO_ID,
    filename=FILE_NAME,
    repo_type="dataset",
    local_dir=DATA_DIR,
)
print(f"File: {csv_path}")

# MEMORY TIP (very common in industry):
# Every symptom column only holds 0 or 1. By default pandas stores them as
# int64 (8 bytes per value). int8 (1 byte) is enough -> about 8x less memory.
# We read only the header first, to know the column names.
header = pd.read_csv(csv_path, nrows=0).columns
dtypes = {col: "int8" for col in header if col != TARGET}
dtypes[TARGET] = "string"

df = pd.read_csv(csv_path, dtype=dtypes)

memory_mb = df.memory_usage(deep=True).sum() / 1024**2
print(f"Loaded {df.shape[0]:,} rows x {df.shape[1]:,} columns ({memory_mb:,.0f} MB in memory)")

# Split into features (X = symptoms) and target (y = disease)
symptom_cols = [c for c in df.columns if c != TARGET]
X = df[symptom_cols]
y = df[TARGET]

findings["rows"] = len(df)
findings["symptom_columns"] = len(symptom_cols)
findings["memory_mb"] = round(memory_mb)


# =====================================================================
# 2. FIRST LOOK
# =====================================================================
section("2. FIRST LOOK")

print("\nFirst 5 rows (first 8 columns):")
print(df.iloc[:5, :8])

print("\nColumn types:")
print(df.dtypes.value_counts())

# Data shape tells us the "type" of problem:
# many rows, one text label, hundreds of 0/1 columns
# -> a multi-class classification problem with sparse binary features
print(f"\nTarget column: '{TARGET}'  |  Feature columns: {len(symptom_cols)} binary symptoms")


# =====================================================================
# 3. DATA QUALITY CHECKS
# =====================================================================
section("3. DATA QUALITY")

# --- 3a. Missing values ---------------------------------------------------
missing_total = int(df.isna().sum().sum())
print(f"Missing values in the whole table: {missing_total}")
findings["missing_values"] = missing_total

# --- 3b. Invalid values ---------------------------------------------------
# Symptom columns must contain ONLY 0 or 1. Anything else is a data bug.
unique_values = np.unique(X.to_numpy())
print(f"Unique values found in symptom columns: {unique_values.tolist()}")
is_binary = set(unique_values.tolist()) <= {0, 1}
print("All symptom columns are binary (0/1)." if is_binary else "WARNING: non-binary values found!")
findings["features_binary"] = is_binary

# --- 3c. Column name problems ---------------------------------------------
# Messy names (extra spaces, upper case, duplicates) break code later on.
names = pd.Series(symptom_cols)
untrimmed = names[names != names.str.strip()].tolist()
# Normalise names: strip spaces, lower case, and remove a ".1"/".2" suffix
# (that suffix is how pandas - or an earlier export - marks a repeated column name)
normalised = names.str.strip().str.lower().str.replace(r"\.\d+$", "", regex=True)
duplicated_names = names[normalised.duplicated()].tolist()
print(f"Column names with extra spaces: {len(untrimmed)} {untrimmed[:5]}")
print(f"Duplicated column names (ignoring case/spaces): {len(duplicated_names)} {duplicated_names[:5]}")
findings["untrimmed_names"] = untrimmed
findings["duplicated_names"] = duplicated_names

# --- 3d. Useless columns: symptoms that NEVER appear ------------------------
# A column that is always 0 carries zero information for a model.
symptom_counts = X.sum()  # how many rows have each symptom
empty_symptoms = symptom_counts[symptom_counts == 0].index.tolist()
print(f"Symptoms that never appear (always 0): {len(empty_symptoms)}")
print(f"   e.g. {empty_symptoms[:5]}")
findings["empty_symptoms"] = empty_symptoms

# --- 3e. Rows with no symptoms at all -------------------------------------
symptoms_per_row = X.sum(axis=1)
empty_rows = int((symptoms_per_row == 0).sum())
print(f"Rows with zero symptoms: {empty_rows}")
findings["empty_rows"] = empty_rows

# --- 3f. Duplicate rows -----------------------------------------------------
# Duplicates are dangerous: if the same row lands in both train and test,
# the test score looks better than reality (this is called DATA LEAKAGE).
dup_mask = df.duplicated()
n_dups = int(dup_mask.sum())
print(f"Exact duplicate rows: {n_dups:,} ({n_dups / len(df):.1%} of the data)")
findings["duplicate_rows"] = n_dups
findings["duplicate_pct"] = n_dups / len(df)

# Which diseases are most affected by duplication?
dup_rate_by_disease = dup_mask.groupby(y).mean().sort_values(ascending=False)
print("\nDiseases with the highest share of duplicate rows:")
print(dup_rate_by_disease.head(5).map("{:.0%}".format).to_string())


# =====================================================================
# 4. TARGET ANALYSIS (the disease column)
# =====================================================================
section("4. TARGET (DISEASE) ANALYSIS")

class_counts = y.value_counts()
n_classes = len(class_counts)
print(f"Number of different diseases: {n_classes}")
print("\nSamples per disease (summary):")
print(class_counts.describe().round(1).to_string())

# Imbalance ratio = biggest class / smallest class. 1 = perfectly balanced.
imbalance_ratio = class_counts.max() / class_counts.min()
print(f"\nImbalance ratio (largest / smallest): {imbalance_ratio:,.0f} : 1")

# Classes that are too small to learn from / to split into train-test
singletons = class_counts[class_counts == 1].index.tolist()
under_10 = class_counts[class_counts < 10]
print(f"Diseases with only 1 example: {len(singletons)}")
print(f"Diseases with fewer than 10 examples: {len(under_10)}")

# Concentration: what share of the data do the top 20% of diseases hold?
top_20pct = int(n_classes * 0.2)
share_top_20pct = class_counts.iloc[:top_20pct].sum() / len(y)
print(f"The top 20% of diseases hold {share_top_20pct:.0%} of all rows")

findings.update({
    "n_classes": n_classes,
    "class_max": int(class_counts.max()),
    "class_min": int(class_counts.min()),
    "class_median": float(class_counts.median()),
    "imbalance_ratio": float(imbalance_ratio),
    "singleton_classes": len(singletons),
    "classes_under_10": len(under_10),
    "share_top_20pct": share_top_20pct,
    "top_class": class_counts.index[0],
})

# --- Chart: how many examples does each disease have? -----------------
fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))

# Left: every disease sorted from biggest to smallest (log scale shows the long tail)
axes[0].plot(range(n_classes), class_counts.values, color=MAIN_COLOR, linewidth=2)
axes[0].set_yscale("log")
axes[0].set_title("Samples per disease, sorted (log scale)")
axes[0].set_xlabel("Disease rank")
axes[0].set_ylabel("Number of rows")

# Right: histogram - how many diseases have ~N examples
axes[1].hist(class_counts.values, bins=40, color=MAIN_COLOR, edgecolor="white")
axes[1].set_title("Distribution of class sizes")
axes[1].set_xlabel("Rows per disease")
axes[1].set_ylabel("Number of diseases")
save_fig("01_class_distribution.png")

# --- Chart: largest and smallest diseases --------------------------------
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
class_counts.head(20).sort_values().plot.barh(ax=axes[0], color=MAIN_COLOR)
axes[0].set_title("20 most common diseases")
axes[0].set_xlabel("Rows")
axes[0].set_ylabel("")
class_counts.tail(20).sort_values().plot.barh(ax=axes[1], color=MAIN_COLOR)
axes[1].set_title("20 rarest diseases")
axes[1].set_xlabel("Rows")
axes[1].set_ylabel("")
plt.tight_layout()
save_fig("02_top_and_bottom_diseases.png")


# =====================================================================
# 5. FEATURE ANALYSIS (the symptom columns)
# =====================================================================
section("5. FEATURE (SYMPTOM) ANALYSIS")

# Prevalence = % of rows that have this symptom
prevalence = (symptom_counts / len(df)).sort_values(ascending=False)
print("Most common symptoms (% of rows):")
print(prevalence.head(10).map("{:.1%}".format).to_string())

# Sparsity = how much of the table is zeros. Very high -> use sparse matrices.
sparsity = 1 - X.to_numpy().mean()
print(f"\nSparsity of the symptom matrix: {sparsity:.2%} zeros")

# Rare symptoms (present but in < 0.1% of rows) -> weak signal, may overfit
rare_symptoms = prevalence[(prevalence > 0) & (prevalence < 0.001)]
print(f"Rare symptoms (appear in <0.1% of rows): {len(rare_symptoms)}")

# How many DIFFERENT diseases does each symptom appear in?
# A symptom found in only 1 disease is a perfect "giveaway" for that disease.
used_cols = [c for c in symptom_cols if c not in empty_symptoms]
diseases_per_symptom = (X[used_cols].groupby(y).max()).sum()
exclusive_symptoms = diseases_per_symptom[diseases_per_symptom == 1]
print(f"Symptoms linked to exactly ONE disease: {len(exclusive_symptoms)}")
print("Symptoms linked to the MOST diseases (very generic):")
print(diseases_per_symptom.sort_values(ascending=False).head(5).to_string())

findings.update({
    "sparsity": sparsity,
    "rare_symptoms": len(rare_symptoms),
    "exclusive_symptoms": len(exclusive_symptoms),
    "top_symptom": prevalence.index[0],
    "top_symptom_pct": prevalence.iloc[0],
})

# --- Chart: top 30 symptoms --------------------------------------------
plt.figure(figsize=(9, 8))
(prevalence.head(30) * 100).sort_values().plot.barh(color=MAIN_COLOR)
plt.title("30 most common symptoms")
plt.xlabel("% of rows with the symptom")
save_fig("03_top_symptoms.png")


# =====================================================================
# 6. ROW ANALYSIS (symptoms per patient record)
# =====================================================================
section("6. SYMPTOMS PER RECORD")

print(symptoms_per_row.describe().round(2).to_string())

# Average number of symptoms per disease: are some diseases described
# with far fewer symptoms (harder to predict)?
avg_symptoms_by_disease = symptoms_per_row.groupby(y).mean().sort_values()
print("\nDiseases with the FEWEST symptoms on average:")
print(avg_symptoms_by_disease.head(5).round(2).to_string())

findings["symptoms_per_row_mean"] = symptoms_per_row.mean()
findings["symptoms_per_row_min"] = int(symptoms_per_row.min())
findings["symptoms_per_row_max"] = int(symptoms_per_row.max())

# --- Chart ------------------------------------------------------------------
plt.figure(figsize=(9, 4.5))
bins = np.arange(symptoms_per_row.min(), symptoms_per_row.max() + 2) - 0.5  # one bar per integer
plt.hist(symptoms_per_row, bins=bins, color=MAIN_COLOR, edgecolor="white")
plt.title("How many symptoms does each record have?")
plt.xlabel("Number of symptoms in the record")
plt.ylabel("Number of rows")
save_fig("04_symptoms_per_record.png")


# =====================================================================
# 7. DISEASE vs SYMPTOM (bivariate analysis)
# =====================================================================
section("7. DISEASE vs SYMPTOM")

# "Disease profile" = for each disease, the % of its rows that show each symptom.
# This 773 x 328 table is the heart of the dataset.
disease_profile = X[used_cols].groupby(y).mean()

# Print the top 3 symptoms for the 5 most common diseases
for disease in class_counts.index[:5]:
    top3 = disease_profile.loc[disease].nlargest(3)
    pretty = ", ".join(f"{s} ({p:.0%})" for s, p in top3.items())
    print(f"- {disease}: {pretty}")

# --- Is this real or synthetic data? ---------------------------------------
# In real patient data, a symptom's rate inside a disease varies a lot
# (fever might be 95% for flu, 10% for something else).
# If almost every rate sits near 50%, the rows were probably GENERATED by
# randomly switching each known symptom on/off with ~50% chance (augmentation).
# We look only at diseases with >= 100 rows so small classes don't add noise.
big_diseases = class_counts[class_counts >= 100].index
rates = disease_profile.loc[big_diseases].to_numpy().ravel()
rates = rates[rates > 0]  # keep only symptoms the disease actually has
share_near_half = ((rates > 0.4) & (rates < 0.6)).mean()
print(f"\nDisease-symptom rates between 40% and 60%: {share_near_half:.0%}")
print("-> strong sign the dataset is synthetically augmented" if share_near_half > 0.5
      else "-> rates look varied, like real-world data")
findings["share_rates_near_half"] = share_near_half

plt.figure(figsize=(9, 4.5))
plt.hist(rates * 100, bins=50, color=MAIN_COLOR, edgecolor="white")
plt.title("Within-disease symptom rates (diseases with 100+ rows)")
plt.xlabel("% of a disease's rows that show the symptom")
plt.ylabel("Number of (disease, symptom) pairs")
save_fig("07_within_disease_symptom_rates.png")

# --- Chart: heatmap of top diseases x their key symptoms ------------------
top_diseases = class_counts.index[:15]
# take the 3 strongest symptoms of each top disease, keep each symptom once
key_symptoms = []
for disease in top_diseases:
    for symptom in disease_profile.loc[disease].nlargest(3).index:
        if symptom not in key_symptoms:
            key_symptoms.append(symptom)

plt.figure(figsize=(16, 7))
sns.heatmap(
    disease_profile.loc[top_diseases, key_symptoms],
    cmap="Blues", vmin=0, vmax=1,
    cbar_kws={"label": "Share of disease rows with symptom"},
    linewidths=0.5, linecolor="white",
)
plt.title("Key symptoms of the 15 most common diseases")
plt.xlabel("")
plt.ylabel("")
save_fig("05_disease_symptom_heatmap.png")


# =====================================================================
# 8. SYMPTOM vs SYMPTOM (correlation / redundancy)
# =====================================================================
section("8. SYMPTOM CORRELATION")

# For 0/1 data, the normal Pearson correlation is called the "phi coefficient".
# Computing it on 247k rows is heavy, so we use a random sample of 50,000 rows.
# A random sample this big gives almost identical correlations - standard practice.
sample = X[used_cols].sample(n=50_000, random_state=RANDOM_SEED)
corr = sample.astype("float32").corr()

# Find pairs of symptoms that almost always appear together.
# Keep only the upper triangle so each pair is listed once.
upper = corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1))
pairs = upper.stack().rename("phi").reset_index()
pairs.columns = ["symptom_a", "symptom_b", "phi"]
strong_pairs = pairs[pairs["phi"].abs() >= 0.5].sort_values("phi", ascending=False)
print(f"Symptom pairs with |correlation| >= 0.5: {len(strong_pairs)}")
print(strong_pairs.head(10).round(2).to_string(index=False))
findings["strong_symptom_pairs"] = len(strong_pairs)
findings["top_symptom_pairs"] = strong_pairs.head(5)

# --- Chart: correlation of the 25 most common symptoms ---------------------
top25 = prevalence.head(25).index
# The matrix is a mirror image, and the diagonal is always 1 (a symptom vs itself).
# Hiding the upper half + diagonal leaves only the useful information.
hide = np.triu(np.ones((len(top25), len(top25)), dtype=bool))
plt.figure(figsize=(12, 10))
sns.heatmap(
    corr.loc[top25, top25], mask=hide,
    cmap="RdBu_r", center=0, vmin=-0.5, vmax=0.5,
    square=True, linewidths=0.5, linecolor="white",
    cbar_kws={"label": "Phi correlation", "shrink": 0.7},
)
plt.title("Correlation between the 25 most common symptoms")
save_fig("06_symptom_correlation.png")


# =====================================================================
# 9. LABEL AMBIGUITY (same symptoms -> different diseases)
# =====================================================================
section("9. LABEL AMBIGUITY")

# If two patients have EXACTLY the same symptoms but different diseases,
# no model can tell them apart. This puts a ceiling on achievable accuracy.
#
# Trick: turn each row's 377 zeros/ones into one number (a "hash"),
# so we can group identical symptom patterns quickly.
pattern_id = pd.util.hash_pandas_object(X, index=False)
patterns = pd.DataFrame({"pattern": pattern_id.values, "disease": y.values})

n_unique_patterns = patterns["pattern"].nunique()
diseases_per_pattern = patterns.groupby("pattern")["disease"].nunique()
ambiguous_patterns = diseases_per_pattern[diseases_per_pattern > 1]
rows_in_ambiguous = patterns["pattern"].isin(ambiguous_patterns.index).sum()

print(f"Unique symptom patterns: {n_unique_patterns:,} (out of {len(df):,} rows)")
print(f"Patterns that map to more than 1 disease: {len(ambiguous_patterns):,}")
print(f"Rows affected by this ambiguity: {rows_in_ambiguous:,} ({rows_in_ambiguous / len(df):.1%})")

# Best possible accuracy: for each pattern, always guess its most frequent disease.
# Even a perfect model cannot beat this number on this data.
best_guess_hits = patterns.groupby(["pattern", "disease"]).size().groupby(level=0).max().sum()
max_accuracy = best_guess_hits / len(df)
print(f"Theoretical MAX accuracy (memorising every pattern): {max_accuracy:.1%}")

findings.update({
    "unique_patterns": n_unique_patterns,
    "ambiguous_patterns": len(ambiguous_patterns),
    "rows_ambiguous_pct": rows_in_ambiguous / len(df),
    "max_accuracy": max_accuracy,
})


# =====================================================================
# 10. SIMILAR DISEASES (what a model will confuse)
# =====================================================================
section("10. MOST SIMILAR DISEASES")

# Compare disease profiles with cosine similarity (1 = identical symptom profile).
sim = cosine_similarity(disease_profile.to_numpy())
np.fill_diagonal(sim, 0)  # ignore "disease vs itself"

# Read the upper triangle into a table of pairs
i_idx, j_idx = np.triu_indices_from(sim, k=1)
sim_pairs = pd.DataFrame({
    "disease_a": disease_profile.index[i_idx],
    "disease_b": disease_profile.index[j_idx],
    "similarity": sim[i_idx, j_idx],
}).sort_values("similarity", ascending=False)

very_similar = sim_pairs[sim_pairs["similarity"] >= 0.9]
print(f"Disease pairs with similarity >= 0.90: {len(very_similar)}")
print(sim_pairs.head(10).round(3).to_string(index=False))
findings["very_similar_pairs"] = len(very_similar)
findings["top_similar_pairs"] = sim_pairs.head(5)


# =====================================================================
# 11. SUMMARY & RECOMMENDATIONS
# =====================================================================
section("11. SUMMARY")

f = findings  # short name
report = f"""# EDA Summary — Disease–Symptom Dataset

Source: `{REPO_ID}` (Hugging Face)

## 1. Overview
- **{f['rows']:,} rows**, **{f['symptom_columns']} binary symptom columns**, 1 target column (`{TARGET}`).
- Task type: **multi-class classification** with **{f['n_classes']} diseases**.
- Memory after downcasting to int8: ~{f['memory_mb']} MB.

## 2. Data quality
| Check | Result |
|---|---|
| Missing values | {f['missing_values']} |
| Symptom values only 0/1 | {f['features_binary']} |
| Exact duplicate rows | {f['duplicate_rows']:,} ({f['duplicate_pct']:.1%}) |
| Symptoms that never appear | {len(f['empty_symptoms'])} |
| Rows with zero symptoms | {f['empty_rows']} |
| Column names with stray spaces | {len(f['untrimmed_names'])} |
| Duplicated column names | {len(f['duplicated_names'])} |

## 3. Target (disease)
- Rows per disease: max **{f['class_max']:,}** (`{f['top_class']}`), median **{f['class_median']:.0f}**, min **{f['class_min']}**.
- Imbalance ratio: **{f['imbalance_ratio']:,.0f} : 1**.
- **{f['singleton_classes']} diseases have just 1 example**; {f['classes_under_10']} have fewer than 10.
- The top 20% of diseases hold **{f['share_top_20pct']:.0%}** of the rows.

## 4. Features (symptoms)
- Matrix is **{f['sparsity']:.1%} zeros** (very sparse).
- Each record has {f['symptoms_per_row_min']}–{f['symptoms_per_row_max']} symptoms (mean {f['symptoms_per_row_mean']:.1f}).
- Most common symptom: `{f['top_symptom']}` ({f['top_symptom_pct']:.1%} of rows).
- {f['rare_symptoms']} symptoms appear in <0.1% of rows; {f['exclusive_symptoms']} symptoms belong to exactly one disease.
- {f['strong_symptom_pairs']} symptom pairs have |phi| ≥ 0.5 (redundant information).
- **{f['share_rates_near_half']:.0%} of within-disease symptom rates sit between 40% and 60%**: the data looks
  synthetically augmented (each symptom kept with ~50% chance), not like real patient records.

## 5. Ambiguity and similar diseases
- {f['unique_patterns']:,} unique symptom patterns; **{f['ambiguous_patterns']:,} of them map to more than one disease**
  ({f['rows_ambiguous_pct']:.1%} of rows).
- Theoretical **maximum accuracy ≈ {f['max_accuracy']:.1%}**: no model can beat this on this data.
- {f['very_similar_pairs']} disease pairs have a symptom-profile cosine similarity ≥ 0.90.

Most similar disease pairs:

{f['top_similar_pairs'].round(3).to_markdown(index=False)}

## 6. Recommendations before modelling
1. **Drop the {len(f['empty_symptoms'])} always-zero symptom columns**; they carry no information.
2. **Deduplicate before splitting** train/test (or split by unique pattern) to avoid leakage and inflated scores.
3. **Handle rare classes**: merge or drop diseases with < 10 examples, or collect more data;
   stratified splitting is impossible for single-example classes.
4. **Use imbalance-aware metrics**: macro-F1 and top-k accuracy, not just accuracy.
   Consider `class_weight="balanced"`.
5. **Treat ~{f['max_accuracy']:.0%} as the accuracy ceiling**; report top-3/top-5 accuracy, which suits
   a symptom checker better than a single guess.
6. **Use sparse matrices and simple, fast baselines** first (Naive Bayes, logistic regression),
   then tree ensembles.
7. Correlated symptom pairs are fine for trees; for linear models consider regularisation.
8. **Merge or rename duplicate columns** (e.g. `regurgitation` / `regurgitation.1`).
9. **Be careful with claims**: because the data looks synthetic, high test scores will not
   transfer to real patients without validation on real clinical data.

## Figures
- `figures/01_class_distribution.png`
- `figures/02_top_and_bottom_diseases.png`
- `figures/03_top_symptoms.png`
- `figures/04_symptoms_per_record.png`
- `figures/05_disease_symptom_heatmap.png`
- `figures/06_symptom_correlation.png`
- `figures/07_within_disease_symptom_rates.png`
"""

report_path = REPORT_DIR / "eda_summary.md"
report_path.write_text(report)
print(report)
print(f"Report saved to {report_path}")
