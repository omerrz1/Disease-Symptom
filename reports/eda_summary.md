# EDA Summary — Disease–Symptom Dataset

Source: `dhivyeshrk/Disease-Symptom-Extensive-Clean` (Hugging Face)

## 1. Overview
- **246,945 rows**, **377 binary symptom columns**, 1 target column (`diseases`).
- Task type: **multi-class classification** with **773 diseases**.
- Memory after downcasting to int8: ~95 MB.

## 2. Data quality
| Check | Result |
|---|---|
| Missing values | 0 |
| Symptom values only 0/1 | True |
| Exact duplicate rows | 57,298 (23.2%) |
| Symptoms that never appear | 49 |
| Rows with zero symptoms | 0 |
| Column names with stray spaces | 0 |
| Duplicated column names | 1 |

## 3. Target (disease)
- Rows per disease: max **1,219** (`cystitis`), median **168**, min **1**.
- Imbalance ratio: **1,219 : 1**.
- **19 diseases have just 1 example**; 96 have fewer than 10.
- The top 20% of diseases hold **57%** of the rows.

## 4. Features (symptoms)
- Matrix is **98.6% zeros** (very sparse).
- Each record has 1–12 symptoms (mean 5.3).
- Most common symptom: `sharp abdominal pain` (13.1% of rows).
- 44 symptoms appear in <0.1% of rows; 40 symptoms belong to exactly one disease.
- 3 symptom pairs have |phi| ≥ 0.5 (redundant information).
- **78% of within-disease symptom rates sit between 40% and 60%**: the data looks
  synthetically augmented (each symptom kept with ~50% chance), not like real patient records.

## 5. Ambiguity and similar diseases
- 169,888 unique symptom patterns; **12,634 of them map to more than one disease**
  (16.1% of rows).
- Theoretical **maximum accuracy ≈ 91.6%**: no model can beat this on this data.
- 17 disease pairs have a symptom-profile cosine similarity ≥ 0.90.

Most similar disease pairs:

| disease_a                | disease_b                  |   similarity |
|:-------------------------|:---------------------------|-------------:|
| open wound of the finger | open wound of the hand     |        1     |
| heart contusion          | kaposi sarcoma             |        0.995 |
| dislocation of the knee  | dislocation of the patella |        0.982 |
| corneal disorder         | dry eye of unknown cause   |        0.942 |
| skin disorder            | skin polyp                 |        0.935 |

## 6. Recommendations before modelling
1. **Drop the 49 always-zero symptom columns**; they carry no information.
2. **Deduplicate before splitting** train/test (or split by unique pattern) to avoid leakage and inflated scores.
3. **Handle rare classes**: merge or drop diseases with < 10 examples, or collect more data;
   stratified splitting is impossible for single-example classes.
4. **Use imbalance-aware metrics**: macro-F1 and top-k accuracy, not just accuracy.
   Consider `class_weight="balanced"`.
5. **Treat ~92% as the accuracy ceiling**; report top-3/top-5 accuracy, which suits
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
