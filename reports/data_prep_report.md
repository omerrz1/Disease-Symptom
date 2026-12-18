# Data Preparation Report

Created: 2026-12-09T11:23:14+00:00
Raw file: `Final_Augmented_dataset_Diseases_and_Symptoms.csv` (SHA-256 `8de90603ebada467…`)

## Data funnel
How the data shrank at each step:

| step                         |    rows |   symptoms |   diseases |
|:-----------------------------|--------:|-----------:|-----------:|
| raw                          | 246,945 |        377 |        773 |
| merge duplicated columns     | 246,945 |        376 |        773 |
| drop empty columns           | 246,945 |        327 |        773 |
| drop rows with no symptoms   | 246,945 |        327 |        773 |
| drop duplicates              | 189,647 |        327 |        773 |
| drop diseases with < 30 rows | 187,162 |        327 |        483 |

## Splits
| split   |    rows | share   |   smallest disease (rows) |
|:--------|--------:|:--------|--------------------------:|
| train   | 131,012 | 70%     |                        21 |
| val     |  28,075 | 15%     |                         5 |
| test    |  28,075 | 15%     |                         4 |

- Stratified by disease, seed 42.
- Largest difference in a disease's share between train and test: 0.0023%.
- 13.8% of test rows share their exact symptom pattern with a train row of a
  *different* disease (real ambiguity, not leakage).

## Decisions
| Decision | Why |
|---|---|
| Merged duplicated columns (e.g. `regurgitation.1`) | Same symptom stored twice |
| Dropped 49 always-zero symptom columns | No information |
| Dropped exact duplicate rows | Prevent the same row being in train and test (leakage) |
| Kept same-symptoms/different-disease rows | Real ambiguity; models should output probabilities |
| Dropped 290 diseases with < 30 rows | Too few to learn or to evaluate; the model cannot predict these |
| No scaling, resampling or label encoding here | These are learned from data, so they belong in the training pipeline |

## Outputs
- `data/processed/train.parquet`, `val.parquet`, `test.parquet`
- `artifacts/feature_columns.json`: exact symptom columns and their order
- `artifacts/disease_classes.json`: diseases the model can predict
- `artifacts/dropped_rare_diseases.json`: diseases the model cannot predict
- `artifacts/data_prep_metadata.json`: config, counts and raw-file hash
