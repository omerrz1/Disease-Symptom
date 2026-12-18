# Disease classification from symptom patterns

This learning project trains a PyTorch neural network to predict a disease label from 327 binary symptom indicators. It uses the [Disease–Symptom Extensive Clean dataset](https://huggingface.co/datasets/dhivyeshrk/Disease-Symptom-Extensive-Clean).

**The model reached 83.17% validation accuracy across 483 classes.** Some identical symptom patterns have different labels, and the model cannot predict diseases excluded during preparation. These results describe the dataset only. The model is unsuitable for medical diagnosis.

## Run the pipeline

Use Python 3.12 from the project root. The first step downloads the dataset from Hugging Face. Run the scripts in order because each reads files produced by the previous step.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python src/eda.py
python src/data_prep.py
python src/train.py
```

| Stage | What happens | Saved report |
| --- | --- | --- |
| Explore | Download the CSV to `data/raw/` and plot class frequencies and symptom patterns | [Exploratory analysis](reports/eda_summary.md) |
| Prepare | Remove duplicate rows, merge redundant features and exclude diseases with fewer than 30 examples | [Data preparation](reports/data_prep_report.md) |
| Train | Fit a network with one 256-unit hidden layer and save the weights with the lowest validation loss to `models/disease_mlp.pt` | [Training history](reports/training_report.md) |

Preparation writes stratified Parquet splits to `data/processed/` and the ordered feature and class lists to `artifacts/`. Git excludes these generated directories and the model weights. Rerunning the pipeline refreshes the tracked reports and figures.

## Validation results

The cleaned dataset contains 131,012 training rows, 28,075 validation rows and 28,075 test rows. The best checkpoint came from epoch 21 of 26. The test split remains reserved for evaluation.

| Metric | Validation |
| --- | ---: |
| Accuracy | 83.17% |
| Top-5 accuracy | 97.61% |
| Macro F1 | 0.8113 |

![Training and validation metrics over 26 epochs](figures/08_training_curves.png)

For background on the classification methods, see the [study guide (PDF)](docs/classification_guide.pdf).
