"""
=====================================================================
 Training: a neural network (MLP) in PyTorch
 Task: predict a disease from a patient's symptoms
=====================================================================

WHERE THIS FITS
---------------
    data/processed/  ->  [train.py]  ->  models/  ->  evaluate.py  ->  serve.py
                         (THIS FILE)

THE MODEL: an MLP (multi-layer perceptron)
------------------------------------------
    327 symptoms (0/1)          256 hidden neurons            483 diseases
    [fever=1, cough=0, ...] -> [ReLU( weights x input )] -> [one score per disease]
                                                                    |
                                                         softmax -> probabilities

THE 5 PYTORCH BUILDING BLOCKS (you'll see each one below)
----------------------------------------------------------
    1. Tensor       PyTorch's array (like a numpy array, but can run on a GPU
                    and remembers how it was computed, so it can learn)
    2. DataLoader   hands the data to the model in small shuffled batches
    3. nn.Module    the model: its layers + how data flows through them
    4. Loss         one number: how wrong the model is right now
    5. Optimizer    nudges every weight a little to make the loss smaller

THE TRAINING LOOP (the heart of every PyTorch project)
------------------------------------------------------
    for each epoch (= one full pass over the training data):
        for each batch of 512 patients:
            1. predict          scores = model(X)
            2. measure error    loss = loss_fn(scores, y)
            3. clear old grads  optimizer.zero_grad()
            4. backpropagate    loss.backward()   <- computes how each weight affects the loss
            5. update weights   optimizer.step()  <- moves each weight a little downhill
        then score train AND validation, and save both for the charts

READING THE CHARTS (figures/08_training_curves.png)
---------------------------------------------------
    underfitting : train AND validation are both bad      -> model too simple / too little training
    good fit     : both improve, and stay close together
    overfitting  : train keeps improving, validation gets WORSE
                   -> the model is memorising training patients instead of learning patterns
    Early stopping watches validation loss and keeps the best epoch's weights.

HOW TO RUN
----------
    python src/train.py
"""

# ---------------------------------------------------------------------
# 0. IMPORTS & SETTINGS
# ---------------------------------------------------------------------
import copy
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

# --- Where things live -------------------------------------------------
PROJECT_DIR = Path(__file__).parent.parent
PROCESSED_DIR = PROJECT_DIR / "data" / "processed"
ARTIFACTS_DIR = PROJECT_DIR / "artifacts"
MODELS_DIR = PROJECT_DIR / "models"
FIGURES_DIR = PROJECT_DIR / "figures"
REPORT_DIR = PROJECT_DIR / "reports"
MODELS_DIR.mkdir(exist_ok=True)

# --- Settings (CONFIG) = the hyperparameters -----------------------------
# Every knob in one place, saved with the model so the run can be repeated.
CONFIG = {
    "hidden_size": 256,      # neurons in the hidden layer (bigger = can learn more, overfits easier)
    "dropout": 0.3,          # randomly switch off 30% of neurons while training (fights overfitting)
    "learning_rate": 1e-3,   # how big each weight update is (the usual starting point for Adam)
    "weight_decay": 1e-4,    # small penalty on big weights (L2 regularisation, also fights overfitting)
    "batch_size": 512,       # patients per weight update
    "max_epochs": 40,        # upper limit; early stopping usually ends sooner
    "patience": 5,           # stop after this many epochs without validation improvement
    "seed": 42,              # same random start every run = reproducible results
}
TARGET = "diseases"

# Same random numbers every run (weights' starting values, batch shuffling...)
torch.manual_seed(CONFIG["seed"])

# Where the maths runs. At work you'd usually have an NVIDIA GPU ("cuda").
# Our network is small, so the plain CPU is fast enough and the simplest choice.
device = torch.device("cpu")


def section(title):
    """Print a big header so the console output is easy to follow."""
    print("\n" + "=" * 70)
    print(f" {title}")
    print("=" * 70)


# =====================================================================
# 1. LOAD DATA
# =====================================================================
section("1. LOAD DATA")

# The two lists saved by data_prep.py are the "contract" with the model:
#   feature_columns -> which inputs, in which ORDER
#   disease_classes -> which outputs, in which ORDER
feature_columns = json.loads((ARTIFACTS_DIR / "feature_columns.json").read_text())
disease_classes = json.loads((ARTIFACTS_DIR / "disease_classes.json").read_text())

train = pd.read_parquet(PROCESSED_DIR / "train.parquet")
val = pd.read_parquet(PROCESSED_DIR / "val.parquet")
print(f"train: {len(train):,} rows | val: {len(val):,} rows")
print(f"inputs: {len(feature_columns)} symptoms | outputs: {len(disease_classes)} diseases")

# A neural network outputs NUMBERED scores (output 0, 1, 2, ...), so each
# disease name needs a number: "acne" -> 0, "acute bronchitis" -> 1, ...
# (This is "label encoding". It belongs here in training, not in data prep.)
disease_to_id = {name: i for i, name in enumerate(disease_classes)}


# =====================================================================
# 2. TENSORS + DATALOADERS  (PyTorch building blocks 1 and 2)
# =====================================================================
section("2. TENSORS + DATALOADERS")


def to_tensors(df):
    """DataFrame -> (X, y) tensors.  X: float numbers,  y: disease ids (whole numbers)."""
    X = torch.tensor(df[feature_columns].to_numpy(), dtype=torch.float32)
    y = torch.tensor(df[TARGET].map(disease_to_id).to_numpy(), dtype=torch.long)
    return X, y


X_train, y_train = to_tensors(train)
X_val, y_val = to_tensors(val)
print(f"X_train: shape {tuple(X_train.shape)}, type {X_train.dtype}")
print(f"y_train: shape {tuple(y_train.shape)}, type {y_train.dtype}, e.g. {y_train[:5].tolist()}")

# A DataLoader cuts the data into batches. shuffle=True gives a new random
# order every epoch, so the model doesn't learn anything from the row order.
train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=CONFIG["batch_size"], shuffle=True)
print(f"{len(train_loader)} batches of {CONFIG['batch_size']} patients per epoch")


# =====================================================================
# 3. THE MODEL  (PyTorch building block 3: nn.Module)
# =====================================================================
section("3. THE MODEL")


class DiseaseMLP(nn.Module):
    """327 symptoms -> 256 hidden neurons -> 483 disease scores."""

    def __init__(self, n_inputs, n_hidden, n_outputs, dropout):
        super().__init__()  # required first line: sets up PyTorch's machinery
        # nn.Sequential = "run these layers in this order"
        self.layers = nn.Sequential(
            nn.Linear(n_inputs, n_hidden),   # weights: every symptom -> every hidden neuron
            nn.ReLU(),                       # keep positives, zero out negatives (adds non-linearity)
            nn.Dropout(dropout),             # only active in training mode
            nn.Linear(n_hidden, n_outputs),  # every hidden neuron -> every disease
        )

    def forward(self, x):
        """How data flows through the model. Called when you write model(x)."""
        # Returns raw scores, called "logits". No softmax here: the loss
        # function below applies it itself (more numerically stable).
        return self.layers(x)


model = DiseaseMLP(len(feature_columns), CONFIG["hidden_size"], len(disease_classes),
                   CONFIG["dropout"]).to(device)
n_weights = sum(p.numel() for p in model.parameters())
print(model)
print(f"Learnable weights: {n_weights:,}")


# =====================================================================
# 4. LOSS + OPTIMIZER  (PyTorch building blocks 4 and 5)
# =====================================================================
# CrossEntropyLoss = softmax (scores -> probabilities) + log loss.
# It is small when the model gives the TRUE disease a high probability.
loss_fn = nn.CrossEntropyLoss()

# AdamW: the default optimizer at work. It adapts the step size for every
# weight on its own, and applies weight_decay correctly.
optimizer = torch.optim.AdamW(model.parameters(), lr=CONFIG["learning_rate"],
                              weight_decay=CONFIG["weight_decay"])


# =====================================================================
# 5. A FUNCTION TO SCORE THE MODEL (used on train AND validation)
# =====================================================================
@torch.no_grad()  # no learning here: skip gradient bookkeeping (faster, less memory)
def measure(X, y):
    """Loss, accuracy, top-5 accuracy and macro F1 on a whole dataset."""
    model.eval()                                # eval mode: dropout OFF
    scores = model(X.to(device))
    loss = loss_fn(scores, y.to(device)).item() # .item(): 1-number tensor -> Python float
    top5 = scores.topk(5, dim=1).indices.cpu()  # the 5 highest-scoring diseases per patient
    pred = top5[:, 0]                           # the #1 guess
    return {
        "loss": loss,
        "accuracy": (pred == y).float().mean().item(),
        "top5_accuracy": (top5 == y.unsqueeze(1)).any(dim=1).float().mean().item(),
        "macro_f1": f1_score(y.numpy(), pred.numpy(), average="macro"),
    }


# =====================================================================
# 6. THE TRAINING LOOP
# =====================================================================
section("6. TRAINING LOOP")
history = []                      # one row per epoch -> the charts
best_val_loss = float("inf")
best_weights, best_epoch = None, 0
epochs_without_improvement = 0
start = time.perf_counter()

print(f"{'epoch':>5} | {'train loss':>10} {'val loss':>9} | {'train acc':>9} {'val acc':>8} | "
      f"{'val top-5':>9} {'val F1':>7}")

for epoch in range(1, CONFIG["max_epochs"] + 1):

    # --- 6a. Learn: one pass over the training data, batch by batch -------
    model.train()                                # training mode: dropout ON
    for X_batch, y_batch in train_loader:
        X_batch, y_batch = X_batch.to(device), y_batch.to(device)

        scores = model(X_batch)                  # 1. predict
        loss = loss_fn(scores, y_batch)          # 2. measure how wrong
        optimizer.zero_grad()                    # 3. clear last batch's gradients
        loss.backward()                          # 4. backpropagation: gradient for every weight
        optimizer.step()                         # 5. update every weight a little

    # --- 6b. Measure: score BOTH sets the same way (dropout off) ----------
    train_scores = measure(X_train, y_train)
    val_scores = measure(X_val, y_val)
    history.append({"epoch": epoch,
                    **{f"train_{k}": v for k, v in train_scores.items()},
                    **{f"val_{k}": v for k, v in val_scores.items()}})

    print(f"{epoch:>5} | {train_scores['loss']:>10.4f} {val_scores['loss']:>9.4f} | "
          f"{train_scores['accuracy']:>9.2%} {val_scores['accuracy']:>8.2%} | "
          f"{val_scores['top5_accuracy']:>9.2%} {val_scores['macro_f1']:>7.4f}")

    # --- 6c. Early stopping: remember the best epoch, stop when stuck -------
    if val_scores["loss"] < best_val_loss:
        best_val_loss = val_scores["loss"]
        best_weights = copy.deepcopy(model.state_dict())  # a snapshot of every weight
        best_epoch = epoch
        epochs_without_improvement = 0
    else:
        epochs_without_improvement += 1
        if epochs_without_improvement >= CONFIG["patience"]:
            print(f"\nValidation loss hasn't improved for {CONFIG['patience']} epochs -> stopping.")
            break

train_minutes = (time.perf_counter() - start) / 60
history = pd.DataFrame(history)

# Go back to the best epoch's weights (the later epochs were overfitting)
model.load_state_dict(best_weights)
best = history.loc[history["epoch"] == best_epoch].iloc[0]
print(f"Best epoch: {best_epoch} (val loss {best_val_loss:.4f}). Trained for {train_minutes:.1f} min.")


# =====================================================================
# 7. CHARTS: train vs validation, epoch by epoch
# =====================================================================
section("7. CHARTS")
TRAIN_COLOR, VAL_COLOR, TEXT = "#257de0", "#f47230", "#191919"

fig, axes = plt.subplots(2, 2, figsize=(15, 10))
fig.suptitle("Training curves: train (blue) vs validation (orange)",
             fontsize=16, fontweight="bold", color=TEXT)

panels = [
    ("loss", "Loss (LOWER = better)  <- early stopping watches val loss", 1),
    ("accuracy", "Accuracy: #1 guess right (%)", 100),
    ("top5_accuracy", "Top-5 accuracy: right disease in the top 5 (%)", 100),
    ("macro_f1", "Macro F1: every disease counts equally (%)", 100),
]
for ax, (metric, title, factor) in zip(axes.flat, panels):
    ax.plot(history["epoch"], history[f"train_{metric}"] * factor, "o-", ms=4, lw=2,
            color=TRAIN_COLOR, label="train")
    ax.plot(history["epoch"], history[f"val_{metric}"] * factor, "o-", ms=4, lw=2,
            color=VAL_COLOR, label="validation")
    # The best epoch, and the epochs after it, where the model was overfitting
    ax.axvline(best_epoch, color="#666666", ls="--", lw=1.2)
    ax.axvspan(best_epoch, history["epoch"].max() + 0.5, color="#f47230", alpha=0.07)
    ax.text(best_epoch, ax.get_ylim()[1], f" best epoch {best_epoch}", va="top",
            fontsize=9.5, color="#666666")
    ax.set_title(title, loc="left", fontsize=12, color=TEXT)
    ax.set_xlabel("epoch")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)

fig.text(0.5, 0.005,
         "Shaded = after the best epoch.   Both curves bad = UNDERFITTING.   "
         "Train improving while validation gets worse = OVERFITTING.   Gap between curves = how much it memorises.",
         ha="center", fontsize=10.5, color="#666666")
fig.tight_layout(rect=(0, 0.025, 1, 1))
fig.savefig(FIGURES_DIR / "08_training_curves.png", dpi=150)
print("   saved figures/08_training_curves.png")


# =====================================================================
# 8. SAVE MODEL + METADATA + HISTORY
# =====================================================================
section("8. SAVE")

# state_dict = only the learned weights (the standard PyTorch way to save).
# To load it later: build DiseaseMLP with the same CONFIG, then load_state_dict().
torch.save(model.state_dict(), MODELS_DIR / "disease_mlp.pt")

metadata = {
    "model_version": datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S"),
    "model": "DiseaseMLP (PyTorch)",
    "config": CONFIG,
    "best_epoch": best_epoch,
    "epochs_run": int(history["epoch"].max()),
    "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    "torch_version": torch.__version__,
    "raw_data_sha256": json.loads((ARTIFACTS_DIR / "data_prep_metadata.json").read_text())["raw_file_sha256"],
    "validation_scores": {k: round(float(best[f"val_{k}"]), 4)
                          for k in ["loss", "accuracy", "top5_accuracy", "macro_f1"]},
    "feature_columns": feature_columns,   # input order the weights expect
    "disease_classes": disease_classes,   # output i = disease_classes[i]
}
(MODELS_DIR / "model_metadata.json").write_text(json.dumps(metadata, indent=2))
history.to_csv(ARTIFACTS_DIR / "training_history.csv", index=False)
print("   saved models/disease_mlp.pt")
print("   saved models/model_metadata.json")
print("   saved artifacts/training_history.csv")

pct = lambda v: f"{v:.2%}"
report = f"""# Training Report: PyTorch MLP

Created: {metadata['trained_at']}  |  Model version: `{metadata['model_version']}`

## Model
`{len(feature_columns)} symptoms -> {CONFIG['hidden_size']} ReLU neurons (dropout {CONFIG['dropout']}) -> {len(disease_classes)} diseases`
({n_weights:,} learnable weights)

## Settings
{pd.Series(CONFIG).rename("value").to_markdown()}

## Training curves
![training curves](../figures/08_training_curves.png)

Ran {metadata['epochs_run']} epochs in {train_minutes:.1f} min. Best epoch: **{best_epoch}** (lowest validation loss);
its weights are the ones saved.

| at best epoch | train | validation |
|---|---|---|
| loss | {best['train_loss']:.4f} | {best['val_loss']:.4f} |
| accuracy | {pct(best['train_accuracy'])} | {pct(best['val_accuracy'])} |
| top-5 accuracy | {pct(best['train_top5_accuracy'])} | {pct(best['val_top5_accuracy'])} |
| macro F1 | {best['train_macro_f1']:.4f} | {best['val_macro_f1']:.4f} |

Accuracy can't reach 100% even on train: about 9% of rows share their exact symptoms
with a different disease (see EDA), so ~91% is the ceiling.

## Every epoch
{history.round(4).to_markdown(index=False)}
"""
(REPORT_DIR / "training_report.md").write_text(report)
print("   saved reports/training_report.md")

section("DONE")
print(f"Best epoch {best_epoch}: val accuracy {best['val_accuracy']:.2%}, "
      f"top-5 {best['val_top5_accuracy']:.2%}, macro F1 {best['val_macro_f1']:.4f}")
