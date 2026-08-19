"""
train_distilbert.py
===================
Misinformation Detection — Approach 2: fine-tuned DistilBERT.

How this DIFFERS from train_embeddings.py:
    - Embeddings approach: frozen model -> vectors -> XGBoost is the classifier.
    - This approach:        DistilBERT itself IS the classifier. No XGBoost.
      Raw text goes in, a fake probability comes out, and the model's
      weights are trained on your labels.

What this does:
    1. Pull raw title + content text from BigQuery training_data
    2. Tokenise with the DistilBERT tokenizer (WordPiece)
    3. Build a PyTorch Dataset that serves batches
    4. Fine-tune DistilBertForSequenceClassification
    5. Log the run to the SAME MLflow experiment as your other two runs

Compare this run against:
    xgboost_baseline    (SQL features,        AUC ~0.9517)
    xgboost_embeddings  (sentence embeddings)
    distilbert          (this run)

IMPORTANT — COMPUTE:
    Fine-tuning a transformer on CPU is painfully slow (hours for a
    few thousand rows). If you have no GPU locally, run this on Google
    Colab with a free GPU runtime. The script auto-detects CUDA and
    uses it if present. On CPU it will still run, just slowly — drop
    EPOCHS to 1 and use a small subset to prove the pipeline first.
"""

import os
import numpy as np
from google.cloud import bigquery

import torch
from torch.utils.data import Dataset

from transformers import (
    DistilBertTokenizerFast,
    DistilBertForSequenceClassification,
    Trainer,
    TrainingArguments,
)

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report,
    roc_auc_score,
    confusion_matrix,
    accuracy_score,
)

import mlflow

# -----------------------------------------------
# CONFIG  (mirrors train_embeddings.py)
# -----------------------------------------------
PROJECT_ID = "project-32ba058b-2121-4c49-b63"
DATASET_ID = "missinformation_raw"
TABLE_ID = "training_data"
EXPERIMENT = "misinformation_detection"

MODEL_NAME = "distilbert-base-uncased"
MAX_TOKENS = 256          # DistilBERT handles up to 512; 256 is plenty for news
EPOCHS = 3
BATCH_SIZE = 16
LEARNING_RATE = 2e-5
FREEZE_BASE = False       # False = full fine-tune (best accuracy, slower)
                          # True  = train only the head (fast, weaker)
OUTPUT_DIR = "./distilbert-misinformation"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# -----------------------------------------------
# STEP 1 — MLFLOW SETUP
# -----------------------------------------------
print("=" * 60)
print("SETTING UP MLFLOW")
print("=" * 60)

mlflow.set_tracking_uri("sqlite:///mlflow.db")
print(f"Tracking URI: {mlflow.get_tracking_uri()}")

if mlflow.get_experiment_by_name(EXPERIMENT) is None:
    mlflow.create_experiment(EXPERIMENT)
    print(f"Created experiment: {EXPERIMENT}")

mlflow.set_experiment(EXPERIMENT)
print(f"Using experiment:  {EXPERIMENT}")
print(f"Device:            {DEVICE}")

if DEVICE == "cpu":
    print("\n  WARNING: no GPU detected. Fine-tuning will be slow.")
    print("  For a first test, set EPOCHS=1 and subset the data.\n")

# -----------------------------------------------
# STEP 2 — PULL TEXT FROM BIGQUERY
# -----------------------------------------------
print("\n" + "=" * 60)
print("PULLING TEXT FROM BIGQUERY")
print("=" * 60)

client = bigquery.Client()
query = f"""
        SELECT title, content, label
        FROM `{PROJECT_ID}.{DATASET_ID}.{TABLE_ID}`
        WHERE title IS NOT NULL AND content IS NOT NULL
    """
df = client.query(query).to_dataframe()
print(f"Rows loaded: {len(df)}")

# Combine title + content. Note: we do NOT truncate by characters here —
# the tokenizer handles truncation by TOKENS below, which is what you want.
texts = (df["title"].astype(str) + ". " + df["content"].astype(str)).tolist()
labels = df["label"].astype(int).values

# -----------------------------------------------
# STEP 3 — TRAIN / TEST SPLIT  (split BEFORE tokenising)
# -----------------------------------------------
print("\n" + "=" * 60)
print("SPLITTING DATA")
print("=" * 60)

train_texts, test_texts, y_train, y_test = train_test_split(
    texts, labels,
    test_size=0.2,
    random_state=42,
    stratify=labels,
)
print(f"Training rows: {len(train_texts)}")
print(f"Test rows:     {len(test_texts)}")

# -----------------------------------------------
# STEP 4 — TOKENISE
# -----------------------------------------------
print("\n" + "=" * 60)
print("TOKENISING")
print("=" * 60)

tokenizer = DistilBertTokenizerFast.from_pretrained(MODEL_NAME)

train_enc = tokenizer(
    train_texts, truncation=True, padding=True, max_length=MAX_TOKENS
)
test_enc = tokenizer(
    test_texts, truncation=True, padding=True, max_length=MAX_TOKENS
)
print(f"Tokenised. max_length={MAX_TOKENS} tokens")


class NewsDataset(Dataset):
    """Serves tokenised batches to the Trainer."""

    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        item = {k: torch.tensor(v[idx]) for k, v in self.encodings.items()}
        item["labels"] = torch.tensor(int(self.labels[idx]))
        return item


train_ds = NewsDataset(train_enc, y_train)
test_ds = NewsDataset(test_enc, y_test)

# -----------------------------------------------
# STEP 5 — LOAD MODEL
# -----------------------------------------------
print("\n" + "=" * 60)
print("LOADING MODEL")
print("=" * 60)

model = DistilBertForSequenceClassification.from_pretrained(
    MODEL_NAME, num_labels=2   # 0 = real, 1 = fake
)

if FREEZE_BASE:
    for param in model.distilbert.parameters():
        param.requires_grad = False
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Base frozen. Trainable params: {trainable:,} (head only)")
else:
    total = sum(p.numel() for p in model.parameters())
    print(f"Full fine-tune. Trainable params: {total:,}")

model.to(DEVICE)

# -----------------------------------------------
# STEP 6 — TRAIN WITH MLFLOW TRACKING
# -----------------------------------------------
print("\n" + "=" * 60)
print("FINE-TUNING DISTILBERT")
print("=" * 60)

training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    num_train_epochs=EPOCHS,
    per_device_train_batch_size=BATCH_SIZE,
    per_device_eval_batch_size=BATCH_SIZE,
    learning_rate=LEARNING_RATE,
    weight_decay=0.01,
    logging_steps=50,
    report_to="none",   # we log to MLflow manually below for full control
    seed=42,
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_ds,
)

with mlflow.start_run(run_name="distilbert") as run:
    print(f"MLflow run ID: {run.info.run_id}")

    trainer.train()
    print("Model fine-tuned")

    # -------------------------------------------
    # PREDICT ON TEST SET
    # -------------------------------------------
    raw = trainer.predict(test_ds)
    logits = raw.predictions
    # softmax -> probability of the "fake" class (index 1)
    probs = torch.softmax(torch.tensor(logits), dim=1).numpy()[:, 1]
    preds = logits.argmax(axis=1)

    auc = roc_auc_score(y_test, probs)
    accuracy = accuracy_score(y_test, preds)
    report = classification_report(
        y_test, preds, target_names=["Real", "Fake"], output_dict=True
    )
    cm = confusion_matrix(y_test, preds)

    # -------------------------------------------
    # LOG PARAMS + METRICS  (same keys as your other runs)
    # -------------------------------------------
    mlflow.log_param("feature_type", "distilbert_finetune")
    mlflow.log_param("model_name", MODEL_NAME)
    mlflow.log_param("max_tokens", MAX_TOKENS)
    mlflow.log_param("epochs", EPOCHS)
    mlflow.log_param("batch_size", BATCH_SIZE)
    mlflow.log_param("learning_rate", LEARNING_RATE)
    mlflow.log_param("freeze_base", FREEZE_BASE)
    mlflow.log_param("training_rows", len(train_texts))
    mlflow.log_param("test_rows", len(test_texts))
    print("Params logged")

    mlflow.log_metric("auc", round(auc, 4))
    mlflow.log_metric("accuracy", round(accuracy, 4))
    mlflow.log_metric("precision_real", round(report["Real"]["precision"], 4))
    mlflow.log_metric("recall_real", round(report["Real"]["recall"], 4))
    mlflow.log_metric("f1_real", round(report["Real"]["f1-score"], 4))
    mlflow.log_metric("precision_fake", round(report["Fake"]["precision"], 4))
    mlflow.log_metric("recall_fake", round(report["Fake"]["recall"], 4))
    mlflow.log_metric("f1_fake", round(report["Fake"]["f1-score"], 4))
    print("Metrics logged")

    # Save the fine-tuned model + tokenizer for Stage E (FastAPI) deployment
    trainer.save_model(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    mlflow.log_artifacts(OUTPUT_DIR, artifact_path="model")
    print(f"Model + tokenizer saved to {OUTPUT_DIR} and logged to MLflow")

    # -------------------------------------------
    # RESULTS
    # -------------------------------------------
    print("\n" + "=" * 60)
    print("RESULTS")
    print("=" * 60)
    print(f"\nAUC Score:  {auc:.4f}")
    print(f"Accuracy:   {accuracy:.4f}")
    print(f"\nClassification Report:")
    print(classification_report(y_test, preds, target_names=["Real", "Fake"]))
    print(f"Confusion Matrix:")
    print(f"  True Real  -> predicted Real:  {cm[0][0]}")
    print(f"  True Real  -> predicted Fake:  {cm[0][1]}  (false positives)")
    print(f"  True Fake  -> predicted Real:  {cm[1][0]}  (false negatives)")
    print(f"  True Fake  -> predicted Fake:  {cm[1][1]}")

# -----------------------------------------------
# DONE
# -----------------------------------------------
print("\n" + "=" * 60)
print("DONE")
print("=" * 60)
print("Compare all three runs in MLflow:")
print("  mlflow ui --backend-store-uri sqlite:///mlflow.db")
print("  xgboost_baseline    (SQL features, AUC ~0.9517)")
print("  xgboost_embeddings  (sentence embeddings)")
print("  distilbert          (this run)")