"""
train_embeddings.py
===================
Misinformation Detection — Approach 1: sentence embeddings + XGBoost.

What this does:
    1. Pull raw title + content text from BigQuery training_data
    2. Generate 384-dim sentence embeddings (all-MiniLM-L6-v2)
    3. Cache embeddings to disk (.npy) so you never recompute
    4. Train XGBoost on the embeddings
    5. Log the run to the SAME MLflow experiment as your SQL baseline

Compare this run against your XGBoost-on-SQL-features run (AUC 0.9517)
inside the MLflow UI to see whether embeddings actually help.
"""

import os
import numpy as np
from google.cloud import bigquery
from sentence_transformers import SentenceTransformer
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report,
    roc_auc_score,
    confusion_matrix,
    accuracy_score,
)
import mlflow
import mlflow.xgboost

PROJECT_ID = "project-32ba058b-2121-4c49-b63"
DATASET_ID = "missinformation_raw"
TABLE_ID = "training_data"
EXPERIMENT = "misinformation_detection"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
EMBEDDINGS_CACHE = "embeddings_cache.npy"
LABELS_CACHE = "labels_cache.npy"
MAX_CHARS = 512

# STEP 1 - MLFLOW SETUP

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

# -----------------------------------------------
# STEP 2 — GENERATE OR LOAD EMBEDDINGS
# -----------------------------------------------
print("\n" + "=" * 60)
print("EMBEDDINGS")
print("=" * 60)

# If we already generated embeddings before, load them from disk.
# This means you only pay the slow embedding cost ONCE.
if os.path.exists(EMBEDDINGS_CACHE) and os.path.exists(LABELS_CACHE):
    print(f"Found cached embeddings — loading from {EMBEDDINGS_CACHE}")
    X = np.load(EMBEDDINGS_CACHE)
    y = np.load(LABELS_CACHE)
    print(f"Loaded embeddings shape: {X.shape}")

else:
    print("No cache found — generating embeddings from scratch.")

    # Pull raw text from BigQuery
    print("\nPulling text from BigQuery...")
    client = bigquery.Client()
    query = f"""
            SELECT title, content, label
            FROM `{PROJECT_ID}.{DATASET_ID}.{TABLE_ID}`
            WHERE title IS NOT NULL AND content IS NOT NULL
        """
    df = client.query(query).to_dataframe()
    print(f"Rows loaded: {len(df)}")

    # Combine title + content into one string, truncate for speed
    print("Combining title + content...")
    texts = (
            df["title"].astype(str) + ". " + df["content"].astype(str)
    ).str.slice(0, MAX_CHARS).tolist()

    y = df["label"].astype(int).values

    # Load the embedding model
    # NOTE: first run downloads the model (~80MB). Requires internet.
    print(f"\nLoading embedding model: {EMBEDDING_MODEL}")
    print("(First run downloads ~80MB — needs internet connection)")
    model = SentenceTransformer(EMBEDDING_MODEL)

    # Generate embeddings — THIS IS THE SLOW STEP
    # show_progress_bar prints a live progress bar so you can watch it
    print(f"\nGenerating embeddings for {len(texts)} articles...")
    print("This is the slow part. A progress bar will appear below.")
    print("Runtime depends heavily on your CPU — could be 15 min to an hour.\n")

    X = model.encode(
        texts,
        show_progress_bar=True,
        batch_size=32,
        convert_to_numpy=True,
    )

    # Cache to disk so we never recompute
    np.save(EMBEDDINGS_CACHE, X)
    np.save(LABELS_CACHE, y)
    print(f"\nEmbeddings saved to {EMBEDDINGS_CACHE}")
    print(f"Embeddings shape: {X.shape}")

# -----------------------------------------------
# STEP 3 — TRAIN TEST SPLIT
# -----------------------------------------------
print("\n" + "=" * 60)
print("SPLITTING DATA")
print("=" * 60)

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y,
)

print(f"Training rows: {len(X_train)}")
print(f"Test rows:     {len(X_test)}")

# Class weight for the slight imbalance (same approach as your SQL model)
n_real = int((y_train == 0).sum())
n_fake = int((y_train == 1).sum())
scale_pos_weight = n_real / n_fake
print(f"scale_pos_weight: {scale_pos_weight:.4f}")

# -----------------------------------------------
# STEP 4 — TRAIN WITH MLFLOW TRACKING
# -----------------------------------------------
print("\n" + "=" * 60)
print("TRAINING XGBOOST ON EMBEDDINGS")
print("=" * 60)

params = {
    "n_estimators": 200,
    "max_depth": 6,
    "learning_rate": 0.1,
    "scale_pos_weight": round(scale_pos_weight, 4),
    "random_state": 42,
    "eval_metric": "logloss",
    "verbosity": 0,
}

with mlflow.start_run(run_name="xgboost_embeddings") as run:
    print(f"MLflow run ID: {run.info.run_id}")

    model = XGBClassifier(**params)
    model.fit(X_train, y_train)
    print("Model trained")

    preds = model.predict(X_test)
    probs = model.predict_proba(X_test)[:, 1]

    auc = roc_auc_score(y_test, probs)
    accuracy = accuracy_score(y_test, preds)
    report = classification_report(
        y_test, preds, target_names=["Real", "Fake"], output_dict=True
    )
    cm = confusion_matrix(y_test, preds)

    # Log params
    for key, value in params.items():
        mlflow.log_param(key, value)
    mlflow.log_param("feature_type", "sentence_embeddings")
    mlflow.log_param("embedding_model", EMBEDDING_MODEL)
    mlflow.log_param("embedding_dims", X.shape[1])
    mlflow.log_param("training_rows", len(X_train))
    mlflow.log_param("test_rows", len(X_test))
    print("Params logged")

    # Log metrics
    mlflow.log_metric("auc", round(auc, 4))
    mlflow.log_metric("accuracy", round(accuracy, 4))
    mlflow.log_metric("precision_real", round(report["Real"]["precision"], 4))
    mlflow.log_metric("recall_real", round(report["Real"]["recall"], 4))
    mlflow.log_metric("f1_real", round(report["Real"]["f1-score"], 4))
    mlflow.log_metric("precision_fake", round(report["Fake"]["precision"], 4))
    mlflow.log_metric("recall_fake", round(report["Fake"]["recall"], 4))
    mlflow.log_metric("f1_fake", round(report["Fake"]["f1-score"], 4))
    print("Metrics logged")

    mlflow.xgboost.log_model(
        model, "model", registered_model_name="misinformation_embeddings"
    )
    print("Model logged to registry")

    # -----------------------------------------------
    # RESULTS
    # -----------------------------------------------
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
print("Compare against your SQL-feature baseline in MLflow:")
print("  mlflow ui --backend-store-uri sqlite:///mlflow.db")
print("Look at the two runs side by side:")
print("  xgboost_baseline    (SQL features, AUC ~0.9517)")
print("  xgboost_embeddings  (this run)")



