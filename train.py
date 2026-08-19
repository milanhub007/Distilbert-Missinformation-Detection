"""
train_model.py
==============
Misinformation Detection — XGBoost training script with MLflow tracking.

Steps:
    1. Pull training_features table from BigQuery
    2. Prepare features and target
    3. Train/test split
    4. Train XGBoost model
    5. Evaluate and log everything to MLflow
    6. Save model to MLflow registry
"""

# -----------------------------------------------
# IMPORTS
# -----------------------------------------------
import pandas as pd
from google.cloud import bigquery
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report,
    roc_auc_score,
    confusion_matrix,
    accuracy_score
)
import mlflow
import mlflow.xgboost

# -----------------------------------------------
# CONFIGURATION — update project ID if needed
# -----------------------------------------------
PROJECT_ID = "project-32ba058b-2121-4c49-b63"
DATASET_ID = "missinformation_raw"
TABLE_ID = "training_features"
EXPERIMENT = "misinformation_detection"

# -----------------------------------------------
# STEP 1 — MLFLOW SETUP
# -----------------------------------------------
print("=" * 60)
print("SETTING UP MLFLOW")
print("=" * 60)

# SQLite backend — recommended for local development
# Creates mlflow.db file in your project folder
mlflow.set_tracking_uri("sqlite:///mlflow.db")
print(f"Tracking URI: {mlflow.get_tracking_uri()}")

# Create experiment if it does not exist
if mlflow.get_experiment_by_name(EXPERIMENT) is None:
    mlflow.create_experiment(EXPERIMENT)
    print(f"Created experiment: {EXPERIMENT}")

mlflow.set_experiment(EXPERIMENT)
print(f"Using experiment:  {EXPERIMENT}")

# -----------------------------------------------
# STEP 2 — PULL DATA FROM BIGQUERY
# -----------------------------------------------
print("\n" + "=" * 60)
print("PULLING DATA FROM BIGQUERY")
print("=" * 60)

client = bigquery.Client()

query = f"""
    SELECT *
    FROM `{PROJECT_ID}.{DATASET_ID}.{TABLE_ID}`
"""

print(f"Query: {PROJECT_ID}.{DATASET_ID}.{TABLE_ID}")
df = client.query(query).to_dataframe()

print(f"Rows loaded:   {len(df)}")
print(f"Columns:       {list(df.columns)}")
print(f"\nLabel distribution:")
print(df["label"].value_counts())
print(f"\nNull values per column:")
print(df.isnull().sum())

# -----------------------------------------------
# STEP 3 — PREPARE FEATURES AND TARGET
# -----------------------------------------------
print("\n" + "=" * 60)
print("PREPARING FEATURES")
print("=" * 60)

feature_cols = [
    "title_word_count",
    "title_char_length",
    "title_caps_ratio",
    "title_exclamations",
    "title_questions",
    "title_quotes",
    "content_word_count",
    "content_char_length",
    "content_exclamations",
    "content_questions",
    "has_conspiracy_language",
    "has_absolute_language",
    "cites_research",
    "health_topic",
    "climate_topic",
    "has_urgency_language",
    "has_us_vs_them",
    "has_vague_sourcing",
    "cites_credible_source"
]

# Verify all feature columns exist in table
missing_cols = [col for col in feature_cols if col not in df.columns]
if missing_cols:
    print(f"WARNING — missing columns: {missing_cols}")
    feature_cols = [col for col in feature_cols if col in df.columns]
    print(f"Continuing with {len(feature_cols)} available features")

X = df[feature_cols].fillna(0)
y = df["label"]

print(f"Feature matrix shape: {X.shape}")
print(f"Features used:        {len(feature_cols)}")

# -----------------------------------------------
# STEP 4 — TRAIN TEST SPLIT
# -----------------------------------------------
print("\n" + "=" * 60)
print("SPLITTING DATA")
print("=" * 60)

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print(f"Training rows: {len(X_train)}")
print(f"Test rows:     {len(X_test)}")
print(f"\nTrain label distribution:\n{y_train.value_counts()}")
print(f"\nTest label distribution:\n{y_test.value_counts()}")

# Class weight to handle slight imbalance
scale_pos_weight = len(y_train[y_train == 0]) / len(y_train[y_train == 1])
print(f"\nscale_pos_weight: {scale_pos_weight:.4f}")

# -----------------------------------------------
# STEP 5 — TRAIN MODEL WITH MLFLOW TRACKING
# -----------------------------------------------
print("\n" + "=" * 60)
print("TRAINING MODEL")
print("=" * 60)

params = {
    "n_estimators": 100,
    "max_depth": 6,
    "learning_rate": 0.1,
    "scale_pos_weight": round(scale_pos_weight, 4),
    "random_state": 42,
    "eval_metric": "logloss",
    "verbosity": 0
}

with mlflow.start_run(run_name="xgboost_baseline") as run:
    print(f"MLflow run ID: {run.info.run_id}")

    # --- Train ---
    model = XGBClassifier(**params)
    model.fit(X_train, y_train)
    print("Model trained")

    # --- Predict ---
    preds = model.predict(X_test)
    probs = model.predict_proba(X_test)[:, 1]

    # --- Metrics ---
    auc = roc_auc_score(y_test, probs)
    accuracy = accuracy_score(y_test, preds)
    report = classification_report(
        y_test, preds,
        target_names=["Real", "Fake"],
        output_dict=True
    )
    cm = confusion_matrix(y_test, preds)

    # --- Log params ---
    for key, value in params.items():
        mlflow.log_param(key, value)
    mlflow.log_param("n_features", len(feature_cols))
    mlflow.log_param("training_rows", len(X_train))
    mlflow.log_param("test_rows", len(X_test))
    print("Params logged")

    # --- Log metrics ---
    mlflow.log_metric("auc", round(auc, 4))
    mlflow.log_metric("accuracy", round(accuracy, 4))
    mlflow.log_metric("precision_real", round(report["Real"]["precision"], 4))
    mlflow.log_metric("recall_real", round(report["Real"]["recall"], 4))
    mlflow.log_metric("f1_real", round(report["Real"]["f1-score"], 4))
    mlflow.log_metric("precision_fake", round(report["Fake"]["precision"], 4))
    mlflow.log_metric("recall_fake", round(report["Fake"]["recall"], 4))
    mlflow.log_metric("f1_fake", round(report["Fake"]["f1-score"], 4))
    print("Metrics logged")

    # --- Log feature importance as artifact ---
    importance_df = pd.DataFrame({
        "feature": feature_cols,
        "importance": model.feature_importances_
    }).sort_values("importance", ascending=False)

    importance_path = "feature_importance.csv"
    importance_df.to_csv(importance_path, index=False)
    mlflow.log_artifact(importance_path)
    print("Feature importance artifact logged")

    # --- Log model ---
    mlflow.xgboost.log_model(
        model,
        "model",
        registered_model_name="misinformation_xgboost"
    )
    print("Model logged to registry")

    # -----------------------------------------------
    # STEP 6 — PRINT RESULTS
    # -----------------------------------------------
    print("\n" + "=" * 60)
    print("RESULTS")
    print("=" * 60)

    print(f"\nAUC Score:  {auc:.4f}")
    print(f"Accuracy:   {accuracy:.4f}")

    print(f"\nClassification Report:")
    print(classification_report(
        y_test, preds,
        target_names=["Real", "Fake"]
    ))

    print(f"Confusion Matrix:")
    print(f"  True Real  → predicted Real:  {cm[0][0]}")
    print(f"  True Real  → predicted Fake:  {cm[0][1]}  (false positives)")
    print(f"  True Fake  → predicted Real:  {cm[1][0]}  (false negatives)")
    print(f"  True Fake  → predicted Fake:  {cm[1][1]}")

    print(f"\nTop 10 Most Important Features:")
    print(importance_df.head(10).to_string(index=False))

    print(f"\nMLflow Run ID: {run.info.run_id}")

# -----------------------------------------------
# DONE
# -----------------------------------------------
print("\n" + "=" * 60)
print("TRAINING COMPLETE")
print("=" * 60)
print("To view results in MLflow UI run:")
print("  mlflow ui --backend-store-uri sqlite:///mlflow.db")
print("Then open: http://localhost:5000")
