"""
app.py
======
FastAPI service that reads your unlabelled NewsAPI articles FROM BigQuery,
scores them with your trained DistilBERT model, and returns predictions.

Run locally:
    uvicorn app:app --reload --port 8000

Then open the interactive docs in a browser:
    http://localhost:8000/docs

Endpoints:
    GET  /health              -> is the service up?
    GET  /predict/latest      -> pull N articles from BigQuery, score, return
    POST /predict             -> score ONE article you send in the body

DESIGN NOTE (important, honest):
    An HTTP request should return quickly. Scoring a FEW HUNDRED articles
    synchronously inside one request is fine; scoring your ENTIRE 60k+ table
    inside a single request is NOT -- the request will hang or time out.
    That is what the batch script (predict_newsapi.py) is for. So this
    endpoint takes a `limit` and caps it. Rule of thumb:
        - "score the latest handful, on demand"  -> this API
        - "score the whole table on a schedule"  -> batch script
"""

import numpy as np
from fastapi import FastAPI, Query, HTTPException
from pydantic import BaseModel

import torch
from transformers import (
    DistilBertTokenizerFast,
    DistilBertForSequenceClassification,
)
from google.cloud import bigquery

# -----------------------------------------------
# CONFIG  -- edit table/column names to match your data
# -----------------------------------------------
PROJECT_ID = "project-32ba058b-2121-4c49-b63"
SOURCE_TABLE = f"{PROJECT_ID}.missinformation_raw.news_clean"
DEST_TABLE = f"{PROJECT_ID}.missinformation_raw.news_predictions"

MODEL_DIR = "./distilbert-misinformation"
MAX_TOKENS = 256
BATCH_SIZE = 32
MAX_LIMIT = 200          # hard cap so a request can't score the whole table
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

app = FastAPI(title="Misinformation Detector (BigQuery)", version="1.0")

# -----------------------------------------------
# LOAD ONCE AT STARTUP  (model + BigQuery client)
# -----------------------------------------------
tokenizer = DistilBertTokenizerFast.from_pretrained(MODEL_DIR)
model = DistilBertForSequenceClassification.from_pretrained(MODEL_DIR).to(DEVICE)
model.eval()
bq = bigquery.Client()


# -----------------------------------------------
# SHARED SCORING HELPER  (used by both endpoints)
# -----------------------------------------------
def score_texts(texts):
    """Return an array of fake-probabilities for a list of article strings."""
    probs_out = np.zeros(len(texts))
    with torch.no_grad():
        for i in range(0, len(texts), BATCH_SIZE):
            batch = texts[i:i + BATCH_SIZE]
            enc = tokenizer(
                batch, truncation=True, padding=True,
                max_length=MAX_TOKENS, return_tensors="pt",
            ).to(DEVICE)
            logits = model(**enc).logits
            p = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
            probs_out[i:i + len(batch)] = p
    return probs_out


# -----------------------------------------------
# SCHEMAS
# -----------------------------------------------
class Article(BaseModel):
    title: str
    content: str


# -----------------------------------------------
# HEALTH CHECK
# -----------------------------------------------
@app.get("/health")
def health():
    return {"status": "ok", "device": DEVICE}


# -----------------------------------------------
# MAIN ENDPOINT -- pull from BigQuery, score, return
# -----------------------------------------------
@app.get("/predict/latest")
def predict_latest(
    limit: int = Query(20, ge=1, le=MAX_LIMIT,
                       description="How many articles to pull and score"),
    write_back: bool = Query(False,
                             description="Also append predictions to BigQuery"),
):
    # 1. Pull the latest N unlabelled articles from BigQuery.
    #    Adjust column names (url, title, content, published_at) to your table.
    #    ORDER BY a timestamp gets the newest; drop it if you have no such column.
    query = f"""
        SELECT url, title, content
        FROM `{SOURCE_TABLE}`
        WHERE title IS NOT NULL AND content IS NOT NULL
        ORDER BY published_at DESC
        LIMIT {limit}
    """
    df = bq.query(query).to_dataframe()

    if len(df) == 0:
        raise HTTPException(status_code=404, detail="No articles found in BigQuery.")

    # 2. Score them.
    texts = (df["title"].astype(str) + ". " + df["content"].astype(str)).tolist()
    fake_probs = score_texts(texts)

    # 3. Build the response.
    predictions = []
    for url, title, p in zip(df["url"], df["title"], fake_probs):
        predictions.append({
            "url": url,
            "title": title,
            "predicted_label": "fake" if p >= 0.5 else "real",
            "fake_probability": round(float(p), 4),
            "confidence": round(float(abs(p - 0.5) * 2), 4),
        })

    # 4. Optionally write predictions back to BigQuery.
    if write_back:
        import pandas as pd
        out = pd.DataFrame(predictions)
        out["scored_at"] = pd.Timestamp.utcnow()
        job = bq.load_table_from_dataframe(
            out, DEST_TABLE,
            job_config=bigquery.LoadJobConfig(write_disposition="WRITE_APPEND"),
        )
        job.result()

    n_fake = sum(1 for x in predictions if x["predicted_label"] == "fake")
    return {
        "scored": len(predictions),
        "predicted_fake": n_fake,
        "predicted_real": len(predictions) - n_fake,
        "written_to_bigquery": write_back,
        "predictions": predictions,
    }


# -----------------------------------------------
# BONUS ENDPOINT -- score one article sent directly
# -----------------------------------------------
@app.post("/predict")
def predict_one(article: Article):
    text = article.title + ". " + article.content
    p = float(score_texts([text])[0])
    return {
        "predicted_label": "fake" if p >= 0.5 else "real",
        "fake_probability": round(p, 4),
        "confidence": round(abs(p - 0.5) * 2, 4),
    }