# Real-Time Misinformation Detection Pipeline

An end-to-end ML system that ingests live news articles, classifies them as real or fake using a fine-tuned DistilBERT model, and surfaces the predictions through a containerised REST API and a live dashboard.

Built as a full-stack ML engineering project covering streaming ingestion, cloud data warehousing, transformer fine-tuning, containerised deployment, and a monitoring interface.

---

## Architecture

```
   NewsAPI ──▶  producer.py  ──▶  Kafka  ──▶  consumer.py  ──▶  GCS  ──▶  BigQuery
                                news-articles                partitioned    news_clean
                                                                 JSON        (unlabelled)
                                                                                  │
   Kaggle labelled datasets ──▶  train_distilbert.py  ──▶  distilbert-misinformation/ │
                               (PyTorch, local GPU)          saved model          │
                                                                   │              │
                                                 COPY into image   │              │
                                                                   ▼              ▼
                                                      ┌─────────────────────────────┐
                                                      │  Docker: misinfo-api        │
                                                      │  FastAPI + Uvicorn          │
                                                      │  model loaded once at boot  │
                                                      │                             │
                                                      │  GET  /health               │
                                                      │  GET  /predict/latest       │
                                                      │  POST /predict              │
                                                      └─────────────────────────────┘
                                                                   │
                                                              JSON response
                                                                   │
                                                                   ▼
                                                      ┌─────────────────────────────┐
                                                      │  dashboard.py (Streamlit)   │
                                                      │  metrics · charts · table   │
                                                      └─────────────────────────────┘
```

---

## Tech stack

| Layer | Tools |
|---|---|
| Ingestion | NewsAPI, Apache Kafka (Docker) |
| Storage | Google Cloud Storage, BigQuery |
| Modelling | PyTorch, Hugging Face Transformers (DistilBERT) |
| Serving | FastAPI, Uvicorn, Docker |
| Dashboard | Streamlit, Altair |
| Language | Python 3 |

---

## Repository structure

```
.
├── producer.py                  # NewsAPI → Kafka
├── consumer.py                  # Kafka → GCS (date-partitioned JSON)
├── load_to_bigquery.py          # GCS → BigQuery
├── train.py                     # XGBoost on SQL features (exploratory)
├── train_embeddings.py          # XGBoost on sentence embeddings (exploratory)
├── train_distilbert.py          # fine-tuning (chosen approach)
├── distilbert-misinformation/   # saved model + tokenizer (training output, gitignored)
├── app.py                       # FastAPI service
├── dashboard.py                 # Streamlit dashboard
├── Dockerfile
├── docker-compose.yaml          # local Kafka broker + Kafka UI
├── .dockerignore
├── .env.example
└── requirements.txt
```

---

## Pipeline

### 1. Ingestion

`producer.py` polls NewsAPI and publishes articles to the Kafka topic `news-articles`. Kafka runs locally in Docker.

`consumer.py` reads from the topic and writes each article as JSON into GCS under a date-partitioned path:

```
raw/news/year=YYYY/month=MM/day=DD/<id>.json
```

`load_to_bigquery.py` loads a day's worth of GCS JSON into BigQuery. This is the **unlabelled** live stream — it is inference data, not training data.

### 2. Training

Three approaches were tried against the same train/test split (48,920 train rows / 12,230 test rows) and logged to the same MLflow experiment (`misinformation_detection`) for a like-for-like comparison:

1. **XGBoost on hand-engineered SQL features** (`train.py`) — title/content length, punctuation ratios, and lexical flags (conspiracy language, urgency language, absolute language, sourcing quality) computed upstream in SQL.
2. **XGBoost on sentence embeddings** (`train_embeddings.py`) — 384-dim `all-MiniLM-L6-v2` embeddings of the title + content, cached to `.npy` files so they're only computed once.
3. **Fine-tuned DistilBERT** (`train_distilbert.py`) — the model itself is the classifier; raw title + content text goes in, a fake probability comes out. No hand-engineered features, no separate embedding step.

DistilBERT won on every tracked metric (see [Model comparison](#model-comparison) below). All three scripts are kept in this repo to show the comparison, but only `train_distilbert.py`'s output (`distilbert-misinformation/`) feeds the serving layer — `train.py` and `train_embeddings.py` are exploratory and not wired into `app.py`.

`train_distilbert.py` fine-tunes DistilBERT for binary classification on labelled Kaggle fake-news data. DistilBERT has 6 transformer layers and is roughly 40% smaller than BERT-base while retaining most of its language understanding — fine-tuning inherits that pretrained understanding and only teaches it what "fake" and "real" look like for this dataset.

The trained model and tokenizer are written to `distilbert-misinformation/`.

### 3. Serving

`app.py` is a FastAPI service. The model is loaded **once at module level on startup**, not per request — this is the single most important detail in the file. Moving it inside the endpoint would add a multi-second model load to every call.

| Endpoint | Purpose |
|---|---|
| `GET /health` | Liveness check |
| `GET /predict/latest?limit=N` | Pull N articles from BigQuery, score them, return predictions |
| `POST /predict` | Score a single article sent in the request body |

Response per article:

```json
{
  "url": "...",
  "title": "...",
  "predicted_label": "fake",
  "fake_probability": 0.9412,
  "confidence": 0.8824
}
```

`confidence` is defined as `abs(p - 0.5) * 2` — distance from the decision boundary, scaled to 0–1. A reasonable convention, but **not a calibrated probability**.

`/predict/latest` is capped by `limit`. Scoring an entire 60k-row table synchronously inside one HTTP request would hang or time out.

### 4. Dashboard

`dashboard.py` is a Streamlit app that calls the FastAPI service live and renders whatever it returns: headline metrics (total scored, fake/real counts, fake share), the fake-probability distribution, and a filterable table with the highest-confidence flagged articles surfaced first.

**Predictions flow API → Streamlit directly.** Nothing is persisted — results exist in the response and in the browser session, and re-running rescores fresh. The dashboard therefore requires `app.py` to be running: Streamlit is the interface, FastAPI is the engine.

---

## Running it

### Prerequisites

- Python 3.10+
- Docker Desktop
- A GCP project with BigQuery and GCS enabled, with local credentials available (`gcloud auth application-default login`, or a service-account key mounted via `GOOGLE_APPLICATION_CREDENTIALS`)
- A [NewsAPI](https://newsapi.org/) key

### Configuration

```bash
pip install -r requirements.txt
cp .env.example .env   # fill in NEWS_API_KEY
```

Set these in `app.py`, `load_to_bigquery.py`, `train_distilbert.py`, and `dashboard.py` to match your own project:

```python
PROJECT_ID = "<your-gcp-project-id>"
DATASET    = "<your-bigquery-dataset>"
API_URL    = "http://localhost:8000"
```

### Run the ingestion pipeline

```bash
docker-compose up -d          # starts Kafka + Kafka UI (http://localhost:8080)
python producer.py            # fetches news, publishes to Kafka
python consumer.py            # consumes from Kafka, writes to GCS
python load_to_bigquery.py    # loads today's GCS files into BigQuery
```

### Run the API locally

```bash
uvicorn app:app --reload --port 8000
```

Interactive docs: `http://localhost:8000/docs` — expand `GET /predict/latest`, click "Try it out", then "Execute" to see raw predictions.

### Run the API in Docker

```bash
docker build -t misinfo-api .
docker run -p 8000:8000 misinfo-api
```

The first build is slow — `torch` is a large download, and the trained model folder is copied in alongside it. Subsequent builds reuse the cached dependency layer. The resulting image is several GB; that is normal for an ML container, not a misconfiguration.

Two build requirements:

- `distilbert-misinformation/` must sit next to the Dockerfile, since the Dockerfile copies it into the image.
- `.dockerignore` must live in the same folder as the Dockerfile (Docker only reads it from the build context root) and should exclude the venv, caches, and any credential files.

The container runs **CPU inference**. GPU-in-Docker would need the NVIDIA Container Toolkit and a CUDA base image — unnecessary for single-article latency, which is a fraction of a second on CPU.

### Run the dashboard

In a second terminal, with the API already running:

```bash
streamlit run dashboard.py
```

Opens at `http://localhost:8501`.

---

## Model comparison

All three runs, same train/test split, logged to MLflow (`mlflow ui --backend-store-uri sqlite:///mlflow.db`):

| Metric | XGBoost — SQL features (`train.py`) | XGBoost — embeddings (`train_embeddings.py`) | **DistilBERT fine-tuned (`train_distilbert.py`)** |
|---|---:|---:|---:|
| AUC | 0.9517 | 0.9286 | **0.9902** |
| Accuracy | 0.8805 | 0.8539 | **0.9536** |
| Precision (fake) | 0.8572 | 0.8355 | **0.9423** |
| Recall (fake) | 0.8777 | 0.8365 | **0.9541** |
| F1 (fake) | 0.8673 | 0.8360 | **0.9482** |

DistilBERT was chosen over both XGBoost baselines because it led on every metric, not just AUC — precision and recall on the "fake" class both moved with it, which matters more than the top-line AUC number for a detector where both false positives (real news flagged as fake) and false negatives (fake news missed) carry a cost.

Notably, the embeddings approach *underperformed* the plain SQL-feature baseline. A likely explanation: `all-MiniLM-L6-v2` embeddings are truncated to the first 512 characters per article (`MAX_CHARS` in `train_embeddings.py`) and compress the whole article into a general-purpose 384-dim vector, which loses the specific lexical signals (conspiracy language, sourcing flags, punctuation patterns) that the SQL features captured directly. DistilBERT's advantage is that it fine-tunes *directly* on the task's labels rather than relying on frozen, task-agnostic embeddings — and it can see up to 256 tokens of the article rather than 512 characters.

## Results

DistilBERT reached **0.9902 AUC** on a held-out split of the labelled Kaggle data.

**Read that number with care.** I would treat it as provisional until two checks are done:

1. **Train/test leakage.** Duplicate or near-duplicate articles across the split inflate the score. This check had not been completed at the time of writing.
2. **Dataset artifacts.** Kaggle fake-news corpora are known for source-level tells — for example, all "real" articles coming from a single wire service with consistent formatting. A model can reach 0.99 by learning "does this look like Reuters?" rather than "is this claim false." A score this high is exactly the pattern that should trigger the check rather than a celebration.

---

## Known limitations

**Performance on live news is unmeasured.** The AUC comes from Kaggle's distribution. The NewsAPI stream is a different distribution and carries no labels, so real-world accuracy is currently unknown. Closing this gap requires hand-labelling a sample — a few hundred articles is enough for an estimate. There is no technique that removes the need for *some* labels.

**No persistence of predictions.** Results are transient. There is no history, so no trend analysis over time and no way to audit a past prediction.

**No evidence retrieval or claim extraction.** The system scores whole articles on learned textual signals. It does not extract individual claims or verify them against evidence.

**No orchestration.** Scoring is triggered manually from the dashboard.

**No drift monitoring.** Nothing detects distribution shift in the incoming article stream.

---

## Roadmap

- [ ] Train/test leakage audit on the 0.9902 result
- [ ] Hand-label ~200 live NewsAPI articles and measure real-world performance
- [ ] Persist predictions so the dashboard can show trends rather than one-off runs
- [ ] LLM explanation layer, triggered only for uncertain-band predictions to control cost
- [ ] Scheduled scoring of unscored articles
- [ ] Drift monitoring on the prediction stream

---

## A note on scope

This is a portfolio and learning project. It demonstrates a complete ML lifecycle — streaming ingestion through to a containerised service with a live interface — but it classifies articles by stylistic and source-level signals learned from a labelled corpus. It is not a fact-checking system, and its output should not be treated as a verdict on the truth of any specific claim.
