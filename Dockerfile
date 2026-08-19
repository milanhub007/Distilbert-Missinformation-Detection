# ============================================================
# Dockerfile — containerises the FastAPI misinformation API.
# Credentials are NOT baked in; they're mounted at runtime (see run cmd).
# ============================================================
FROM python:3.11-slim

WORKDIR /app

# 1. Install Python deps first. This layer is cached and only rebuilds
#    when requirements.txt changes -- so code edits don't re-download torch.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 2. Copy the app code and the trained model folder into the image.
#    The model is baked in (it's not a secret); only CREDENTIALS are kept out.
COPY app.py .
COPY distilbert-misinformation/ ./distilbert-misinformation/

# 3. Cloud-friendly: read the port from the environment, default 8000.
ENV PORT=8000
EXPOSE 8000

# 4. Start the server. Shell form so $PORT expands.
CMD uvicorn app:app --host 0.0.0.0 --port ${PORT}