# ---- Backend image: FastAPI + LangGraph agent ----
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    DATA_DIR=/app/data \
    MODEL_CACHE_DIR=/app/models

WORKDIR /app

# OpenCV (used by RapidOCR) needs these two system libraries, even without a screen.
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
 && rm -rf /var/lib/apt/lists/*

# 1) Dependencies first: this layer is cached until requirements.txt changes.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 2) Download the embedding + reranker models at build time, so containers start fast.
RUN python -c "from fastembed import TextEmbedding; TextEmbedding('BAAI/bge-small-en-v1.5', cache_dir='/app/models')" \
 && python -c "from fastembed.rerank.cross_encoder import TextCrossEncoder; TextCrossEncoder('Xenova/ms-marco-MiniLM-L-6-v2', cache_dir='/app/models')" \
 && python -c "from fastembed import TextEmbedding, LateInteractionTextEmbedding as L; TextEmbedding('BAAI/bge-base-en-v1.5', cache_dir='/app/models'); L('answerdotai/answerai-colbert-small-v1', cache_dir='/app/models')"

# 3) Application code (changes most often, so it goes last).
COPY app ./app

# 4) Run as a non-root user.
RUN useradd --create-home appuser && mkdir -p /app/data && chown -R appuser /app
USER appuser

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
