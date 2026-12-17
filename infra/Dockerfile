# InvoiceGuard API and worker image (same image, different command).
#
#   docker build -f infra/Dockerfile -t invoiceguard .
#   docker run -p 8000:8000 invoiceguard                      # API, in-memory demo mode
#   docker run invoiceguard python -m app.worker              # worker (needs DATABASE_URL)
#
# No torch: embeddings and the cross-encoder run on ONNX Runtime via fastembed.
FROM python:3.12-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    FASTEMBED_CACHE_PATH=/opt/models \
    HF_HUB_DISABLE_TELEMETRY=1

WORKDIR /app

# Dependencies first, for layer caching.
COPY pyproject.toml README.md ./
COPY app/__init__.py app/__init__.py
ARG EXTRAS=ml,guardrails
RUN mkdir -p /opt/models && pip install --upgrade pip \
 && pip install ".[${EXTRAS}]" \
 && python -m spacy download en_core_web_sm

# Bake the embedding and reranker models into the image so cold starts do not download them.
ARG PRELOAD_MODELS=1
ARG EMBEDDING_MODEL=BAAI/bge-small-en-v1.5
ARG RERANKER_MODEL=Xenova/ms-marco-MiniLM-L-6-v2
RUN if [ "$PRELOAD_MODELS" = "1" ]; then python -c "\
from fastembed import TextEmbedding; from fastembed.rerank.cross_encoder import TextCrossEncoder; \
TextEmbedding('${EMBEDDING_MODEL}'); TextCrossEncoder('${RERANKER_MODEL}')"; fi

COPY app ./app
COPY erp_mock ./erp_mock
COPY data/golden ./data/golden
RUN pip install --no-deps . && useradd --create-home --uid 10001 ig && chown -R ig /app /opt/models
USER ig

ENV PORT=8000
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s \
  CMD python -c "import os,urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ.get(\"PORT\",\"8000\")}/health', timeout=4)"
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT} --proxy-headers --forwarded-allow-ips='*'"]
