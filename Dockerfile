# ── LiveRAG server image ──────────────────────────────────────────────────────
# Build:  docker build -t liverag .
# Run:    docker run -p 8000:8000 -v ./liverag_data:/app/liverag_data liverag
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    LIVERAG_STORAGE_DIR=/app/liverag_data \
    HF_HOME=/app/.cache/huggingface \
    # Inside the container 0.0.0.0 is required; the published port is the
    # trust boundary. Set LIVERAG_API_KEY when publishing beyond localhost.
    LIVERAG_ALLOW_INSECURE=1

WORKDIR /app

# Install the package with ML retrieval, LLM client, and server extras
COPY pyproject.toml README.md LICENSE ./
COPY liverag/ ./liverag/
RUN pip install '.[ml,llm,serve]'

# Non-root user; writable dirs for state and model cache
RUN useradd --create-home --uid 1000 liverag \
    && mkdir -p /app/liverag_data /app/.cache/huggingface \
    && chown -R liverag:liverag /app
USER liverag

EXPOSE 8000

# /healthz is unauthenticated and does not initialize the RAG engine
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/healthz', timeout=4)"

# 0.0.0.0 is correct INSIDE the container — exposure is controlled by
# the published ports; set LIVERAG_API_KEY before publishing beyond localhost.
CMD ["liverag", "serve", "--host", "0.0.0.0", "--port", "8000"]
