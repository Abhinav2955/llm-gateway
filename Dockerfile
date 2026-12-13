FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1 PORT=8080 CONFIG_PATH=config/gateway.yaml \
    FASTEMBED_CACHE_PATH=/opt/fastembed
WORKDIR /app
COPY requirements.txt requirements-embed.txt ./
# WITH_EMBED=1 -> real semantic embeddings (ONNX MiniLM, CPU). WITH_EMBED=0 -> ~60 MB smaller, hash embedder only.
ARG WITH_EMBED=1
ARG EMBED_MODEL=sentence-transformers/all-MiniLM-L6-v2
RUN pip install -r requirements.txt \
 && mkdir -p /opt/fastembed \
 && if [ "$WITH_EMBED" = "1" ]; then pip install -r requirements-embed.txt \
    && python -c "from fastembed import TextEmbedding; TextEmbedding('${EMBED_MODEL}')"; fi
COPY gateway ./gateway
COPY config ./config
RUN useradd -m -u 1000 app && chown -R app /app /opt/fastembed
USER app
EXPOSE 8080
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import os,urllib.request as u;u.urlopen(f'http://127.0.0.1:{os.environ[\"PORT\"]}/healthz')"
CMD ["sh", "-c", "uvicorn gateway.app:app_factory --factory --host 0.0.0.0 --port ${PORT} --workers 1 --no-access-log"]
