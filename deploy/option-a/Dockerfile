ARG BASE=acrdocai.azurecr.io/ai-document-intelligence:e4a37b161d7dadc67bc1d3a5730f8ada270047b2
FROM ${BASE}
ARG DEMO_SHA
LABEL io.docai.variant="sample-only" io.docai.overlay.sha256="${DEMO_SHA}" \
      org.opencontainers.image.version="demo-${DEMO_SHA}"
WORKDIR /app
COPY --chown=0:0 --chmod=755 overlay/ /app/
ENV ALLOW_EXTERNAL_TEXT=false ALLOW_EXTERNAL_VISION=false ENABLE_LOCAL_LLM_FALLBACK=true \
    LOCAL_HASH_EMBEDDINGS=0 DISABLE_RERANKER=0 PYTHON_DOTENV_DISABLED=1 \
    STORE_DIR=/app/data/store OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 ANONYMIZED_TELEMETRY=False
USER appuser
CMD ["streamlit","run","app.py","--server.address=0.0.0.0","--server.port=8501","--server.maxUploadSize=1","--server.maxMessageSize=2","--server.fileWatcherType=none","--client.showErrorDetails=none"]
