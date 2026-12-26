# Keep the exact CPU dependencies and model cache that passed the Azure demo checks.
ARG BASE=acrdocai.azurecr.io/ai-document-intelligence@sha256:ca4b99bdec1e79506de4c7360677c1c49941ad51779437fb53683a6a62979d84
FROM ${BASE}
WORKDIR /app
COPY --chmod=755 deploy/option-a/overlay/ /app/
COPY --chmod=644 ui/workflows.py /app/ui/
COPY --chmod=755 deploy/uploads/ui/ /app/ui/
COPY --chmod=644 scripts/upload_samples.py scripts/check_upload_image.py /app/scripts/
COPY --chmod=644 src/session_documents.py /app/src/
COPY --chmod=644 src/ingestion/guarded.py src/ingestion/document_loader.py /app/src/ingestion/
COPY --chmod=644 src/retrieval/hybrid_retriever.py /app/src/retrieval/
COPY --chmod=644 src/embeddings/embedder.py /app/src/embeddings/
COPY --chmod=644 src/extraction/structured.py /app/src/extraction/
ENV SESSION_UPLOADS=1 HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 ALLOW_EXTERNAL_TEXT=false ALLOW_EXTERNAL_VISION=false \
    ENABLE_LOCAL_LLM_FALLBACK=true LOCAL_HASH_EMBEDDINGS=0 DISABLE_RERANKER=0 \
    EMBEDDING_LOCAL_FILES_ONLY=true RERANKER_LOCAL_FILES_ONLY=true OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    TOKENIZERS_PARALLELISM=false PYTHON_DOTENV_DISABLED=1 ANONYMIZED_TELEMETRY=False \
    MAX_UPLOAD_MB=5 MAX_DOCUMENTS=3 SESSION_TTL_SECONDS=900 PARSE_SECONDS=75 \
    STREAMLIT_SERVER_MAX_UPLOAD_SIZE=5 STREAMLIT_SERVER_MAX_MESSAGE_SIZE=8 STREAMLIT_SERVER_DISCONNECTED_SESSION_TTL=60
USER appuser
CMD ["streamlit","run","app.py","--server.address=0.0.0.0","--server.port=8501","--server.fileWatcherType=none","--client.showErrorDetails=none"]
