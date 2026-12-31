# Build on the tested upload image. Supply its immutable registry digest at release time.
ARG BASE=docai-uploads:ci
FROM ${BASE}
WORKDIR /app
COPY --chmod=644 deploy/intelligence/app.py /app/
COPY --chmod=644 deploy/intelligence/questions.py deploy/uploads/ui/documents.py /app/ui/
COPY --chmod=644 src/providers.py src/comparison.py src/session_documents.py /app/src/
COPY --chmod=644 src/extraction/structured.py /app/src/extraction/
COPY --chmod=644 src/ingestion/guarded.py /app/src/ingestion/
COPY --chmod=644 src/generation/evidence.py src/generation/model_pair.py /app/src/generation/
# Older upload images lack these directories. COPY --chmod=644 would create them without search permission.
USER root
RUN install -d -m 0755 /app/src/verification /app/src/evaluation
COPY --chmod=644 src/verification/*.py /app/src/verification/
COPY --chmod=644 src/evaluation/scoring.py /app/src/evaluation/
COPY --chmod=644 src/retrieval/hybrid_retriever.py /app/src/retrieval/
COPY --chmod=644 scripts/check_intelligence.py scripts/check_v71.py scripts/check_user_documents.py scripts/evaluate_user_retrieval.py /app/scripts/
ENV STREAMLIT_SERVER_ENABLE_XSRF_PROTECTION=true STREAMLIT_SERVER_ENABLE_CORS=true
ENV SESSION_AI=1 ENABLE_LOCAL_LLM_FALLBACK=false TEXT_TIMEOUT=45 VISION_TIMEOUT=65 MODEL_CALLS_PER_MINUTE=12
USER appuser
RUN test -r /app/src/verification/__init__.py && test -r /app/src/evaluation/scoring.py && \
    test ! -w /app/src/verification && test ! -w /app/src/evaluation
