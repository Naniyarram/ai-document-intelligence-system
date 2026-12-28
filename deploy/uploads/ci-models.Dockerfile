FROM document-platform:dev
ENV HF_HUB_DISABLE_TELEMETRY=1 OMP_NUM_THREADS=1
RUN python -c "from sentence_transformers import SentenceTransformer, CrossEncoder; SentenceTransformer('all-MiniLM-L6-v2'); CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')"
