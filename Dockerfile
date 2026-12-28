FROM python:3.11-slim
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 tesseract-ocr tesseract-ocr-eng \
    && rm -rf /var/lib/apt/lists/* && useradd -m -u 1000 appuser
COPY requirements.txt .
RUN --mount=type=secret,id=ca,target=/run/ca.pem \
    if [ -f /run/ca.pem ]; then export PIP_CERT=/run/ca.pem; fi; \
    pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements.txt && pip check
COPY . .
RUN --mount=type=secret,id=ca,target=/run/ca.pem \
    if [ -f /run/ca.pem ]; then export PIP_CERT=/run/ca.pem; fi; \
    pip install --no-cache-dir 'setuptools>=84.1.0' && pip check && \
    mkdir -p /app/data/store /app/data/chroma_db /app/data/uploads && chmod -R a+rX /app && chown -R appuser:appuser /app/data
USER appuser
ENV PYTHONUNBUFFERED=1 STREAMLIT_SERVER_HEADLESS=true STREAMLIT_BROWSER_GATHER_USAGE_STATS=false
CMD ["streamlit","run","app.py","--server.address=0.0.0.0"]
