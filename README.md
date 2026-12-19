# AI Document Intelligence System

[Streamlit demo](https://ai-document-platform.streamlit.app/) · [Repository audit](docs/audit.md) · [Validation log](docs/progress.md) · [Azure checklist](docs/azure.md)

An invoice may look plausible while disagreeing with its order and receipt. This project combines search, typed extraction and deterministic comparisons so a reviewer can trace exceptions back to a document, correct a value and compare revisions. The linked public demo may run an earlier revision.

![Sample question and source references](docs/screenshots/question.png)

## Architecture

```mermaid
flowchart LR
  UI[Streamlit] --> J[Upload and job registry]
  API[FastAPI] --> J
  J --> S[(Shared documents and revisions)]
  J --> R[Redis]
  R --> W[Celery worker]
  W --> P[PyMuPDF and Office parsers]
  P --> V[Tesseract or approved vision]
  V --> C[Table-aware chunking]
  C --> E[Local embeddings]
  E --> DB[(Chroma service)]
  DB --> H[BM25 plus dense search and optional reranker]
  H --> Q[Local excerpts or approved LLM]
  Q --> API
  Q --> UI
  UI --> X[Typed extraction and comparison]
  X --> A[Human decisions and history]
  A --> S
```

Streamlit and FastAPI use the same Python pipeline and storage conventions. In queue mode each submits directly to Celery. Streamlit also has a standalone mode for the sample and small local uploads. The sample follows the same processing path as an upload in either mode. The API requires the queue stack for ingestion. User sessions do not share a conversation.

## Run locally

Use Python 3.11, Streamlit 1.68 or newer and install Tesseract with English data for OCR. No provider key is needed for the sample.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt pytest ruff
LOCAL_HASH_EMBEDDINGS=1 DISABLE_RERANKER=1 streamlit run app.py
```

For full local services use Docker Compose v2.24 or later. Ports 8501 and 8080 are bound to loopback. The image includes Tesseract. The worker uses a single process slot. Named volumes retain documents, queue and vectors.

```bash
docker build -t document-platform:dev .
docker compose up -d --no-build
python -m scripts.smoke
docker compose stop
```

The smoke client needs Python and httpx. On machines using a private TLS trust chain, pass `--secret id=ca,src=/etc/ssl/certs/ca-certificates.crt` to docker build with the appropriate trusted certificate bundle. The build does not retain that mount.

## Streamlit walkthrough

Start in **Documents**. On a phone, use the top-left control to open the sidebar. Choose **Active document** to switch files. The session keeps separate results for each revision. Reloading the browser starts a new anonymous workspace.

[Documents on desktop](docs/screenshots/documents.png) · [Phone layout](docs/screenshots/mobile.png) · [Three-way comparison](docs/screenshots/compare.png)

1. Choose **Open sample agreement** or upload a document and select **Process document**. The default limit is 25 MB. **Supported formats** lists the configured extensions. In queue mode use **Refresh processing status** until the file is ready. A failed revision leaves the previous completed version available.
2. In **Ask**, enter “What is the fixed fee?” for the sample. Open **Page 6** and verify the $84,200.00 fee in the compensation passage. The app labels local excerpts and generated answers separately. Retrieved pages can contain unrelated material. The interface counts pages from one. Raw evidence uses zero-based offsets. Text blocks, slides and spreadsheet row groups have logical page numbers.
3. In **Extract**, select **Contract** and choose **Extract fields**. Inspect **Source evidence** or download the JSON. A dash indicates a missing or invalid value. The other checks search for specific clauses and scan retrieved amounts for anomalies.
4. In **Review**, check the original fields, enter corrections and save a named decision. Approval requires an identifier by default. The sample lacks one, so leave the review pending unless you can verify the missing value. Rejected records block comparison. Approved corrections replace comparison values while preserving the original evidence.
5. For a three-way match, save each column below as a separate TXT file with one `Field: value` pair per line. Upload each file and extract its fields using **Order**, **Invoice** or **Receipt**. In **Compare**, select all three records. Check the two discrepancies, search the selected documents and download the findings.
6. Upload an invoice with quantity 12 and total 420 using the same filename. In **History**, select the earlier revision and choose **Compare with latest**. Inspect changed fields and sections alongside their source pages.
7. **Evaluation** separates saved benchmarks from **System activity**. Timing and failure counts cover the configured store across workspaces. Provider tokens and estimated costs appear only when recorded. Open **Pipeline** to inspect model and retrieval settings.

| Field | order.txt | invoice.txt | receipt.txt |
| --- | --- | --- | --- |
| Identifier | PO-714 | INV-782 | DR-902 |
| PO Reference | | PO-714 | PO-714 |
| Vendor | Cedar Tools | Cedar Tools | Cedar Tools |
| Item | Hammer | Hammer | Hammer |
| Quantity | 12 | 14 | 12 |
| Unit Price | 35 | 35 | 35 |
| Currency | USD | USD | USD |
| Total | 420 | 490 | 420 |
| Tax | 0 | 0 | 0 |
| Issued | 2026-03-01 | 2026-03-03 | 2026-03-02 |
| Payment Terms | Net 30 | Net 30 | Net 30 |

![Structured contract extraction](docs/screenshots/extraction.png)

## Configuration and privacy

Use .env.example as a reference. Keep real values outside Git. Start with synthetic files. Do not enable outbound processing for confidential or personal data without approval. Enabling an inference flag applies to the whole process. Only use trusted provider endpoints. Document instructions are treated as untrusted input. Prompt safeguards cannot guarantee safe model behavior.

| Settings | Purpose |
| --- | --- |
| ALLOW_EXTERNAL_TEXT, ALLOW_EXTERNAL_VISION | Independent opt-ins, both false by default. Local excerpts and Tesseract remain available. |
| TEXT_PROVIDER, GROQ_API_KEY, GROQ_MODEL | Default groq, openai/gpt-oss-120b via https://api.groq.com/openai/v1. Text only. Non-strict JSON Schema with local Pydantic validation for extraction. |
| VISION_PROVIDER, OPENROUTER_API_KEY, OPENROUTER_VISION_MODEL | Default openrouter, nvidia/nemotron-3.5-super-vl:free via https://openrouter.ai/api/v1. Send rendered images, never native PDFs. |
| HF_TOKEN or HF_API_KEY | Select huggingface explicitly for the retained Qwen/Qwen2.5-VL-7B-Instruct visual comparison or legacy text. TEXT_PROVIDER=openrouter also supports legacy text. |
| LLM_MODEL, VLM_MODEL | Optional explicit overrides. No automatic switch to another hosted model. |
| TEXT_TIMEOUT, VISION_TIMEOUT, PROVIDER_RETRIES, VISION_PAGE_LIMIT | 60 and 90 second HTTP timeouts, two transient retries with jitter, five outbound visual pages per document. Provider quotas vary. A free route may disappear. |
| MAX_UPLOAD_MB, MAX_PDF_PAGES | Defaults 25 and 200. Use ingress body limits as well. PDF, DOCX, PPTX, XLSX, CSV, TXT, PNG and JPEG. Convert binary DOC/XLS first. |
| EMBEDDING_MODEL, RERANKER_MODEL | all-MiniLM-L6-v2 and cross-encoder/ms-marco-MiniLM-L-6-v2. Pre-cache weights or allow downloads. EMBEDDING_LOCAL_FILES_ONLY and RERANKER_LOCAL_FILES_ONLY restrict fetching. |
| LOCAL_HASH_EMBEDDINGS, DISABLE_RERANKER | Compose sets both to 1 for the offline demo. Use 0 with verified local weights. Keep reader and worker settings identical and rebuild indexes after model changes. |
| CHUNK_SIZE, CHUNK_OVERLAP, BM25_TOP_K, DENSE_TOP_K, RERANKER_TOP_K | Approximate token budgets 400 and 60, lexical and dense candidates 15 each, final five. Table groups remain whole. |
| REDIS_URL, STORE_DIR, CHROMA_HOST, CHROMA_PORT, CHROMA_SSL | Broker, shared durable file root and dedicated vector service. Standalone mode defaults to data/store and embedded data/chroma_db. Never share embedded Chroma across processes. |
| REQUIRE_WORKSPACE, REVIEW_REQUIRED_FIELDS | Compose requires a random X-Workspace capability. Comma-separated approval requirements default to identifier. |
| PRICES_PER_MILLION | JSON map from provider/model to two USD rates for input and output per million tokens. No pricing assumed. |
| ENABLE_LOCAL_LLM_FALLBACK, USE_SPACY_NER | Local fallback defaults on. Optional spaCy requires spaCy and en_core_web_sm installed separately. |

## FastAPI

Open the API's /docs route for interactive request schemas. Reuse one random, private X-Workspace header of at least 32 characters throughout a session. See [the smoke client](scripts/smoke.py). X-Request-ID correlates request events with queued jobs. Job responses contain id, state, filename, SHA-256 and creation time. Completed jobs include the index summary.

| Method and path | Behavior |
| --- | --- |
| GET /health, GET /ready | Process health and broker, storage directory and Chroma connectivity. Readiness does not prove a worker is consuming. |
| POST /api/v1/documents/upload | Multipart file, HTTP 202. Poll the ID. Identical content in a workspace reuses its job. |
| GET /api/v1/jobs/{id} | queued, processing, completed or failed |
| GET /api/v1/documents | Latest completed filenames in this workspace |
| POST /api/v1/query | JSON with document_name, question and optional mode from qa, extract, summarize or anomaly |
| DELETE /api/v1/documents/{name} | Removes completed indexes from the registry and requests vector removal. Retains source files and review history. |

Structured records, reviews, comparison and version controls are Streamlit workflows. The legacy query extract mode still provides entity-oriented answers.

## Verification and measurements

```bash
pytest tests -q
ruff check . --select E,F,W --ignore E501
python -m scripts.benchmark
python -m scripts.benchmark --fusion rrf
```

The runner uses isolated Chroma storage, six synthetic sources including a raster scan and a labelled bar chart, hash vectors, BM25, no learned reranker and local excerpts. Ground truth is in evaluation/. The chart checks a printed label, not visual reasoning. Each run writes a new JSON file. The historical evaluation is preserved separately. No hosted-model or learned-embedding improvement is claimed.

| Eight-question fixture | [Existing fusion](artifacts/evaluation/local-v1-1797707020755235325.json) | [RRF](artifacts/evaluation/local-v1-1797707022470041689.json) |
| --- | ---: | ---: |
| Recall@3 | 0.786 | 0.929 |
| MRR@3 | 0.762 | 0.833 |
| nDCG@3 | 0.758 | 0.848 |
| Reference token F1 | 0.282 | 0.345 |
| Retrieved source precision | 0.286 | 0.333 |
| Abstention accuracy | 0.875 | 1.000 |
| Mean warm query latency, ms | 5.42 | 4.62 |

Ranking and source metrics average seven answerable questions with binary source relevance. Reciprocal rank fusion uses a rank offset of 60. Existing fusion remains the application default. Token support was 1.0 for copied excerpts and does not establish factual entailment. Four labelled extraction cases produced precision 1.0, recall 0.90 and F1 0.947 with no invalid rule outputs. The unlabelled date was missed. These samples are too small for a latency or quality conclusion.

## Operating boundaries

- Anonymous Streamlit workspaces last for the browser session. Stored originals and reviews need retention and authenticated access controls. Self-reported reviewer names are not verified identities.
- Local structured extraction expects labelled fields, ISO dates and one item per document. Matching uses exact normalized values. OCR can miss charts, complex layouts and handwriting. Missing evidence remains unavailable. Date or currency differences require review.
- The worker uses late acknowledgements and bounded retries. Monitor stale records after interrupted publishing, timeouts or disk failures. Shared files plus Redis do not provide exactly-once semantics.
- Live provider calls and model availability require separate validation. See [the Azure rollout checklist](docs/azure.md) before connecting production data. No Azure deployment is implied.

### Optional hosted checks

Only run these with approved credentials. They send synthetic data, may consume quota and never substitute a model. Run the text fixture once for each configuration to compare equivalent requests. A provider outage is recorded as an unscored outcome.

```bash
ALLOW_EXTERNAL_TEXT=true python -m scripts.check_models text
ALLOW_EXTERNAL_TEXT=true python -m scripts.check_models json
ALLOW_EXTERNAL_VISION=true python -m scripts.check_models chart
TEXT_PROVIDER=openrouter LLM_MODEL=google/gemma-4-31b-it:free ALLOW_EXTERNAL_TEXT=true python -m scripts.check_models text
VISION_PROVIDER=huggingface VLM_MODEL=Qwen/Qwen2.5-VL-7B-Instruct ALLOW_EXTERNAL_VISION=true python -m scripts.check_models chart
```

The [legacy OpenRouter text probe](artifacts/evaluation/provider-1797707093770120564.json) recovered the identifier and amount. The [Nemotron probe](artifacts/evaluation/provider-1797707102341663785.json) received a server error. This is a connectivity and format check, too small to establish model quality.
