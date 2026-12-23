# Phase 0 • repository audit

Baseline 75941da, work checkout matching origin/main. Python 3.11, CPU, external inference disabled. No changes to the historical evaluation.

## What works and must survive

Streamlit (app.py → ui/app.py) keeps DocumentPipeline in session state. FastAPI (api/main.py) owns a distinct process singleton. Both invoke pipeline.py directly. Keep the sample, progress, Q&A, extraction, anomaly, pipeline and evaluation views, source metadata, document list, query, upload, delete and health routes. There is no API call between the two frontends.

DocumentLoader dispatches by extension. PyMuPDF extracts PDF text and renders selected pages, python-docx reads paragraphs/tables, openpyxl reads cached workbook values, CSV groups rows, python-pptx reads slides, TXT splits sections, images retain bytes. Synthetic PDF, DOCX, CSV, XLSX and PPTX recovered identifier 123. PNG retained bytes. These are parser checks only. TextChunk carries filename, logical page, section and type. RecursiveCharacterTextSplitter uses a four-character token approximation (400/60), bypassing table and row groups. Keep these parsers, Pillow and the existing splitter.

Embedder supplies vectors to a persistent cosine Chroma collection, stages uploads then deletes/renames. Preserve Sentence Transformers all-MiniLM-L6-v2, BM25Okapi and cross-encoder/ms-marco-MiniLM-L-6-v2. HybridRetriever tokenizes whitespace, max-scales lexical scores, deduplicates on 100-character prefixes, combines 15+15 candidates and reranks above five. It rebuilds BM25 and loads the reranker per query. Chroma can rehydrate chunks but the API list only reflects process memory. Colliding sanitized names, non-atomic replacement and mixing hash vectors with learned vectors risk corruption or wrong results.

## Baseline evidence

- pytest tests and CI Ruff E,F,W excluding E501 passed (18 tests). tests/conftest.py globally replaces sentence_transformers. API tests cover health, listing, invalid extension and missing document. Streamlit AppTest rendered. Local API health and list returned 200, invalid extension 400.
- A valid TXT upload returned 500 at api/main.py:137 (MAX_FILE_SIZE_MB instead of MAX_UPLOAD_MB). Direct sample ingestion indexed 14/14 logical sections. With no model cache, hash embeddings and score sorting produced 7 lexical and 14 dense candidates for “Who is the consultant?”. No learned model benchmark. SDK 3 rejected empty credentials. SDK 1 reached fallback then crashed at llm_handler.py:132 (missing _is_invalid_llm_response).
- Historical artifacts/evaluation/rag_evaluation_results.json SHA256 2cfb026ae73d68780a16b312a516d0419f36d108fe5c0c2449d05a12c353232a. Its 20 questions report 1.0 section-keyword hit rate and 0.9333 substring key-fact recall for HF Llama 3.3 70B. Unreproduced. RAGAS aggregates null. scripts/evaluate_rag.py embeds its own data, optional Gemini/RAGAS dependencies and fixed output path. src/evaluation/ragas_evaluator.py is separate. scripts/profile_pipeline.py and notebooks/experiment_hybrid_retrieval.py are exploratory, not CI benchmarks.

## Partial functionality and risks

- config.py loads .env, prefers HF_TOKEN/HF_API_KEY, infers OpenRouter from key prefix. Defaults are HF Llama 3.1 8B/Qwen2.5-VL-7B or OpenRouter Gemma 4 31B/Nemotron Nano 12B. README, .env.example and reference-only YAML disagree. Both handlers retry other models. No request accounting. run.py and debug expose partial secrets.
- Pipeline references nonexistent self.ocr. Tesseract is installed here but absent from code and image. Image failures can overwrite text with errors. Mixed text/image pages can bypass vision. Legacy .doc/.xls dispatch to OOXML readers. No file signature checks or external processing consent.
- Regex, optional spaCy and anomaly heuristics operate on retrieved chunks. Generation lists retrieved pages, not verified claim citations. Quality heuristics are not the README’s asynchronous judge. Conversations can cross users via the API singleton. Tracebacks, credentialed wildcard CORS, raw errors and filenames expose data. No tenant auth.
- requirements.txt omits multipart and optional spaCy. Dockerfile uses non-root Python 3.11 but only launches UI. Compose binds data locally. CI runs lint and tests only. No durable catalog, worker, readiness, trace storage or Azure rollout. Never share embedded Chroma between replicas.

## Implementation order and boundaries

1. Repair blocking defects. Adapt config, pipeline, handlers, API, UI and requirements around src/providers.py. Preserve explicit Qwen comparison and legacy credentials. Avoid automatic model switches. Test synthetic failures first.
2. Add isolated fixtures, scoring and versioned evaluation runner before ranking changes. Keep original artifacts and ranking as controls.
3. Add typed extraction with verbatim page evidence and Python validation alongside entity_extractor.
4. Compare normalized records and retrieve by group with deterministic evidence. Keep explanation separate.
5. Introduce durable identities, Redis/Celery worker, job API, shared document storage and a single Chroma service. Preserve route names and document asynchronous response semantics.
6. Store review events separately from extraction. Add edit and disposition controls in ui/app.py.
7. Compare immutable versions by section and field, with source links.
8. Instrument stages and add monitoring. Update Dockerfile, Compose, CI, Azure deployment instructions and README after verification. Gate live deployment, model claims and scale-out on independent tests.

Every checkpoint needs focused regression tests plus the whole suite. Preserve existing files and indexes, use disposable stores for tests and no commits or deployments.
