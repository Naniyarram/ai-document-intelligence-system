# Validation checkpoints

Phase 0 is recorded in [the audit](audit.md). No dependency or deployment change.

## 1 • provider integration

25 tests and Ruff passed after fixing the offline crash and sidebar import. src/providers.py owns opt-in HTTP calls, bounded retries, usage and schema validation. Updated .env.example, config.py, pipeline.py, API, Streamlit and generation/vision handlers. Added tests/test_providers.py, python-multipart and explicit Pydantic. Tesseract CLI fallback. No cloud changes.

Catalog evidence inspected outside project dependencies: @earendil-works/pi-ai 1.10.0 generated Groq and OpenRouter records match both IDs and URLs. GPT-OSS text only, Nemotron text and image. Groq SDK 1.7.0 and LiteLLM 1.114.2 schema metadata support JSON Schema. Use non-strict generation plus Pydantic. No native PDF or visual schema assumed. Render pages locally. Select VISION_PROVIDER=huggingface with HF_API_KEY for Qwen/Qwen2.5-VL-7B-Instruct comparison. Official sites returned 403. No live model quality or quota claims.

## 2 • offline evaluation

evaluation/cases.json contains six synthetic sources and eight hand-checked questions including scan and labelled bar, multi-source and negative cases. scripts/benchmark.py creates isolated Chroma data, runs Tesseract, hash vectors and the existing hybrid search. src/evaluation/metrics.py and tests/test_metrics.py cover duplicate ranks, negatives and invalid extraction. No cloud or dependency change.

First local-v1 run: Recall@3 0.786, MRR@3 0.762, nDCG@3 0.758, reference token F1 0.224, source precision 0.286, abstention accuracy 0.75, mean warm query 14.9 ms. Seven answerable cases for ranking. Token support 1.0 measures copying, not claim entailment. This is a tiny smoke benchmark. Extraction scoring needs structured predictions in phase 3. No RRF or learned-model comparison yet.

Phase 2 regression total 28 passed. Phase 3 added src/extraction/structured.py, tests/test_structured.py, ui/workflows.py, Extract controls and evaluation/fields.json with benchmark scoring. 31 passed and lint clean. Four local examples test flat typed fields, page evidence and missing values. Multi-line item allocation and semantic support verification remain limitations. No dependency or Azure change.

## 4 • comparison

32 tests and Ruff passed. src/comparison.py, tests/test_comparison.py and ui/{app,workflows}.py add group selection, search, downloadable discrepancies and optional explanations. Same-kind identifiers detect duplicates. Order dates establish lower bounds. One item per record, no currency conversions. No dependencies or Azure changes.

## 5 • queued ingestion

37 tests and Ruff passed. src/jobs.py, tests/test_jobs.py, api/main.py, pipeline.py, embedder, hybrid retriever, comparison and UI now support queue mode. Added Celery with Redis, aligned Chroma 1.5.9, updated Dockerfile, Compose, ignore files and example environment. The first worker command lacked the project import path. python -m celery from root fixed it. Real Redis + worker + HTTP Chroma deduplicated the sample, persisted 14 chunks and served a correct fee answer from a fresh pipeline. Compose build tracked separately. Upload now returns 202 and a job ID. API and worker require shared durable storage. Single-process Streamlit retains direct indexing. A filesystem and Redis do not form a transactional outbox. Monitor stale queued records.

## 6 • human validation

38 tests and Ruff passed. src/review.py, tests/test_review.py, ui/app.py, ui/workflows.py and .env.example add review status, configurable required fields, correction history and rejection. Reviewer names are self-reported. Protect the shared store and integrate authenticated identity before relying on this as an audit log. No new packages.

## 7 • revision comparison

40 tests and Ruff passed. src/versioning.py, tests/test_versioning.py, src/jobs.py and Streamlit workflows use SHA-256, workspace plus exact filename, separate version indexes, whitespace-normalized section diffs, typed field changes and optional learned cosine scores. No new dependencies. No automatic identity matching for renamed revisions. Original files require a retention policy. The first image build rejected the cloud TLS chain. Use a BuildKit CA mount for this environment.

## 8 • operations

42 tests and Ruff passed after correcting import order and an unused key variable. src/telemetry.py, tests/test_telemetry.py, config, run, API, worker, pipeline, provider, ingestion, embedding, generation, retrieval, evaluation and UI now report timing and minimize log content. No new packages. HTTP trace IDs propagate to worker records. JSONL rotation is for a modest installation. Use OpenTelemetry with an Azure Monitor exporter when centralized cross-replica trace search, retention controls and sampling justify a collector. Prometheus and Grafana are unnecessary for this local workflow.

## Integrated verification

- Added opt-in reciprocal rank fusion to src/retrieval/hybrid_retriever.py and --fusion to scripts/benchmark.py. The controlled offline comparison in README uses the final pair of versioned results. Existing retrieval remains the default. scripts/evaluate_rag.py now creates unique outputs, separates provider and answer model, and counts fallback separately from remote success.
- Added privacy, timeout, invalid evidence, worker failure, rank fusion and sample contract tests. The initial browser check exposed a contract wrongly claiming an invoice reference as its identity. Type-specific labels now leave that identifier unavailable. The sample test verifies the total, raw currency symbol, date, parties, payment terms and governing law. All 48 tests passed, Ruff passed, and the baseline artifact checksum matched.
- Updated Streamlit labels, HTML escaping boundaries, source numbering, structured field display, human-approved comparisons and optional reasoning over retrieved evidence and changes. scripts/smoke.py exercises the stack. docs/azure.md and .github/workflows/ci.yml describe the protected manual rollout. No resources were created in Azure.

### Post-restart checks

The first Compose smoke run failed readiness. Direct inspection showed the copied checkout used mode 0700 for directories and 0600 for source. The Dockerfile now makes the application readable to the non-root process while retaining writable data directories. The local Streamlit browser run returned the sample fee and extracted the correct contract fields. An additional AppTest using disposable Chroma storage compared three synthetic documents, detected an invoice revision and recorded a human approval. Its initial fixture used identical bytes across different files and triggered duplicate detection, so the final fixture used distinct identifiers. The AppTest runner required the absolute entry point.

The live OpenRouter model and endpoint listings confirm nvidia/nemotron-3.5-super-vl:free, text/image/video input and response_format plus structured_outputs. There is no native PDF modality listed. Authentication worked. Synthetic visual inference returned 503 on the initial call and the bounded retry check. No model was substituted. The Groq model listing and documentation were blocked by the environment proxy, and downloading the learned weights redirected to us.aws.cdn.hf.co outside the active allowlist. No live quality comparison is available. These checks sent no user documents.

Updated setuptools locally and added a container minimum of 84.1.0. The repeated pip-audit scan still returned findings for ChromaDB and orjson. See the security release gate in the Azure checklist.

Both official images and application containers started after correcting source permissions and bypassing the outbound proxy only for internal Docker services and loopback. The HTTP smoke check passed readiness, deduplication, 14-chunk indexing, the sample fee query, citations and isolation. A real blank upload reached failed state. The dashboard recorded both failures and successful stages. A synthetic PNG produced the right OCR text, but a short-line filter discarded its 19-character label at answer time. Removed that filter, added a regression case and reran both benchmarks. The final 50-test suite includes tests/test_workflows.py exercising Streamlit extraction, comparison, revision history and approval together.

scripts/check_models.py adds opt-in, synthetic-only probes. Each persists provider, exact model, task, attempt outcomes, usage when supplied and latency. The legacy Gemma free endpoint passed the text fixture. The Nemotron free endpoint remained unavailable. The additional failure attribution test brings the full suite to 51 passed.

The final rebuilt Compose stack passed scripts/smoke.py. A second disposable API test verified a 401 without the workspace capability, failed state on unreadable input, successful PNG OCR with “West sales 83 units” and the correct filename and page, and removal from the active index.

## Streamlit workspace

The frontend audit found duplicate upload controls, eight tabs executing on each interaction and shared answers across question, extraction and anomaly views. Streamlit and FastAPI both call the Python services directly. The redesign keeps that boundary and the FastAPI routes unchanged. Native Streamlit components replace injected styling. The active page runs on its own, and session results use the indexed revision ID.

The pre-redesign suite passed 51 tests. The updated suite passed 58 with Ruff and the historical report checksum intact. A regression test caught a stale document picker after a second upload. Browser testing also caught a dropped comparison selection. Both fixes were verified with successive file selections. AppTest covers invalid uploads, outages, local excerpts, editable prompts, anomalies, approval and rejection, corrections, history, saved reports and metrics. Hosted calls in UI tests use simulated HTTP responses.

Chromium checks covered the desktop workflows and a 390-pixel Documents view. The downloaded three-way report included all three records and both discrepancies. Streamlit AppTest also ran the new UI source in the existing Compose environment against Redis, Celery and Chroma. A PDF and a PNG were searchable, an identical upload reused its job and a blank file reached failed status. The FastAPI smoke client passed. The frontend validation reused the existing image and did not deploy or rebuild it.
