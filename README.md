# AI Document Intelligence System · V7.2

[![CI](https://github.com/Naniyarram/ai-document-intelligence-system/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/Naniyarram/ai-document-intelligence-system/actions/workflows/ci.yml) `Python 3.11` `Multimodal RAG` `Azure Container Apps`

**Trace each answer to the passages that support it.** V7.2 uses multimodal retrieval-augmented generation (RAG) to answer questions, summarize documents and compare records. It combines local hybrid search with Groq-hosted models, then checks each claim against its own citations before release.

[Explore the Streamlit demo](https://ai-document-platform.streamlit.app/) · [Retrieval results](#retrieval-evaluation) · [Architecture](#system-architecture) · [Run locally](#run-v72-locally) · [GitHub repository](https://github.com/Naniyarram/ai-document-intelligence-system)

The public demo may run an earlier build. The V7.2 Azure pilot requires authorized Microsoft sign-in.

> **Why check individual claims?** An invoice lists a ₹34 subtotal, ₹6.12 tax and a ₹40.12 grand total in the same passage. A model can cite the right passage and still report ₹6.12 as the total. The [verifier](src/verification/validator.py) checks the amount against its field label and [rejects that swap](tests/test_v72.py).

## Key capabilities

- **Ask a focused question.** Inspect the cited document, page or logical section, excerpt and extraction method.
- **Summarize across sections.** Follow each finding to its supporting excerpts. A partial summary is labelled and includes only approved findings.
- **Read mixed documents.** Use embedded PDF text and tables or opt into visual processing for scanned pages. Office files, images, CSV, Markdown and plain text are also supported.
- **Compare and evaluate.** Check differences across up to three documents, extract structured fields and inspect the evidence behind rubric scores.

## Demo and screenshots

Open the sample agreement and ask **“What is the fixed fee?”** Check the **$84,200.00** figure against the compensation clause on logical page 6. Then inspect the payment schedule to distinguish the fee from its installments.

![Sample agreement in local excerpt mode showing the fixed fee and expandable source pages](docs/screenshots/question.png)

These screenshots show the repository’s local workspace. The pilot uses a separate session interface.

| [Contract extraction](docs/screenshots/extraction.png) | [Three-way comparison](docs/screenshots/compare.png) |
| --- | --- |
| Inspect the issue date, fee and payment terms alongside their source pages. | Trace a quantity difference of 12 ordered, 12 received and 14 invoiced. |

## Retrieval evaluation

**The final context included the labelled page for all 21 questions.** The [offline benchmark](scripts/evaluate_user_retrieval.py) searched five synthetic documents, one document at a time, with one target page per question. It ran without a generation model, so these results measure evidence retrieval only. [View the CI run](https://github.com/Naniyarram/ai-document-intelligence-system/actions/runs/53237354957/job/164865064968).

| Retrieval stage | Hit@1 | Hit@3 | MRR |
| --- | ---: | ---: | ---: |
| BM25 | 76.2% | 76.2% | 0.762 |
| Dense search | 95.2% | 100.0% | 0.976 |
| Reciprocal rank fusion (RRF) | 90.5% | 95.2% | 0.940 |
| RRF + cross-encoder reranking | 95.2% | 95.2% | 0.964 |

**Hit@k** measures how often a passage from the target page appears in the first *k* results. **Mean reciprocal rank (MRR)** averages the reciprocal of the first matching rank, with zero for a miss.

**What the comparison shows.** Dense search had the highest MRR on this small set. Reranking raised first-place hits from 19 to 20 compared with RRF alone.

**Why context selection matters.** For “How were observations collected?”, the target page ranked fourth after reranking. A top-three cutoff would have dropped it. The [context selector](src/generation/evidence.py) kept four passages, including the one from page 2.

In a separate overview check, the selected passages covered all 15 pages of a synthetic report. The check measured page coverage before generation.

## System architecture

The Streamlit pilot calls the Python backend directly. Python tracks document identity, resolves citations to source text and decides which claims to display. Groq models interpret approved page images, draft answers and review claims. The diagram follows a single-document question.

```mermaid
flowchart TD
    UI["Streamlit · upload and ask"] --> S["Python backend · session and guarded parsing"]
    S --> P["Native text, tables and OCR"]
    S -->|Visual consent| V["Groq · Qwen vision"]
    P --> C["Chunks with document, page and source layer"]
    V --> C
    C --> B["BM25 keyword search"]
    C --> D["MiniLM vectors · ChromaDB"]
    B --> R["Rank fusion and cross-encoder reranking"]
    D --> R
    R -->|Text consent| G["Groq · GPT-OSS draft from selected evidence"]
    G --> L["Python · validate schema and citations"]
    L -->|Valid| M["GPT-OSS claim review and local evidence checks"]
    L -->|Invalid| N["Withhold answer"]
    M -->|Insufficient support| N
    M -->|Approved scope| Y["Cited answer or labelled partial summary"]
```

### How a question becomes a cited answer

1. **Parse and index.** A separate process validates uploads, extracts native text and tables, and runs English OCR where needed. The chunker keeps headers with table rows where possible. The backend reads each temporary Chroma collection back to check indexed text and metadata against the original chunks.
2. **Retrieve and rerank.** BM25 targets exact identifiers. Dense search finds related wording. [RRF](src/retrieval/hybrid_retriever.py) sums `1 / (60 + rank)` across lists so the system can combine rankings with different score scales. A cross-encoder scores each question–passage pair.
3. **Select evidence.** Focused questions prioritize relevant passages. Overviews sample across pages. The backend verifies document, page and chunk identity before assigning passage IDs for the request.
4. **Draft and verify.** GPT-OSS returns structured output. A second call reviews each claim against its allowed evidence. Python rejects missing decisions, invalid references and unsupported numbers. Focused answers require support for every claim. Overviews can retain approved sections with a partial-summary label.

## Engineering challenges and decisions

| Failure mode | Design decision |
| --- | --- |
| A model paraphrases a quote or changes a date. | For overviews, the model selects excerpt IDs. [Python retrieves the original text](src/generation/evidence.py) and checks each section’s numbers against its own citations. |
| OCR reads an invoice ID differently from the embedded text and table. | [Typed extraction](src/extraction/structured.py) preserves each source layer, flags the conflict and leaves the field unset. Two matching copies cannot overrule the disagreement. |
| A readable PDF contains graphics that would trigger a vision call. | [Text-only processing](src/ingestion/guarded.py) uses embedded text and tables. An unreadable page blocks this mode. Visual analysis requires separate consent. |
| One document dominates the search results. | [Comparison retrieval](src/comparison.py) searches each document separately. The app reserves context space for every selected source and checks each passage against its document ID. |
| Invoice totals have different currencies. | For supported [invoice comparison questions](src/verification/totals.py), the model selects evidence and Python compares unambiguous totals with `Decimal`. Mixed currencies block ordering and conversion. |

## Multi-document intelligence

| Task | How the system handles it |
| --- | --- |
| Compare two résumés | Links each claim to the relevant candidate’s evidence. Review instructions distinguish explicit target roles from technical specializations. |
| Reconcile business records | Typed extraction links fields to pages. The local workspace compares an order, receipt and invoice for quantity and total discrepancies. |
| Evaluate against a rubric | Set up to seven criteria with weights totaling 100. Python computes weighted scores from reviewed ratings. Missing evidence leaves the affected score unset and blocks ranking. |

## Technology stack

| Layer | Implementation and responsibility |
| --- | --- |
| Application | Python 3.11, Streamlit and Pydantic for session workflows and typed model responses |
| Document processing | PyMuPDF, Tesseract and LangChain text splitters for extraction, OCR and chunking |
| Search | `rank-bm25`, Sentence Transformers `all-MiniLM-L6-v2` and ChromaDB for lexical and vector retrieval |
| Reranking | `cross-encoder/ms-marco-MiniLM-L-6-v2` for joint question–passage scoring |
| Inference | Groq via HTTPX, `qwen/qwen3.8-27b` for visual analysis and `openai/gpt-oss-120b` for drafting and review |
| Services and delivery | FastAPI and Uvicorn for the separate REST service, Docker for packaging, GitHub Actions for CI and Azure Container Apps for the pilot |

## Run V7.2 locally

From the repository root with Docker running, follow the [CI image build sequence](.github/workflows/ci.yml). These builds download dependencies and model weights. For generated answers, set `GROQ_API_KEY` in your shell before starting the container.

```bash
docker build -t document-platform:dev .
docker build -f deploy/uploads/ci-models.Dockerfile -t docai-models:ci .
docker build -f deploy/uploads/Dockerfile --build-arg BASE=docai-models:ci -t docai-uploads:ci .
docker build -f deploy/intelligence/Dockerfile --build-arg BASE=docai-uploads:ci -t docai-intelligence:ci .
docker run --rm -p 127.0.0.1:8501:8501 -e GROQ_API_KEY docai-intelligence:ci
```

Open `http://127.0.0.1:8501`. Use non-sensitive samples. Parsing, OCR and retrieval run on the application host. Text consent sends the question and selected passages to Groq. Visual consent separately permits sending page images.

Reproduce the retrieval benchmark with the same image, bundled examples and local models. This step runs offline without a provider key.

```bash
docker run --rm --network none docai-intelligence:ci python -m scripts.evaluate_user_retrieval
```

## Backend and API

The [Docker Compose stack](docker-compose.yml) exposes a separate [FastAPI service](api/main.py) with interactive docs at `http://127.0.0.1:8080/docs`. Reuse a private, random `X-Workspace` header of 32–128 characters across requests. The pilot runs its own session workflow and does not require this API.

| Route | Purpose |
| --- | --- |
| `POST /api/v1/documents/upload` | Submit a multipart file and receive a job ID with HTTP 202 |
| `GET /api/v1/jobs/{uid}` | Poll ingestion status before querying |
| `POST /api/v1/query` | Supply `document_name`, `question` and a mode such as `qa` or `summarize` |
| `GET /health` and `GET /ready` | Check process health and service readiness |

## Testing and reliability

[Automated tests in GitHub Actions](https://github.com/Naniyarram/ai-document-intelligence-system/actions/runs/53237354957) check whether the app retrieves relevant passages, rejects unsupported claims and keeps uploaded documents separate across browser sessions.

Regression cases include [swapped amounts and conflicting OCR](tests/test_v72.py), [unsupported date ranges in summaries](tests/test_summary_grounding.py) and [cross-document evidence checks](tests/test_v71_comparison.py).

## Deployment and source guide

The restricted Azure pilot runs a digest-pinned Docker image from Azure Container Registry with Microsoft Entra sign-in. It scales from zero to one replica. Session indexes are temporary and can disappear on a restart.

| Path | Responsibility |
| --- | --- |
| [`deploy/intelligence/`](deploy/intelligence/) | V7.2 Streamlit entry point, question UI and image |
| [`src/session_documents.py`](src/session_documents.py) | Session lifecycle, indexing and cleanup |
| [`src/ingestion/`](src/ingestion/) · [`src/chunking/`](src/chunking/) | Guarded parsing and passage construction |
| [`src/retrieval/`](src/retrieval/) · [`src/embeddings/`](src/embeddings/) | Hybrid ranking and vector search |
| [`src/generation/`](src/generation/) · [`src/verification/`](src/verification/) | Model contracts, evidence binding and release decisions |
| [`src/extraction/`](src/extraction/) · [`src/evaluation/`](src/evaluation/) | Typed fields and rubric scoring |

## Limits and next steps

The pilot accepts three files per session, up to 5 MiB each, 15 pages per PDF and three visual pages per document. Bounded retrieval can omit context. OCR can misread tables, and the same language model drafts and reviews answers. Check consequential decisions against the original documents.

**Planned evaluation.** Measure citation support and track both incorrect refusals and correct abstentions on human-labelled questions about real documents, including scanned tables and conflicting records.
