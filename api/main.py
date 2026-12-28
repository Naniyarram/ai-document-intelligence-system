import time
from uuid import uuid4
from src.telemetry import trace, record
# ─────────────────────────────────────────────────────────
# api/main.py — FastAPI REST API
#
# Run with: uvicorn api.main:app --reload
# ─────────────────────────────────────────────────────────

import sys
import os
from typing import Literal
from typing import Optional

# Add project root so imports work (same approach as ui/app.py)
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from fastapi import FastAPI, UploadFile, File, HTTPException, Depends, Header
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from config import Config

from src import jobs

app = FastAPI(
    title="Document Intelligence API",
    version="1.0.0",
    description="RAG pipeline for document Q&A",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def request_metrics(request, call_next):
    token = trace.set(uuid4().hex)
    started = time.perf_counter()
    outcome = "error"
    try:
        response = await call_next(request)
        response.headers["X-Request-ID"] = trace.get()
        if response.status_code < 400:
            outcome = "ok"
        return response
    finally:
        record("http", (time.perf_counter() - started) * 1000, outcome)
        trace.reset(token)


def workspace(x_workspace: str = Header(default="", max_length=128)):
    if os.getenv("REQUIRE_WORKSPACE") == "true" and len(x_workspace) < 32:
        raise HTTPException(401, "Workspace capability required")
    return x_workspace or "local"


class QueryRequest(BaseModel):
    question: str = Field(
        ..., min_length=1, max_length=4096, description="The question to ask"
    )
    document_name: str = Field(..., min_length=1, description="Which document to query")
    mode: Literal["qa", "extract", "summarize", "anomaly"] = Field(
        default="qa", description="Query mode: qa, extract, summarize, anomaly"
    )


class HealthResponse(BaseModel):
    status: str
    version: str


class QueryResponse(BaseModel):
    model: str | None = None
    provider: str | None = None
    reason: str | None = None
    answer: str
    sources: list
    entities: dict
    anomalies: list
    faithfulness: Optional[dict] = None
    context_chunks_used: Optional[int] = None
    retrieval: Optional[dict] = None
    retrieved_texts: Optional[list] = None


class DocumentListResponse(BaseModel):
    documents: list[str]


# ── Endpoints ─────────────────────────────────────────────


@app.get("/health", response_model=HealthResponse)
def health_check():
    return {"status": "ok", "version": "1.0.0"}


@app.get("/ready")
def ready():
    try:
        import chromadb

        jobs.redis.ping()
        jobs.root("health")
        chromadb.HttpClient(
            host=os.environ["CHROMA_HOST"],
            port=int(os.getenv("CHROMA_PORT", "8000")),
            ssl=os.getenv("CHROMA_SSL") == "true",
        ).heartbeat()
    except Exception:
        raise HTTPException(503, "Storage or queue unavailable")
    return {"status": "ready"}


@app.post("/api/v1/documents/upload", status_code=202)
def upload_document(file: UploadFile = File(...), scope=Depends(workspace)):
    data = file.file.read(Config.MAX_UPLOAD_MB * 1048576 + 1)
    try:
        if not os.getenv("CHROMA_HOST"):
            jobs.validate_file(file.filename or "", data)
            raise RuntimeError()
        return jobs.submit(scope, file.filename or "", data)
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    except Exception:
        raise HTTPException(503, "Ingestion service unavailable")


@app.get("/api/v1/jobs/{uid}")
def status(uid: str, scope=Depends(workspace)):
    for job in jobs.versions(scope):
        if job["id"] == uid:
            return job
    raise HTTPException(404, "Job not found")


@app.post("/api/v1/query", response_model=QueryResponse)
def query_document(req: QueryRequest, scope=Depends(workspace)):
    from pipeline import DocumentPipeline

    job = jobs.current(scope).get(req.document_name)
    if not job:
        raise HTTPException(404, "Document not found")
    try:
        result = DocumentPipeline().query(req.question, job["id"], req.mode)
        for source in result["sources"]:
            source["file"] = req.document_name
        return result
    except Exception:
        raise HTTPException(503, "Query unavailable")


@app.get("/api/v1/documents", response_model=DocumentListResponse)
def list_documents(scope=Depends(workspace)):
    return {"documents": list(jobs.current(scope))}


@app.delete("/api/v1/documents/{document_name}")
def delete_document(document_name: str, scope=Depends(workspace)):
    from pipeline import DocumentPipeline

    if document_name not in jobs.current(scope):
        raise HTTPException(404, "Document not found")
    pipe = DocumentPipeline()
    for job in jobs.versions(scope):
        if job["filename"] == document_name and job["state"] == "completed":
            pipe.remove_document(job["id"])
            jobs.save(
                jobs.root(scope) / (job["id"] + ".json"), dict(job, state="removed")
            )
    return {"detail": "Removed from index"}
