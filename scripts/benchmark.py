"""Run from the repository root with python -m scripts.benchmark."""

import json
import os
import argparse
import time
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pymupdf

from pipeline import Config, DocumentPipeline, HybridRetriever
from src.embeddings.embedder import LocalHashEmbeddingModel
from src.evaluation.metrics import measure, extraction_metrics
from src.extraction.structured import extract
from src.chunking.semantic_chunker import TextChunk
from src.ingestion.document_loader import DocumentPage


def visual(label, chart):
    with pymupdf.open() as doc:
        page = doc.new_page(width=540, height=140)
        page.insert_text((20, 50), label, fontsize=19)
        if chart:
            page.draw_rect((20, 70, 352, 95), fill=(0.1, 0.4, 0.8))
        return page.get_pixmap(matrix=pymupdf.Matrix(2, 2)).tobytes()


def run(fusion="legacy"):
    raw = Path("evaluation/cases.json").read_bytes()
    dataset = json.loads(raw)
    pipe = DocumentPipeline()
    rows = []
    # Never target the configured shared vector store from this evaluation.
    with patch.dict(os.environ):
        os.environ.pop("CHROMA_HOST", None)
        return evaluate(pipe, raw, dataset, rows, fusion)


def evaluate(pipe, raw, dataset, rows, fusion):
    with (
        TemporaryDirectory() as tmp,
        patch.object(Config, "CHROMA_DB_PATH", tmp),
        patch(
            "src.embeddings.embedder.Embedder._load_embedding_model",
            LocalHashEmbeddingModel,
        ),
        patch.object(HybridRetriever, "_load_reranker", return_value=None),
    ):
        pages = []
        for name, text in dataset["documents"].items():
            if name in {"chart", "scan"}:
                page = DocumentPage(
                    name,
                    0,
                    content_type="image",
                    image_bytes=visual(text, name == "chart"),
                )
                pipe.vlm.process(page, allow_vision=False)
                if not page.text:
                    raise RuntimeError("Tesseract with English data required")
            else:
                page = DocumentPage(
                    name,
                    0,
                    text=text,
                    content_type="table" if name == "table" else "text",
                )
            pages.append(page)
        chunks = pipe.chunker.chunk(pages)
        pipe.embedder.index(chunks, "benchmark")
        retriever = HybridRetriever(pipe.embedder, chunks)
        pipe.llm.client.enabled = False
        for kind, question, relevant, gold in dataset["cases"]:
            start = time.perf_counter()
            results = retriever.retrieve(question, "benchmark", top_k=3, fusion=fusion)
            response = pipe.llm.answer(question, results)
            latency = 1000 * (time.perf_counter() - start)
            ranked = [r["metadata"]["source_file"] for r in results]
            citations = [s["file"] for s in response["sources"]]
            values = measure(
                ranked,
                relevant,
                response["answer"],
                gold,
                citations,
                " ".join(r["text"] for r in results),
                3,
            )
            rows.append(
                dict(
                    case=kind,
                    ranked=ranked,
                    answer=response["answer"],
                    metrics=values,
                    latency_ms=latency,
                    citations=citations,
                )
            )
    metrics = {
        key: mean(r["metrics"][key] for r in rows if key in r["metrics"])
        for key in sorted(set.union(*(set(r["metrics"]) for r in rows)))
    }
    predictions = []
    for kind, text, expected in json.loads(Path("evaluation/fields.json").read_text()):
        record = extract(kind, [TextChunk(text, kind, 0)])
        predictions.append((expected, None if record["issues"] else record["fields"]))
    return dict(
        extraction=extraction_metrics(predictions),
        schema=1,
        dataset=sha256(raw).hexdigest(),
        model="local-fallback",
        provider="local",
        embedding="LocalHashEmbeddingModel/384",
        reranker=None,
        fusion=fusion,
        k=3,
        chunk=[Config.CHUNK_SIZE, Config.CHUNK_OVERLAP],
        candidates=[Config.BM25_TOP_K, Config.DENSE_TOP_K],
        versions={x: version(x) for x in ["chromadb", "rank-bm25", "pymupdf"]},
        latency_ms=mean(r["latency_ms"] for r in rows),
        metrics=metrics,
        results=rows,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--fusion", choices=["legacy", "rrf"], default="legacy")
    report = run(parser.parse_args().fusion)
    path = Path(f"artifacts/evaluation/local-v1-{time.time_ns()}.json")
    with path.open("x") as file:
        json.dump(report, file, indent=2)
    print(path, report["metrics"], report["latency_ms"])
