"""One in-memory Chroma client per replica. Only the session object holds document handles."""

import logging
import os
import time
import unicodedata
from contextlib import contextmanager
from dataclasses import replace
from threading import Lock, Thread
from uuid import uuid4

from pipeline import DocumentPipeline
from src.embeddings.embedder import Embedder
from src.ingestion.document_loader import DocumentPage
from src.ingestion.guarded import InvalidUpload, MAX_DOCS, check, parse
from src.retrieval.hybrid_retriever import HybridRetriever

TTL = min(3600, max(60, int(os.getenv("SESSION_TTL_SECONDS", "900"))))
MAX_COLLECTIONS = 24
model_lock = Lock()
parser_lock = Lock()


class MemoryEmbedder(Embedder):
    inference_batch_size = 4

    def _init_chroma(self):
        import chromadb
        from chromadb.config import Settings

        return chromadb.EphemeralClient(settings=Settings(anonymized_telemetry=False))

    def index(self, chunks, collection_name):
        # Session IDs are fresh UUIDs. Publish only after an exact read-back.
        super().index(chunks, collection_name)
        collection = self.chroma_client.get_collection(collection_name, embedding_function=None)
        stored = collection.get(include=["documents", "metadatas"])
        expected = {f"{collection_name}_chunk_{i}": chunk for i, chunk in enumerate(chunks)}
        for key, text, meta in zip(stored["ids"], stored["documents"], stored["metadatas"], strict=True):
            chunk = expected.pop(key, None)
            check(chunk is not None and text == chunk.text and meta == chunk.to_metadata_dict(),
                  "Stored passage or source information did not match. Document withheld.")
        check(not expected, "Some passages were missing from the index. Document withheld.")
        return len(chunks)

    def dense_search(self, query, collection_name, top_k=None):
        hits = super().dense_search(query, collection_name, top_k)
        check(hits, "The document index is unavailable. No answer released.")
        return hits


@contextmanager
def upload_stage(stage, *, preserve=()):
    try:
        yield
    except (InvalidUpload, *preserve):
        raise
    except Exception as exc:
        logging.getLogger(__name__).error("Upload stopped stage=%s error=%s", stage, type(exc).__name__)
        raise InvalidUpload(f"Processing stopped during {stage}. Document was not added.") from None


@contextmanager
def exclusive():
    check(
        model_lock.acquire(timeout=4),
        "Another file is processing. Please try again shortly.",
    )
    try:
        yield
    finally:
        model_lock.release()


class Resources:
    def __init__(self):
        self.encoder = None
        self.reranker = None
        self.sessions = {}
        self.pending = set()

    def models(self):
        if self.encoder is None:
            from sentence_transformers import SentenceTransformer, CrossEncoder
            from torch.nn import Sigmoid

            encoder = MemoryEmbedder()
            ranker = HybridRetriever(encoder, []).reranker
            if not isinstance(encoder.model, SentenceTransformer) or not isinstance(
                ranker, CrossEncoder
            ):
                raise RuntimeError("Required local models unavailable")
            # The context cutoff compares ratios. Override the checkpoint's output
            # activation once, since some MS MARCO checkpoints return raw logits.
            if hasattr(ranker, "activation_fn"):
                ranker.activation_fn = Sigmoid()
            elif hasattr(ranker, "default_activation_function"):
                ranker.default_activation_function = Sigmoid()
            else:
                raise RuntimeError("Unsupported reranker activation API")
            self.encoder, self.reranker = encoder, ranker
        return self.encoder

    def discard(self, uid):
        self.pending.add(uid)
        self.cleanup()

    def cleanup(self):
        if not self.pending:
            return
        client = self.encoder.chroma_client
        try:
            existing = {c.name for c in client.list_collections()}
            for uid in list(self.pending):
                for name in (uid, self.encoder._staging_collection_name(uid)):
                    if name in existing:
                        client.delete_collection(name)
                self.pending.remove(uid)
        except Exception:
            # Retry during the next sweep. Keep failed removals in the capacity count.
            import logging

            logging.warning("Vector removal deferred")

    def sweep(self):
        for session in list(self.sessions.values()):
            if time.monotonic() - session.last_used >= TTL:
                session.clear()
        self.cleanup()

    def run(self):
        while True:
            time.sleep(30)
            with model_lock:
                self.sweep()


resources = Resources()


def start_sweeper():
    Thread(target=resources.run, name="expire-documents", daemon=True).start()


def chunk_inputs(pages, limit=1000):
    """Keep delimited rows with their heading without joining unrelated tables."""
    for page in pages:
        # Keep independent extraction layers out of each other's citations.
        native_end = page.metadata.get("native_end")
        vision_start = page.metadata.get("vision_start")
        if native_end is not None or vision_start is not None:
            meta = page.metadata.copy()
            meta.pop("native_end", None)
            meta.pop("vision_start", None)
            if native_end:
                original = dict(meta, layer="native", ocr=False, vision=False)
                yield from chunk_inputs([replace(page, text=page.text[:native_end], metadata=original)], limit)
            meta.pop("table_spans", None)
            ocr = page.text[native_end or 0:vision_start].strip()
            if ocr:
                yield replace(page, text=ocr, content_type="text", metadata=dict(meta, layer="ocr", vision=False))
            if vision_start is not None:
                yield replace(page, text=page.text[vision_start:].strip(), content_type="text",
                              metadata=dict(meta, layer="vision", ocr=False))
            continue
        spans = page.metadata.get("table_spans")
        if spans:
            metadata = page.metadata.copy()
            del metadata["table_spans"]
            page = replace(page, metadata=metadata)
            cursor = 0
            for start, end in spans:
                check(cursor <= start < end <= len(page.text), "Invalid table location.")
                narrative = page.text[cursor:start].strip()
                if narrative:
                    yield replace(page, text=narrative, content_type="text")
                grid = replace(page, text=page.text[start:end], content_type="table",
                               metadata=dict(metadata, layer="table"))
                yield from chunk_inputs([grid], limit)
                cursor = end
            if page.text[cursor:].strip():
                yield replace(page, text=page.text[cursor:].strip(), content_type="text")
            continue
        if len(page.text) <= limit or page.content_type not in ("table", "spreadsheet_row"):
            yield page
            continue
        lines = page.text.splitlines()
        start = 0
        while start < len(lines):
            columns = lines[start].count("|")
            end = start + 1
            while end < len(lines) and lines[end].count("|") == columns:
                end += 1
            group = lines[start:end]
            if not columns or len(group) < 2 or any(len(r) > limit // 2 for r in group):
                yield replace(page, text="\n".join(group), content_type="text",
                              metadata=dict(page.metadata, is_table=True))
            else:
                # Retain the actual column names on every group of complete rows.
                header = group[0]
                batch = [header]
                for row in group[1:]:
                    if len(batch) > 1 and len("\n".join(batch)) + len(row) + 1 > limit:
                        yield replace(page, text="\n".join(batch))
                        batch = [header]
                    batch.append(row)
                yield replace(page, text="\n".join(batch))
            start = end


class Workspace(DocumentPipeline):
    def __init__(self, pool=resources):
        super().__init__()
        self.owner = uuid4().hex
        self.pool = pool
        self.last_used = time.monotonic()
        self.expired = False
        self.results, self.records, self.reviews = {}, {}, {}

    def touch(self):
        if self.expired or time.monotonic() - self.last_used >= TTL:
            self.clear()
            raise InvalidUpload("Session expired. Open a document to start again.")
        self.last_used = time.monotonic()

    def clear(self):
        self.expired = True
        self.pool.sessions.pop(self.owner, None)
        for uid in list(self.collection_ids.values()):
            self.pool.discard(uid)
        for group in (
            self.collection_ids,
            self.all_chunks,
            self.indexed_documents,
            self.results,
            self.records,
            self.reviews,
        ):
            group.clear()
        self.reset_conversation()

    def check_slot(self, name):
        self.touch()
        check(len(self.collection_ids) < MAX_DOCS, "Document limit reached. Clear the session first.")
        # Distinct Unicode spellings and case-only differences are ambiguous in the selector.
        label = unicodedata.normalize("NFC", name).casefold()
        check(
            all(unicodedata.normalize("NFC", n).casefold() != label for n in self.collection_ids),
            "That filename is already open. Rename the new file or clear the session.",
        )
        used = sum(len(w.collection_ids) for w in self.pool.sessions.values())
        check(used + len(self.pool.pending) < MAX_COLLECTIONS, "The demo is busy. Try again later.")

    def upload(self, name, mime, data, progress=lambda message: None, *, vision=None, native_only=False):
        with exclusive():
            self.pool.sweep()
            self.check_slot(name)
        # The parser is isolated. Don't block other sessions during OCR or a provider call.
        use_vision = not native_only and (vision is not None or os.getenv("SESSION_AI") == "1")
        progress("Checking file and reading document pages.")
        # Bound native parser memory separately from model inference.
        check(parser_lock.acquire(timeout=4), "Another upload is processing. Please retry shortly.")
        try:
            with upload_stage("document extraction"):
                if native_only:
                    prepared = parse(name, mime, data, native_only=True)
                else:
                    prepared = parse(name, mime, data, previews=use_vision)
        finally:
            parser_lock.release()
        if use_vision:
            for page in prepared:
                if page["metadata"].get("ocr") or "image_bytes" in page:
                    check(vision is not None, "Visual analysis is required for this file.")
                    check("image_bytes" in page, "Missing visual preview.")
                    progress("Verifying visual evidence.")
                    # The offline upload image has no Groq provider.
                    from src.generation.model_pair import InferenceError

                    with upload_stage("visual analysis", preserve=(InferenceError,)):
                        vision(page)
                    check(page["metadata"].get("vision"), "Missing visual analysis.")
            check(
                sum(len(p["text"]) for p in prepared) <= 60000, "Too much visual text."
            )
        with exclusive():
            self.pool.sweep()
            # Another upload may have used the last slot while this file was parsing.
            self.check_slot(name)
            uid = uuid4().hex
            pages = [DocumentPage(uid, **p) for p in prepared]
            progress("Splitting the document into searchable passages.")
            with upload_stage("passage splitting"):
                chunks = self.chunker.chunk(list(chunk_inputs(pages)))
                check({c.page_number for c in chunks} == {p.page_number for p in pages},
                      "A source page was lost during passage splitting. Document withheld.")
                check(all(c.source_file == uid and c.chunk_index == i and c.text.strip()
                          for i, c in enumerate(chunks)), "Invalid passage identity. Document withheld.")
            check(0 < len(chunks) <= 128, "Use a shorter document with readable text.")
            progress("Generating embeddings and indexing the passages.")
            with upload_stage("local model initialization"):
                self._embedder = self.pool.models()
            try:
                with upload_stage("embedding and index verification"):
                    indexed = self.embedder.index(chunks, uid)
                    check(indexed == len(chunks), "Indexing did not finish. Document withheld.")
            except BaseException:
                self.pool.discard(uid)
                raise
            # Both Chroma and BM25 retain the same opaque ID until after rank fusion.
            self.all_chunks[name] = chunks
            self.collection_ids[name] = uid
            self.indexed_documents[name] = {
                "pages": len(pages),
                "chunks": indexed,
                "ocr": sum(p.metadata.get("ocr", False) for p in pages),
                "visual_skipped": any(p.metadata.get("visual_skipped") for p in pages),
                "visuals": sum(bool(p.metadata.get("vision")) for p in pages),
                "tables": sum(
                    p.content_type in ("table", "spreadsheet_row")
                    or p.metadata.get("is_table", False)
                    for p in pages
                ),
            }
            self.pool.sessions[self.owner] = self
            self.last_used = time.monotonic()
            return self.indexed_documents[name]

    def query(self, question, collection_name, mode="qa"):
        if os.getenv("SESSION_AI") == "1":
            raise InvalidUpload("Use the verified document question workflow.")
        # The public question view already holds model_lock.
        self.touch()
        check(collection_name in self.collection_ids, "Select an open document.")
        check(0 < len(question.strip()) <= 320, "Use a short question.")
        uid = self.collection_ids[collection_name]
        chunks = self.all_chunks[collection_name]
        retriever = HybridRetriever(self.embedder, chunks, reranker=self.pool.reranker)
        hits = retriever.retrieve(question, uid, top_k=5, fusion="rrf")
        check(hits and all("reranker_score" in h for h in hits), "Search unavailable.")
        for hit in hits:
            hit["metadata"]["source_file"] = collection_name
        answer = self.llm._build_grounded_fallback_answer(question, hits, mode)
        # Cite only lines that were actually selected. Never generate an unsupported answer.
        excerpts = []
        sources = []
        for line in answer.splitlines():
            if not line.startswith("• "):
                continue
            quote = line[2:].removesuffix("...").strip()
            match = next((hit for hit in hits if quote and quote in hit["text"]), None)
            if match:
                page = match["metadata"]["page_number"]
                excerpts.append(f"• {quote}  [Page {page + 1}]")
                sources.append(match)
        return dict(
            answer="\n".join(excerpts),
            sources=self.llm._extract_sources(sources),
            model="local-fallback",
            reason="disabled",
            retrieval={"ranked_passages": len(hits), "cited_excerpts": len(excerpts)},
        )
