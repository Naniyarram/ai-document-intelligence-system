"""Parser regression and adversarial evidence tests. No live provider requests."""

from types import SimpleNamespace

import pymupdf
import pytest

from scripts.check_user_documents import fixtures
from src.chunking.semantic_chunker import TextChunk
from src.generation import evidence as rag
from src.ingestion.guarded import InvalidUpload, parse
from src.retrieval.hybrid_retriever import HybridRetriever
from src.session_documents import Workspace


@pytest.fixture(scope="module")
def files():
    return fixtures()[0]


@pytest.mark.parametrize("name,terms", [
    ("resume.pdf", ["Airflow", "Larch College"]),
    ("notes.pdf", ["Willow Bridge"]),
    ("research.pdf", ["Air quality", "Methods", "Results", "Rainfall"]),
    ("plan.md", ["Workshop", "Cedar Hall"]),
])
def test_digital_documents_do_not_require_vision(files, name, terms):
    pages = parse(name, "", files[name], previews=True)
    assert [p["page_number"] for p in pages] == list(range(len(terms)))
    for page, term in zip(pages, terms):
        assert term in page["text"] and "image_bytes" not in page


def test_table_and_chart_keep_digital_text_and_visual_page(files):
    page, = parse("report.pdf", "", files["dashboard.pdf"], previews=True)
    assert page["page_number"] == 0 and page["image_bytes"].startswith(b"\xff\xd8")
    assert "May" in page["text"] and "180" in page["text"] and "April" in page["text"]


def test_blank_page_preserves_following_page_number():
    with pymupdf.open() as pdf:
        pdf.new_page()
        pdf.new_page().insert_text((55, 55), "Discussion")
        page, = parse("paper.pdf", "", pdf.tobytes(), previews=True)
        assert page["page_number"] == 1
        locked = pdf.tobytes(encryption=pymupdf.PDF_ENCRYPT_AES_256, owner_pw="owner", user_pw="user")
        with pytest.raises(InvalidUpload, match="Password-protected"):
            parse("paper.pdf", "", locked)


def test_empty_pdf_and_invalid_markdown():
    with pymupdf.open() as pdf:
        pdf.new_page()
        with pytest.raises(InvalidUpload, match="readable"):
            parse("empty.pdf", "", pdf.tobytes(), previews=True)
    for data in [b"", b"   ", b"\xff\x00", b"%PDF-document"]:
        with pytest.raises(InvalidUpload):
            parse("REPORT.MARKDOWN", "text/markdown", data)


def test_duplicate_alias_rejected_before_external_processing():
    w = Workspace()
    w.collection_ids["Résumé.pdf"] = "original"
    with pytest.raises(InvalidUpload, match="already open"):
        w.upload("RE\u0301SUMÉ.PDF", "", b"bad", vision=lambda _: pytest.fail("unexpected call"))
    assert list(w.collection_ids.values()) == ["original"]


def test_small_index_fuses_only_real_matches():
    chunks = [TextChunk("Languages: Python, SQL.", "doc", 1)]
    retriever = HybridRetriever(None, chunks, reranker=object())
    assert retriever._bm25_search("Python?", 2)
    assert not retriever._bm25_search("French?", 2)
    hits = retriever._bm25_search("SQL", 2)
    assert len(retriever._rrf(hits, hits)) == 1


def workspace():
    return SimpleNamespace(
        touch=lambda: None, collection_ids={"resume.pdf": "uid-1", "report.pdf": "uid-2"},
        all_chunks={name: [TextChunk("Tools: SQL and Python", uid, 1)]
                    for name, uid in (("resume.pdf", "uid-1"), ("report.pdf", "uid-2"))},
        pool=SimpleNamespace(reranker=object()),
    )


@pytest.mark.parametrize("bad", ["document_id", "page_number", "chunk_index", "text", None])
def test_provenance_is_checked_before_building_context(monkeypatch, bad):
    w = workspace()
    hit = dict(text="Tools: SQL and Python", metadata=dict(
        document_id="uid-1", source_file="resume.pdf", page_number=1, chunk_index=0))
    if bad == "text":
        hit["text"] = "SQL"
    elif bad:
        hit["metadata"][bad] = "uid-2" if bad == "document_id" else 7
    monkeypatch.setattr(rag, "search", lambda *a, **kw: [hit])
    if bad:
        with pytest.raises(InvalidUpload):
            rag.passages(w, ["resume.pdf"], "Skills?")
    else:
        row, = rag.passages(w, ["resume.pdf"], "Skills?")
        assert row["document_id"] == "uid-1" and row["page"] == 2 and row["chunk_index"] == 0


def draft(passage=1, quote="Tools: SQL and Python"):
    return rag.Draft(status="supported", answer="SQL and Python", explanation="Listed tools.",
                     values=["SQL", "Python"], citations=[dict(passage=passage, quote=quote)])


@pytest.mark.parametrize("bad,reason", [
    (draft(11), "unknown passage ID"),
    (draft(2), "quote belongs to a different passage"),
    (draft(1, "PRIVATE_REJECTED"), "quote is not a verbatim excerpt"),
])
def test_resume_redraft_is_bounded_and_reviewed(monkeypatch, bad, reason):
    rows = [dict(document="resume.pdf", document_id="uid-1", chunk_index=i, page=i + 1,
                 text=text, visual=False) for i, text in enumerate(
                    ["Experience. Tools: SQL and Python", "Education: Larch College"])]
    monkeypatch.setattr(rag, "passages", lambda *a: rows)
    seen = []
    def respond(model, prompt, context, schema, history):
        seen.append((prompt, context))
        history.append({"schema": schema.__name__})
        if schema.__name__ == "AnswerReview":
            assert context["passages"][0] == dict(document="A", passage=1, text=rows[0]["text"])
            assert context["evidence"] == [dict(evidence_id=1, passage=1, quote="Tools: SQL and Python")]
            return schema(grounded=True, covers_documents=True, addresses_question=True, decisions=[
                dict(claim_id=c["claim_id"], decision="supported", evidence_ids=[1])
                for c in context["claims"]])
        return bad if len(seen) == 1 else draft()
    monkeypatch.setattr(rag, "ask_model", respond)
    monkeypatch.setattr("src.verification.validator.ask_model", respond)
    history = []
    result = rag.answer(workspace(), ["resume.pdf"], "Tools?", history)
    assert history[0]["reason"] == reason and history[0]["grounded"] is False
    assert seen[0][1] == seen[1][1] and len(seen) == 3
    assert result.sources[0].document_id == "uid-1"
    assert "PRIVATE_REJECTED" not in repr((history, seen))
    assert "resume.pdf" not in repr(seen)


def test_two_unverified_quotes_release_nothing(monkeypatch):
    history = []
    def reject(model, prompt, context, schema, receipts):
        assert schema is rag.Draft
        receipts.append({})
        return draft(1, "SQL ... Python")
    monkeypatch.setattr(rag, "ask_model", reject)
    with pytest.raises(rag.PassageCitationError):
        rag.checked_draft("tools?", {}, [dict(text="SQL and Python")], ["x"], history)
    assert len(history) == 2 and all(r["grounded"] is False for r in history)


def test_context_selection_respects_question_scope():
    hits = [dict(reranker_score=s, metadata={"page_number": p})
            for p, s in [(1, 0.87), (1, 0.8), (4, 0.025), (3, 0.003)]]
    assert rag.select_context(hits, "Where did the author study?", 3) == hits[:2]
    assert rag.select_context(hits, "Give a summary.", 3) == [hits[0], hits[2], hits[3]]
