"""Regression tests for independent claim reviews and extraction boundaries."""
from types import SimpleNamespace

import pymupdf
import pytest

from src.chunking.semantic_chunker import TextChunk
from src.extraction.structured import extract
from src.generation import evidence
from src.generation.model_pair import InferenceError
from src.ingestion.guarded import InvalidUpload, parse
from src.session_documents import DocumentPage, chunk_inputs
from src.verification import validator
from tests.test_pdf_processing import mixed_invoice


def reviewed(monkeypatch, refs, answer="Tax: INR 6.12. Grand total: INR 40.12.", decision="supported"):
    quotes = ["Tax: INR 6.12", "Grand total: INR 40.12"]
    rows = [dict(document="bill.pdf", document_id="uid", page=i, text=q, chunk_index=i - 1, visual=False)
            for i, q in enumerate(quotes, 1)]
    draft = evidence.Draft(status="supported", answer=answer, explanation="The amounts are itemized.",
                           values=["INR 6.12"], citations=[dict(passage=i, quote=q) for i, q in enumerate(quotes, 1)])
    monkeypatch.setattr(evidence, "passages", lambda *args: rows)

    def generate(model, prompt, context, schema, history):
        history.append({"schema": schema.__name__})
        assert schema is evidence.Draft
        return draft

    def review(model, prompt, context, schema, history):
        assert schema is validator.AnswerReview
        assert [x["text"] for x in context["claims"]][-1] == "INR 6.12"
        history.append({"schema": schema.__name__})
        return schema(grounded=True, addresses_question=True, covers_documents=True, decisions=[
            dict(claim_id=i, evidence_ids=ids, decision=decision if i == 1 else "supported")
            for i, ids in enumerate(refs, 1)])

    monkeypatch.setattr(evidence, "ask_model", generate)
    monkeypatch.setattr(validator, "ask_model", review)
    pipe = SimpleNamespace(collection_ids={"bill.pdf": "uid"}, touch=lambda: None)
    return evidence.answer(pipe, ["bill.pdf"], "What are the tax and total?", [])


def test_review_binds_each_sentence_and_value(monkeypatch):
    result = reviewed(monkeypatch, [[1], [2], [1, 2], [1]])
    assert result.section_sources == [[1, 2]]
    assert [c.sources for c in result.claims] == [[1], [2], [1, 2], [1]]
    assert result.value_sources == [[1]] and result.explanation_sources == [1, 2]
    assert [s.page for s in result.sources] == [1, 2]


@pytest.mark.parametrize("refs", [
    [[2], [1], [1, 2], [1]], [[1], [2], [1, 2], [2]], [[1, 1], [2], [1], [1]],
    [[1], [2], [3], [1]], [[], [2], [1], [1]], [[1], [2], [1]],
])
def test_review_cannot_borrow_numbers_or_omit_decisions(monkeypatch, refs):
    with pytest.raises(InferenceError):
        reviewed(monkeypatch, refs)


def test_failed_decision_overrides_positive_global_flags(monkeypatch):
    with pytest.raises(InferenceError, match="review rejected"):
        reviewed(monkeypatch, [[], [2], [1], [1]], decision="unsupported")


def test_exact_wording_cannot_be_invented(monkeypatch):
    with pytest.raises(InferenceError, match="Quoted wording"):
        reviewed(monkeypatch, [[1], [1, 2], [1]], answer='The fee is "non-refundable".')


def test_multiple_amounts_in_one_quote_do_not_justify_swapped_labels():
    quote = "Subtotal ₹34 Tax @18% ₹6.12 Grand Total | | ₹40.12"
    validator.check_amount_links("Tax: INR 6.12", [quote])
    with pytest.raises(InferenceError):
        validator.check_amount_links("Grand Total: ₹6.12", [quote])
    with pytest.raises(InferenceError):
        validator.check_amount_links("Grand Total: USD 40.12", [quote])


def test_mixed_pdf_can_use_only_embedded_text():
    page, = parse("item.pdf", "", mixed_invoice(), native_only=True)
    assert page["metadata"]["visual_skipped"] and not page["metadata"]["ocr"]
    assert "image_bytes" not in page
    parts = list(chunk_inputs([DocumentPage("id", **page)]))
    assert any(p.metadata.get("layer") == "table" and "INR 11.00" in p.text for p in parts)


def test_native_only_cannot_skip_an_unreadable_page():
    with pymupdf.open() as doc:
        doc.new_page().insert_text((25, 40), "Agreement")
        doc.new_page().draw_rect((100, 100, 230, 200))
        with pytest.raises(InvalidUpload, match="Page 2"):
            parse("report.pdf", "", doc.tobytes(), native_only=True)


def test_corroborating_table_cannot_outvote_conflicting_ocr():
    chunks = [TextChunk(f"Invoice number: {value}", "doc", 0, chunk_index=i, metadata={"layer": layer})
              for i, (layer, value) in enumerate([("native", "V23"), ("table", "V23"), ("ocr", "V28")])]
    record = extract("invoice", chunks)
    assert record["fields"]["identifier"] is None
    assert record["issues"] == ["conflicting identifier"]
    assert [(e["layer"], e["chunk_index"]) for e in record["evidence"]["identifier"]] == [
        ("native", 0), ("table", 1), ("ocr", 2)]


@pytest.mark.parametrize("kind", ["invoice", "receipt", "order"])
def test_table_amounts_and_quantity(kind):
    chunk = TextChunk("Item | Qty | Amount\nService | 2 | INR 20\n"
                      "Subtotal INR 20\nGST @10% INR 2\nTotal INR 22", "doc", 0, metadata={"layer": "table"})
    record = extract(kind, [chunk])
    assert not record["issues"]
    assert [record["fields"][k] for k in ("subtotal", "tax", "total", "quantity")] == ["20", "2", "22", "2"]
    chunk.text = chunk.text.replace("Subtotal", "Other | 3 | INR 4\nSubtotal").replace("INR 22", "INR 24")
    record = extract(kind, [chunk])
    assert record["fields"]["quantity"] is None
    assert "subtotal and tax do not reconcile to total" in record["issues"]


def test_empty_trailing_cell_offsets_are_in_bounds(tmp_path, monkeypatch):
    from src.ingestion import guarded

    path = tmp_path / "document.pdf"
    path.write_bytes(mixed_invoice())
    table = SimpleNamespace(extract=lambda: [["Item", "Quantity"], ["Service", None]])
    monkeypatch.setattr(guarded, "pdf_tables", lambda page: [table])
    monkeypatch.setenv("PDF_NATIVE_ONLY", "1")
    page, = guarded.read_pages(path, "pdf")
    start, end = page["metadata"]["table_spans"][0]
    assert end == len(page["text"])
    assert page["text"][start:end].endswith("Service |")
    assert any(p.metadata.get("layer") == "table" for p in chunk_inputs([DocumentPage("uid", **page)]))


def test_display_hides_repeated_values_and_collapses_diagnostics(monkeypatch):
    from streamlit.testing.v1 import AppTest
    from deploy.intelligence import questions

    result = reviewed(monkeypatch, [[1], [2], [1, 2], [1]])
    monkeypatch.setattr(questions, "tested_result", result, raising=False)
    app = AppTest.from_string("""
from deploy.intelligence import questions
questions.display("What are the charges?", questions.tested_result)
questions.show_receipts([dict(provider="groq", requested="model", http=200,
                              schema="AnswerReview", validated=True)])
""").run()
    assert not app.exception
    assert all(c.value != "Extracted values" for c in app.caption)
    assert any(e.label == "Claim citations" for e in app.expander)
    diagnostics, = [e for e in app.expander if e.label == "Technical diagnostics"]
    assert "AnswerReview" in diagnostics.text[0].value
    assert "Tax: INR 6.12. [E1]" in [t.value for t in app.text]
