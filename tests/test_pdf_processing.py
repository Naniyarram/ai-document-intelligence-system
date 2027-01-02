"""Exercise the session boundary. No user files or network requests."""
from io import BytesIO
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pymupdf
import pytest
from PIL import Image

from scripts.check_user_documents import pdf_bytes
from src.chunking.semantic_chunker import TextChunk
from src.extraction.structured import extract
from src.generation.model_pair import InferenceError
from src.ingestion.document_loader import DocumentPage
from src.ingestion.guarded import InvalidUpload, parse
from src.session_documents import MemoryEmbedder, Resources, Workspace, chunk_inputs, upload_stage


def test_local_upload_stages_do_not_import_inference(monkeypatch, caplog):
    monkeypatch.setitem(sys.modules, "src.generation.model_pair", None)
    with upload_stage("document extraction"):
        assert parse("notice.txt", "text/plain", b"Invoice total: 42.00")
    with pytest.raises(InvalidUpload, match="passage splitting"):
        with upload_stage("passage splitting"):
            raise RuntimeError("private input")
    assert "private input" not in caplog.text


def mixed_invoice():
    with pymupdf.open() as doc:
        page = doc.new_page()
        page.insert_text((45, 45), "Tax invoice\nInvoice number: TEST-48")
        for x in [45, 230, 310, 390, 520]:
            page.draw_line((x, 100), (x, 250))
        for y in [100, 150, 200, 250]:
            page.draw_line((45, y), (520, y))
        for y, row in zip([118, 168, 218], [
            ("Description", "Quantity", "Unit", "Amount"),
            ("Booking charge\nincluding tax", "2", "5.50", "11.00"),
            ("Grand Total", "", "", "INR 11.00"),
        ]):
            for x, cell in zip([50, 235, 315, 395], row):
                page.insert_text((x, y), cell)
        page.insert_text((45, 320), "Payment received\nReference retained by issuer.")
        stamp = BytesIO()
        Image.new("RGB", (150, 150), "blue").save(stamp, "PNG")
        page.insert_image((390, 350, 510, 470), stream=stamp.getvalue())
        return doc.tobytes()


@pytest.fixture(scope="module")
def visual_page():
    page, = parse("sample.pdf", "application/pdf", mixed_invoice(), previews=True)
    assert page["image_bytes"].startswith(b"\xff\xd8") and page["metadata"]["ocr"]
    assert "Booking charge including tax | 2 | 5.50 | 11.00" in page["text"]
    assert "Grand Total |  |  | INR 11.00" in page["text"]
    return page


def test_mixed_invoice_cell_boundaries(visual_page):
    page = DocumentPage("private-id", **visual_page)
    parts = list(chunk_inputs([page], limit=230))
    assert all(p.page_number == 0 and p.source_file == "private-id" for p in parts)
    assert all("table_spans" not in p.metadata for p in parts)
    assert any("Grand Total |  |  | INR 11.00" in p.text and p.content_type == "table" for p in parts)


def test_equal_width_grids_never_share_a_header():
    a = "Region | Volume\n" + "Northern zone | 90\n" * 20
    b = "Item | Cost\n" + "Steel unit | 22\n" * 20
    text = a + "\n" + b
    spans = [(0, len(a)), (len(a) + 1, len(text))]
    page = DocumentPage("uid", 2, text=text, content_type="table", metadata={"table_spans": spans})
    parts = list(chunk_inputs([page], limit=100))
    assert len(parts) > 2
    assert all(p.text.startswith("Item | Cost") for p in parts if "Steel unit" in p.text)
    assert all("Northern" not in p.text for p in parts if "Steel unit" in p.text)
    assert sum(p.text.count("Steel unit") for p in parts) == 20


def test_unreadable_visual_page_cannot_silently_disappear():
    with pymupdf.open() as doc:
        doc.new_page().insert_text((25, 40), "Contract terms")
        doc.new_page().draw_rect((100, 100, 230, 200))
        with pytest.raises(InvalidUpload, match="visual page 2"):
            parse("report.pdf", "", doc.tobytes())


@pytest.mark.parametrize("kind", ["invoice", "order", "receipt"])
def test_labelled_totals_keep_raw_evidence(kind):
    row = "Grand Total |  |  | ₹1,250.30"
    record = extract(kind, [TextChunk(row, "doc", 2)])
    assert record["fields"]["total"] == "1250.30"
    assert record["evidence"]["total"] == [
        dict(file="doc", field="total", page=2, raw="₹1,250.30", chunk_index=0, layer="native")
    ]


@pytest.mark.parametrize("line", [
    "Grand Total | 11.20 | 16.80", "Grand Total 13.67 pending",
    "Subtotal 15", "Total expenses 20", "Grand Total USD 12.10\nTotal INR 12.10",
    "Total INR 12.00\nGrand Total INR 16.00",
])
def test_ambiguous_amount_does_not_become_total(line):
    assert extract("invoice", [TextChunk(line, "doc", 0)])["fields"]["total"] is None


def test_visual_block_is_not_reported_as_indexing(visual_page, monkeypatch, caplog):
    monkeypatch.setattr("src.session_documents.parse", lambda *a, **kw: [visual_page])
    pool = Resources()
    pool.models = Mock()
    w = Workspace(pool)
    for exc in [RuntimeError("private input"), InferenceError("Vision service unavailable")]:
        vision = Mock(side_effect=exc)
        with pytest.raises((InvalidUpload, InferenceError)) as caught:
            w.upload("private.pdf", "", b"", vision=vision)
        assert "visual analysis" in str(caught.value) or caught.value is exc
        assert "private" not in str(caught.value) + caplog.text
        vision.assert_called_once()
    assert "stage=visual analysis" in caplog.text
    pool.models.assert_not_called()
    assert not w.collection_ids and not pool.sessions


@pytest.mark.parametrize("fault", ["missing", "wrong_page", "wrong_document", "wrong_text", "duplicate"])
def test_session_index_requires_complete_readback(fault, monkeypatch):
    encoder = object.__new__(MemoryEmbedder)
    encoder.chroma_client = Mock()
    chunk = TextChunk("Terms", "uid", 0)
    monkeypatch.setattr("src.embeddings.embedder.Embedder.index", lambda *a: 1)
    saved = dict(ids=["uid_chunk_0"], documents=["Terms"], metadatas=[chunk.to_metadata_dict()])
    if fault == "missing":
        saved = {k: [] for k in saved}
    if fault == "wrong_page":
        saved["metadatas"][0]["page_number"] = 4
    if fault == "wrong_document":
        saved["metadatas"][0]["source_file"] = "unrelated"
    if fault == "wrong_text":
        saved["documents"][0] = "altered"
    if fault == "duplicate":
        saved = {k: v * 2 for k, v in saved.items()}
    encoder.chroma_client.get_collection.return_value.get.return_value = saved
    with pytest.raises(InvalidUpload, match="withheld"):
        encoder.index([chunk], "uid")


def test_failed_write_preserves_other_uploads_and_removes_failed_id(monkeypatch, caplog):
    pool = Resources()
    pool.discard = Mock()
    pool.encoder = SimpleNamespace(index=Mock(side_effect=[1, RuntimeError("sensitive text"), 1]))
    w = Workspace(pool)
    data = pdf_bytes([("Contract", "Renewal requires written notice.")])
    w.upload("first.pdf", "", data)
    uid = w.collection_ids["first.pdf"]
    with pytest.raises(InvalidUpload, match="embedding and index verification") as caught:
        w.upload("next.pdf", "", data)
    assert "sensitive" not in str(caught.value) + caplog.text
    assert w.collection_ids == {"first.pdf": uid} and "next.pdf" not in w.all_chunks
    pool.discard.assert_called_once_with(pool.encoder.index.call_args.args[1])
    w.upload("next.pdf", "", data)
    assert len(set(w.collection_ids.values())) == 2
    w.clear()
    assert not pool.sessions


def test_missing_chunked_page_stops_before_index(monkeypatch):
    pool = Resources()
    pool.models = Mock()
    w = Workspace(pool)
    split = w.chunker.chunk
    monkeypatch.setattr(w.chunker, "chunk", lambda pages: split(pages[:1]))
    with pytest.raises(InvalidUpload, match="source page"):
        w.upload("order.pdf", "", pdf_bytes([("Order", "Shipping"), ("Terms", "Due on delivery")]))
    pool.models.assert_not_called()
    assert not w.collection_ids


def test_multi_column_identifiers_keep_ocr_disagreement_visible():
    lines = ["Invoice Number: A604    Place of Supply: Example",
             "Invoice Number: A604 Place of Supply: Example | |",
             "Invoice Number: A6604 Place of Supply: Example"]
    chunks = [TextChunk(line, "doc", 0) for line in lines]
    assert extract("invoice", chunks[:2])["fields"]["identifier"] == "A604"
    record = extract("invoice", chunks)
    assert record["fields"]["identifier"] is None
    assert record["issues"] == ["conflicting identifier"]
    assert [v["raw"] for v in record["evidence"]["identifier"]] == ["A604", "A604", "A6604"]


def test_windows_probe_is_offline_and_filters_output(tmp_path, monkeypatch, capsys):
    from scripts import browser_v71 as browser

    path = tmp_path / "sensitive.pdf"
    path.write_bytes(b"test data")
    monkeypatch.setattr(browser, "mounts", lambda: [])

    def run(args, **kwargs):
        assert "--network=none" in args and "--pull=never" in args
        assert "--publish" not in args and "sensitive" not in str(args)
        assert kwargs["input"] == path.read_bytes() and "GROQ_API_KEY" not in str(args)
        return SimpleNamespace(returncode=0, stdout=(
            b"CHECK sensitive text\nCHECK parsed 1 visual pages 1\n"
            b"PASS local PDF retrieval and cleanup\n"))

    monkeypatch.setattr(browser.subprocess, "run", run)
    compile(browser.PDF_PROBE, "<probe>", "exec")
    browser.check_pdf(path)
    out = capsys.readouterr().out
    assert "sensitive" not in out and "CHECK parsed 1 visual pages 1" in out
