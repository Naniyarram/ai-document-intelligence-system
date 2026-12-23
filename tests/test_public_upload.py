import io
import tempfile
from zipfile import ZipFile

import pytest
from scripts.upload_samples import examples
from src.ingestion import guarded
from src.ingestion.guarded import InvalidUpload, MIME, parse
from src.extraction.structured import extract, SCHEMAS
from src.chunking.semantic_chunker import SemanticChunker
from src.ingestion.document_loader import DocumentPage


@pytest.mark.parametrize(
    "kind,data", list(examples()), ids=lambda s: s if isinstance(s, str) else "fixture"
)
def test_content_and_schema(kind, data, tmp_path, monkeypatch):
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    ext = kind.split(".")[-1]
    pages = parse("bill." + kind, sorted(MIME[ext])[0], data)
    assert not list(tmp_path.iterdir())
    assert any("84200.00" in p["text"] for p in pages)
    if kind in ("scan.pdf", "jpg", "jpeg", "png", "tif", "tiff"):
        assert pages[-1]["metadata"]["ocr"]
    chunks = SemanticChunker().chunk([DocumentPage("bill", **p) for p in pages])
    record = extract("invoice", chunks)
    SCHEMAS["invoice"].model_validate(record["fields"])
    assert record["fields"]["total"] == "84200.00"
    assert record["evidence"]["total"][0]["page"] == int(kind == "scan.pdf")


@pytest.mark.parametrize(
    "name,mime,data",
    [
        ("../bad.txt", "text/plain", b"test"),
        ("bad\\name.png", "image/png", b"a"),
        ("bad.pdf", "application/pdf", b"%PDF-bad%%EOF"),
        ("x.txt", "text/plain", b"\x00"),
        ("x.exe", "", b"foo"),
        ("bad.csv", "", b"one,two\n1,2,3"),
        ("x.txt", "application/pdf", b"text"),
        ("bad.jpg", "image/jpeg", b"not JPEG"),
        ("x.docx", "", b"PK\x03\x04broken"),
        ("x.png", "", b""),
    ],
)
def test_reject(name, mime, data):
    with pytest.raises(InvalidUpload):
        parse(name, mime, data)


def test_size_and_deadline(monkeypatch, tmp_path):
    with pytest.raises(InvalidUpload, match="MiB"):
        parse("big.pdf", "", b"x" * (guarded.MB * guarded.MAX_MB + 1))
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    monkeypatch.setattr(guarded, "TIMEOUT", 0.00001)
    with pytest.raises(InvalidUpload, match="timed out"):
        parse("file.txt", "", b"Document")
    assert not list(tmp_path.iterdir())


def test_bad_office_member():
    stream = io.BytesIO()
    with ZipFile(stream, "w") as archive:
        archive.writestr("../slip", "bad")
        archive.writestr("word/document.xml", "<x/>")
        archive.writestr("[Content_Types].xml", "<x/>")
    with pytest.raises(InvalidUpload):
        parse("bill.docx", "", stream.getvalue())


def test_memory_store_cleanup_and_denial():
    import chromadb
    from src.session_documents import Resources, Workspace, TTL
    from src.embeddings.embedder import Embedder
    from uuid import uuid4

    pool = Resources()
    pool.encoder = object.__new__(Embedder)
    db = pool.encoder.chroma_client = chromadb.EphemeralClient()
    first, second = Workspace(pool), Workspace(pool)
    uid = uuid4().hex
    db.create_collection(uid, embedding_function=None).add(
        ids=["x"], embeddings=[[0.1, 0.2]]
    )
    pool.sessions[first.owner] = first
    first.collection_ids["same.txt"] = uid
    first.results[(uid, "qa")] = ["private"]
    first.records["same.txt"] = {"total": 1}
    first.reviews[uid] = ["pending"]
    with pytest.raises(InvalidUpload):
        second.query("total", "same.txt")
    assert not second.results and not second.records and not second.reviews
    first.last_used -= TTL + 1
    pool.sweep()
    assert uid not in pool.encoder.get_collection_names()
    assert not first.results and not first.records and not first.reviews
    assert first.expired and not pool.pending and not pool.sessions


def test_limit():
    from src.session_documents import Workspace, MAX_DOCS

    w = Workspace()
    w.collection_ids.update({str(i): "existing" for i in range(MAX_DOCS)})
    with pytest.raises(InvalidUpload, match="limit"):
        w.upload("new.txt", "text/plain", b"test")


def test_word_picture_is_searchable():
    from docx import Document

    image = dict(examples())["png"]
    doc = Document()
    doc.add_paragraph("Invoice attachment")
    doc.add_picture(io.BytesIO(image))
    buf = io.BytesIO()
    doc.save(buf)
    sections = parse("cover.docx", "", buf.getvalue())
    assert "84200.00" in sections[-1]["text"]
    assert sections[-1]["section_title"] == "Embedded image 1"


def test_multipage_tiff():
    from PIL import Image

    img = Image.open(io.BytesIO(dict(examples())["png"]))
    data = io.BytesIO()
    img.save(data, "TIFF", save_all=True, append_images=[img])
    pages = parse("many.tiff", "image/tiff", data.getvalue())
    assert [p["page_number"] for p in pages] == [0, 1]
    assert all("84200.00" in p["text"] for p in pages)


def test_pdf_over_page_limit():
    import pymupdf

    with pymupdf.open() as pdf:
        for i in range(guarded.MAX_PAGES + 1):
            pdf.new_page()
        with pytest.raises(InvalidUpload, match="15 pages"):
            parse("long.pdf", "application/pdf", pdf.tobytes())
