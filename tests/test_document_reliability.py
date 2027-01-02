from scripts.check_user_documents import column_resume
from src.chunking.semantic_chunker import TextChunk
from src.generation.evidence import summary_context, whole_document
from src.ingestion.document_loader import DocumentPage
from src.ingestion.guarded import parse
from src.session_documents import chunk_inputs


def test_resume_body_read_down_columns():
    page, = parse("profile.pdf", "", column_resume(), previews=True)
    text = " ".join(page["text"].split())
    assert "Education Northbridge College Computer Science Skills Python and SQL" in text
    assert "Experience Beacon Systems Platform Engineer Projects" in text
    assert page["page_number"] == 0 and "image_bytes" not in page


def test_large_grid_preserves_rows_headers_and_provenance():
    header = "Region | Visits | Source"
    lines = [f"District {i} | {100+i} | Sensor" for i in range(120)]
    page = DocumentPage("session-id", 3, text="\n".join([header, *lines]), content_type="table")
    parts = list(chunk_inputs([page]))
    assert len(parts) > 1
    assert all(p.text.startswith(header + "\n") and len(p.text) <= 1000 for p in parts)
    assert all(p.page_number == 3 and p.source_file == "session-id" for p in parts)
    assert [line for p in parts for line in p.text.splitlines()[1:]] == lines


def test_markdown_section_survives_a_paragraph_break():
    pages = parse("study.md", "", b"# Methods\n\nMeasured samples.\n\n## Limits\n\nOnly two sites.")
    assert [p["section_title"] for p in pages] == ["# Methods", "# Methods", "## Limits", "## Limits"]


def test_page_coverage_uses_indexed_chunks_only_in_whole_document_mode():
    assert whole_document("Provide the structured summary for the provided document?")
    assert not whole_document("Summarize work experience in this resume")
    chunks = [TextChunk(f"Result {i}", "uid", i, chunk_index=i) for i in range(21)]
    hits = [dict(text=c.text, metadata=c.to_metadata_dict()) for c in chunks[:3]]
    assert not summary_context([], chunks, "file", "uid", 15)
    rows = summary_context(hits, chunks, "file", "uid", 15)
    assert len(rows) == 15 and rows[0]["text"] == "Result 0" and rows[-1]["text"] == "Result 20"
    assert all(row["text"] == chunks[row["metadata"]["chunk_index"]].text for row in rows)
