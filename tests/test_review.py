import pytest
from src.review import decide, history
from src.extraction.structured import extract
from src.chunking.semantic_chunker import TextChunk


def test_decisions(tmp_path, monkeypatch):
    monkeypatch.setenv("STORE_DIR", str(tmp_path))
    record = extract("invoice", [TextChunk("Total: 4", "test", 0)])
    with pytest.raises(ValueError):
        decide("one", "doc", record, {}, "A", "approved")
    decide("one", "doc", record, {}, "A", "rejected")
    decide("one", "doc", record, {"identifier": "inv", "total": "5"}, "B", "approved")
    events = history("one", "doc")
    assert [r["status"] for r in events] == ["rejected", "approved"]
    assert events[-1]["corrected"]["total"] == "5"
    assert events[-1]["original"]["fields"]["total"] == "4"
    assert not history("two", "doc")
