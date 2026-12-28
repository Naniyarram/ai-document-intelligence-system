from src.jobs import register, versions
from src.chunking.semantic_chunker import TextChunk
from src.versioning import changes


def test_revisions(tmp_path, monkeypatch):
    monkeypatch.setenv("STORE_DIR", str(tmp_path))
    a, created = register("s", "x.txt", b"Total: 10")
    assert created and not register("s", "x.txt", b"Total: 10")[1]
    b, created = register("s", "x.txt", b"Total: 11")
    assert created and a["id"] != b["id"] and len(versions("s")) == 2


def test_diff():
    def page(text):
        return [TextChunk(text, "demo", 1)]

    assert not changes(page("Total: 10"), page("Total:   10"), "invoice")["sections"]
    diff = changes(page("Total: 10"), page("Total: 11"), "invoice")
    assert diff["sections"][0]["change"] == "modified"
    assert diff["fields"]["total"]["previous"][0]["raw"] == "10"
