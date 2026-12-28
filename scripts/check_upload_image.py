"""Run in the built upload image, without network access or provider keys."""

import time
from pathlib import Path

from streamlit.testing.v1 import AppTest

from scripts.upload_samples import examples
from src.extraction.structured import SCHEMAS, extract
from src.ingestion.guarded import InvalidUpload, MIME
from src.session_documents import Workspace, resources, TTL, model_lock


def verify():
    for kind, data in examples():
        w = Workspace()
        name = "bill." + kind
        started = time.monotonic()
        w.upload(name, sorted(MIME[kind.split(".")[-1]])[0], data)
        collection = w.collection_ids[name]
        assert w.embedder.chroma_client.get_collection(
            collection, embedding_function=None
        ).count()
        assert type(w.embedder.model).__name__ == "SentenceTransformer"
        assert type(w.pool.reranker).__name__ == "CrossEncoder"
        hit = w.query("What is the total?", name)
        assert "84200.00" in hit["answer"], kind
        page = int(kind == "scan.pdf")
        assert any(s["page"] == page and s["file"] == name for s in hit["sources"]), (
            kind
        )
        fields = extract("invoice", w.all_chunks[name])
        SCHEMAS["invoice"].model_validate(fields["fields"])
        assert fields["fields"]["total"] == "84200.00"
        print(
            kind,
            "indexed, retrieved, cited and extracted",
            round(time.monotonic() - started, 2),
            "s",
        )
        other = Workspace()
        try:
            other.query("total", name)
        except InvalidUpload:
            pass
        else:
            raise AssertionError("Unowned document")
        w.last_used -= TTL + 1
        resources.sweep()
        assert (
            w.expired
            and not w.all_chunks
            and collection not in w.embedder.get_collection_names()
        )
    print("Timeout cleanup passed.")
    sample = Workspace()
    sample.upload(
        "sample_consulting_agreement.txt",
        "text/plain",
        Path("data/sample_consulting_agreement.txt").read_bytes(),
    )
    hit = sample.query("What is the fixed fee?", "sample_consulting_agreement.txt")
    assert "84,200" in hit["answer"] and any(s["page"] == 5 for s in hit["sources"])
    sample.clear()
    print("Sample contract cited page six.")


def click(app, label):
    next(b for b in app.button if b.label == label).click().run()
    assert not app.error and not app.exception, label


def ui():
    def visit(total):
        entry = Path(__file__).resolve().parents[1] / "app.py"
        app = AppTest.from_file(str(entry), default_timeout=180).run()
        assert not app.exception
        # Submit the file and the form button in the same Streamlit run.
        app.file_uploader[0].upload(
            "shared.txt", f"Invoice number: ABC\nTotal: {total}".encode(), "text/plain"
        )
        click(app, "Process document")
        assert app.session_state["active_doc"] == "shared.txt"
        return app

    first = visit("84200.00")
    click(first, "Ask a question")
    next(w for w in first.text_input if w.label == "Question").input(
        "What is the total?"
    )
    click(first, "Ask document")
    assert any("84200.00" in t.value for t in first.text)
    assert any(t.label == "Page 1" for t in first.expander)
    click(first, "Extract")
    click(first, "Extract fields")
    click(first, "Review fields")
    next(w for w in first.text_input if w.label == "Reviewer").input("Tester")
    click(first, "Record decision")
    assert any(first.session_state["demo_reviews"].values())
    second = visit("53219.00")
    assert (
        not second.session_state["results"] and not second.session_state["demo_reviews"]
    )
    a, b = [v.session_state["pipeline"] for v in (first, second)]
    assert a.collection_ids != b.collection_ids
    with model_lock:
        reply = b.query("What is the total?", "shared.txt")
    assert "53219" in reply["answer"] and "84200" not in reply["answer"]
    click(first, "Clear session")
    assert not a.all_chunks and b.all_chunks
    click(second, "Clear session")
    assert not resources.encoder.get_collection_names()
    print(
        "Streamlit upload, review, same-name isolation and manual vector removal passed."
    )


if __name__ == "__main__":
    verify()
    ui()
    for key in ("memory.max", "memory.peak", "memory.events", "cpu.max"):
        path = Path("/sys/fs/cgroup", key)
        if path.exists():
            print(key, path.read_text().strip())
