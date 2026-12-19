from pathlib import Path

from streamlit.testing.v1 import AppTest

from pipeline import DocumentPipeline
from src import jobs
from src.embeddings.embedder import Config
from src.review import history


def test_review_three_way_and_changes(tmp_path, monkeypatch):
    monkeypatch.setenv("STORE_DIR", str(tmp_path))
    monkeypatch.setenv("LOCAL_HASH_EMBEDDINGS", "1")
    monkeypatch.setenv("DISABLE_RERANKER", "1")
    monkeypatch.setenv("ALLOW_EXTERNAL_TEXT", "false")
    monkeypatch.setenv("REDIS_URL", "redis://localhost:6379/0")
    monkeypatch.delenv("CHROMA_HOST", raising=False)
    monkeypatch.setattr(Config, "CHROMA_DB_PATH", str(tmp_path / "vectors"))
    scope = "review-test"
    pending = []
    for kind, quantity in [
        ("order", 12),
        ("receipt", 12),
        ("invoice", 12),
        ("invoice", 14),
    ]:
        name = kind + ".txt"
        identifier = "PO-714" if kind == "order" else f"{kind}-714"
        data = (
            f"Identifier: {identifier}\nPO Reference: PO-714\nVendor: Cedar Tools\n"
            f"Quantity: {quantity}\nUnit Price: 35\nItem: Hammer\nTax: 0\nTotal: {35 * quantity}"
        )
        job, created = jobs.register(scope, name, data.encode())
        assert created
        jobs.process(jobs.root(scope), job, DocumentPipeline())
        pending.append(job["id"])

    app = AppTest.from_file(
        str(Path(__file__).parents[1] / "app.py"), default_timeout=90
    )
    app.session_state["workspace"] = scope
    app.session_state["pending"] = pending.copy()
    app.run()
    assert not app.exception

    def widget(widgets, label):
        return next(item for item in widgets if item.label == label)

    for kind in ("order", "receipt", "invoice"):
        app.button(key="sel_" + kind + ".txt").click().run()
        widget(app.selectbox, "Document type").select(kind)
        widget(app.button, "Extract fields").click().run()
        assert not app.exception
    widget(app.multiselect, "Related documents").set_value(
        ["order.txt", "receipt.txt", "invoice.txt"]
    ).run()
    assert any("discrepancy" in row.value for row in app.json)
    widget(app.button, "Compare with latest").click().run()
    assert not app.exception and any("modified" in row.value for row in app.json)
    widget(app.text_input, "Reviewer").input("QA")
    widget(app.selectbox, "Decision").select("approved")
    widget(app.button, "Record decision").click().run()
    assert not app.exception
    assert history(scope, pending[-1])[0]["status"] == "approved"
