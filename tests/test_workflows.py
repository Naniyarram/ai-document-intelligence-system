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

    app.button(key="nav-Extract").click().run()
    for kind in ("order", "receipt", "invoice"):
        widget(app.selectbox, "Active document").select(kind + ".txt").run()
        widget(app.selectbox, "Document type").select(kind)
        widget(app.button, "Extract fields").click().run()
        assert not app.exception
    app.button(key="nav-Compare").click().run()
    selected = []
    for name in ["order.txt", "receipt.txt", "invoice.txt"]:
        selected.append(name)
        widget(app.multiselect, "Related documents").set_value(selected.copy()).run()
        assert widget(app.multiselect, "Related documents").value == selected
    assert any("discrepancy" in row.value for row in app.json)
    app.button(key="nav-History").click().run()
    widget(app.button, "Compare with latest").click().run()
    assert not app.exception and any("modified" in row.value for row in app.json)
    app.button(key="nav-Review").click().run()
    widget(app.text_input, "Reviewer").input("QA")
    widget(app.selectbox, "Decision").select("approved")
    widget(app.button, "Record decision").click().run()
    assert not app.exception
    assert history(scope, pending[-1])[0]["status"] == "approved"
    app.button(key="nav-Compare").click().run()
    assert not app.error and len(app.multiselect[0].value) == 3
    widget(app.text_input, "Search all selected documents").input("Hammer")
    widget(app.button, "Retrieve evidence").click().run()
    for kind in ("order", "receipt", "invoice"):
        assert any(f"{kind}.txt · page 1" in t.value for t in app.text)
    app.button(key="nav-Review").click().run()
    widget(app.text_input, "Quantity").input("12")
    widget(app.text_input, "Total").input("420")
    widget(app.text_input, "Reviewer").input("QA")
    widget(app.selectbox, "Decision").select("approved")
    widget(app.button, "Record decision").click().run()
    assert history(scope, pending[-1])[-1]["corrected"]["quantity"] == "12"
    app.button(key="nav-Compare").click().run()
    assert app.json and "discrepancy" not in app.json[0].value
    app.button(key="nav-Review").click().run()
    widget(app.text_input, "Reviewer").input("QA")
    widget(app.selectbox, "Decision").select("rejected")
    widget(app.button, "Record decision").click().run()
    app.button(key="nav-Compare").click().run()
    assert not app.json and any("rejected" in w.value for w in app.warning)
