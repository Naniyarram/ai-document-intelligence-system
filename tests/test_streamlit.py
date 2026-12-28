from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from config import Config
from src import jobs
from src.review import history

ENTRY = Path(__file__).resolve().parents[1] / "app.py"


@pytest.fixture
def app(tmp_path, monkeypatch):
    for key in ("REDIS_URL", "CHROMA_HOST"):
        monkeypatch.delenv(key, raising=False)
    for key in ("ALLOW_EXTERNAL_TEXT", "ALLOW_EXTERNAL_VISION"):
        monkeypatch.setenv(key, "false")
    monkeypatch.setenv("STORE_DIR", str(tmp_path))
    monkeypatch.setenv("LOCAL_HASH_EMBEDDINGS", "1")
    monkeypatch.setenv("DISABLE_RERANKER", "1")
    monkeypatch.setattr(Config, "CHROMA_DB_PATH", str(tmp_path / "vectors"))
    app = AppTest.from_file(str(ENTRY), default_timeout=60).run()
    assert not app.error and not app.exception
    return app


def widget(widgets, name):
    return next(w for w in widgets if w.label == name)


def click(app, name, expect_error=False):
    widget(app.button, name).click().run()
    assert not app.exception
    assert bool(app.error) == expect_error, app.error


def upload(app, name, text):
    app.file_uploader[0].upload(name, text.encode(), "text/plain").run()
    click(app, "Process document")


def test_sample_answers_and_extraction_stay_separate(app):
    click(app, "Review")
    click(app, "Open documents")
    click(app, "Open sample agreement")
    click(app, "Ask a question")
    widget(app.text_input, "Question").input("What is the fixed fee?")
    click(app, "Ask document")
    assert any("$84,200" in t.value for t in app.text)
    assert "Page 6" in [e.label for e in app.expander]
    click(app, "Extract")
    assert not any("$84,200" in t.value for t in app.text)
    click(app, "Extract fields")
    assert (
        app.session_state.records[app.session_state.active_doc]["fields"]["total"]
        == "84200.00"
    )
    app.text_area[0].input("Find the termination notice")
    click(app, "Search passages")
    assert any(t.value == "Find the termination notice" for t in app.text)
    click(app, "Scan for anomalies")
    click(app, "Ask")
    assert not any(t.value == "Find the termination notice" for t in app.text)
    assert any("$84,200" in t.value for t in app.text)
    click(app, "Clear conversation")
    assert not any("$84,200" in t.value for t in app.text)


def test_duplicate_and_revision_state(app):
    original = "Identifier: INV-275\nVendor: Redwood Parts\nTotal: 150"
    upload(app, "invoice.txt", original)
    click(app, "Extract fields")
    click(app, "Extract fields")
    click(app, "Documents")
    upload(app, "invoice.txt", original)
    assert len(jobs.versions(app.session_state.workspace)) == 1
    assert app.session_state.records["invoice.txt"]["fields"]["total"] == "150"
    click(app, "Ask")
    app.text_input[0].input("What is the total?")
    click(app, "Ask document")
    click(app, "Documents")
    upload(app, "invoice.txt", original.replace("150", "175"))
    assert "invoice.txt" not in app.session_state.records
    click(app, "Ask")
    assert not any(t.value == "What is the total?" for t in app.text)
    click(app, "History")
    click(app, "Compare with latest")
    assert "175" in app.json[0].value and "150" in app.json[0].value
    click(app, "Documents")
    click(app, "Remove from session")
    assert not app.session_state.active_doc
    assert len(jobs.versions(app.session_state.workspace)) == 2


def test_review_keeps_original_and_reviewer(app):
    upload(app, "bill.txt", "Identifier: A-702\nVendor: River Parts\nTotal: 18")
    click(app, "Extract")
    click(app, "Extract fields")
    click(app, "Review fields")
    click(app, "Record decision", expect_error=True)
    widget(app.text_input, "Reviewer").input("Purchasing")
    widget(app.text_input, "Total").input("19")
    widget(app.selectbox, "Decision").select("rejected")
    click(app, "Record decision")
    click(app, "Documents")
    click(app, "Review")
    assert widget(app.text_input, "Total").value == "19"
    state = app.session_state
    event = history(state.workspace, state.pipeline.collection_ids["bill.txt"])[0]
    assert event["status"] == "rejected" and event["reviewer"] == "Purchasing"
    assert event["original"]["fields"]["total"] == "18"


def test_upload_validation_and_outages(app, monkeypatch):
    app.file_uploader[0].upload("wrong.pdf", b"text", "application/pdf").run()
    click(app, "Process document", expect_error=True)
    assert not jobs.versions(app.session_state.workspace)

    def unavailable(*args, **kwargs):
        raise RuntimeError("confidential server detail")

    monkeypatch.setenv("REDIS_URL", "redis://localhost")
    monkeypatch.setattr(jobs, "submit", unavailable)
    click(app, "Open sample agreement", expect_error=True)
    assert "confidential" not in app.error[0].value
    monkeypatch.delenv("REDIS_URL")
    click(app, "Open sample agreement")
    monkeypatch.setattr(app.session_state.pipeline, "query", unavailable)
    click(app, "Ask")
    app.text_input[0].input("Test")
    click(app, "Ask document", expect_error=True)
    assert "confidential" not in app.error[0].value
    click(app, "Documents")


def test_reports_and_metrics_without_a_document(app, tmp_path, monkeypatch):
    click(app, "Evaluation")
    assert app.dataframe
    reports = widget(app.selectbox, "Saved report")
    reports.select(next(p for p in reports.options if p.startswith("rag_"))).run()
    assert "Historical" in app.subheader[0].value and not app.error
    from ui import evaluation

    monkeypatch.setattr(evaluation, "REPORTS", tmp_path)
    (tmp_path / "local-v1-broken.json").write_text("invalid")
    app.run()
    assert app.warning and not app.exception
    app.radio[0].set_value("System activity").run()
    assert app.info and not app.dataframe
    click(app, "Refresh metrics")
    app.radio[0].set_value("Pipeline").run()
    assert app.dataframe and not app.error


def test_hosted_failure_falls_back_and_review_help_is_explicit(app, monkeypatch):
    import httpx

    monkeypatch.setenv("ALLOW_EXTERNAL_TEXT", "true")
    monkeypatch.setenv("TEXT_PROVIDER", "groq")
    monkeypatch.setenv("GROQ_API_KEY", "test-only")
    monkeypatch.setenv("PROVIDER_RETRIES", "0")
    calls = []

    def post(url, **kwargs):
        calls.append(url)
        if len(calls) == 1:
            return httpx.Response(429)
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "Check the invoice identifier."}}]
            },
        )

    monkeypatch.setattr(httpx, "post", post)
    upload(app, "bill.txt", "Vendor: Market Tools\nTotal: 345")
    click(app, "Ask")
    app.text_input[0].input("What is the total?")
    click(app, "Ask document")
    assert any("unavailable" in line.value for line in app.caption)
    assert any("345" in line.value for line in app.text)
    click(app, "Extract")
    click(app, "Extract fields")
    click(app, "Review")
    assert len(calls) == 1
    click(app, "Suggest review checks with approved provider")
    assert any("Check the invoice identifier" in t.value for t in app.text)
    click(app, "Review")
    assert len(calls) == 2


def test_document_selection_follows_duplicate(app):
    first = "Vendor: Maple Tools\nTotal: 176"
    upload(app, "first.txt", first)
    upload(app, "other.txt", "Vendor: River Tools\nTotal: 300")
    assert widget(app.selectbox, "Active document").value == "other.txt"
    upload(app, "first.txt", first)
    assert (
        widget(app.selectbox, "Active document").value
        == app.session_state.active_doc
        == "first.txt"
    )
