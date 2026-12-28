"""Offline tests for the Windows V7 regression request budget."""

import httpx
import pytest

from scripts import validate_v7_live as runner
from src.generation.evidence import Draft, Verdict, VERDICT_FORMAT
from src.generation.model_pair import GROQ, GROQ_VISION, structured_output


def request(stage, instruction=VERDICT_FORMAT):
    if stage == "catalog":
        return httpx.Request("GET", runner.BASE + "/models")
    model = GROQ_VISION if stage == "Visual" else GROQ
    fmt = {"type": "json_object"}
    if stage != "Visual":
        schema = Draft if stage == "Draft" else Verdict
        fmt = {"type": "json_schema", "json_schema": structured_output(schema)}
    return httpx.Request("POST", runner.BASE + "/chat/completions", json={
        "model": model, "response_format": fmt, "messages": [{"content": instruction}],
    })


def ok():
    return httpx.Response(200)


def test_exact_suite_and_cap():
    audit = runner.Audit()
    audit.observe(request("catalog"), ok)
    # Scan and chart, then comparison, structured summary and six text questions.
    stages = ["Visual", "Draft", "Verdict"] * 2 + ["Draft", "Verdict"] * 8
    # Both visual files upload before the four questions in the final batch.
    stages += ["Visual", "Visual"] + ["Draft", "Verdict"] * 4
    for stage in stages:
        audit.observe(request(stage), ok)
    assert audit.calls == 32
    for stage in ["catalog", "Visual", "Draft", "Verdict"]:
        with pytest.raises(SystemExit):
            audit.observe(request(stage), pytest.fail)


def test_only_one_draft_and_corrected_review():
    audit = runner.Audit()
    for stage in ["catalog", "Visual", "Draft"]:
        audit.observe(request(stage), ok)
    with pytest.raises(SystemExit, match="Second draft blocked"):
        audit.observe(request("Draft"), pytest.fail)
    with pytest.raises(SystemExit, match="Missing corrected"):
        audit.observe(request("Verdict", "old prompt"), pytest.fail)
    assert audit.calls == 2


def test_review_failure_omits_provider_text(capsys):
    audit = runner.Audit()
    for stage in ["catalog", "Visual", "Draft"]:
        audit.observe(request(stage), ok)
    response = httpx.Response(400, json={"error": {
        "code": "json_validate_failed", "failed_generation": "PRIVATE", "message": "PRIVATE"}})
    assert audit.observe(request("Verdict"), lambda: response) is response
    log = capsys.readouterr().out
    assert "3 scan Verdict" in log and "malformed JSON" in log and "PRIVATE" not in log
    assert runner.COMPLETE not in log


def test_comparison_only_cannot_send_other_cases_or_retry():
    audit = runner.Audit(comparison_only=True)
    with pytest.raises(SystemExit, match="Unexpected request"):
        audit.observe(request("Draft"), pytest.fail)
    audit.observe(request("catalog"), ok)
    with pytest.raises(SystemExit, match="Unexpected catalog"):
        audit.observe(request("catalog"), pytest.fail)
    with pytest.raises(SystemExit):
        audit.observe(request("Visual"), pytest.fail)
    audit.observe(request("Draft"), ok)
    with pytest.raises(SystemExit, match="Second draft blocked"):
        audit.observe(request("Draft"), pytest.fail)
    audit.observe(request("Verdict"), ok)
    with pytest.raises(SystemExit, match="budget exceeded"):
        audit.observe(request("Verdict"), pytest.fail)
    assert audit.calls == 2


def test_comparison_runner_stops_after_invoice_check(monkeypatch, capsys):
    import io
    from scripts import check_intelligence, check_user_documents

    monkeypatch.setenv("SESSION_AI", "1")
    monkeypatch.setattr(runner.sys, "stdin", io.StringIO("offline-placeholder\n"))
    monkeypatch.setattr(check_user_documents, "structured_resume", pytest.fail)
    monkeypatch.setattr(check_user_documents, "journey", pytest.fail)
    sent = []

    def offline(client, req, **kwargs):
        assert kwargs["follow_redirects"] is False
        sent.append(req.method)
        return ok()

    def invoice_only(*, live, comparison_only):
        assert live and comparison_only
        with httpx.Client() as client:
            client.send(request("Draft"))
            client.send(request("Verdict"))

    def lookup():
        with httpx.Client() as client:
            client.send(request("catalog"))

    monkeypatch.setattr(httpx.Client, "send", offline)
    monkeypatch.setattr(check_intelligence, "catalog", lookup)
    monkeypatch.setattr(check_intelligence, "run", invoice_only)
    monkeypatch.setenv("GROQ_API_KEY", "")
    runner.suite(comparison_only=True)
    log = capsys.readouterr().out
    assert sent == ["GET", "POST", "POST"]
    assert runner.COMPARISON_COMPLETE in log and runner.COMPLETE not in log
    assert "offline-placeholder" not in log and httpx.Client.send is offline
