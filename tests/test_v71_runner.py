"""Test the Windows runner without Docker, credentials or network access."""

import io
import json
from zipfile import ZipFile

import httpx
import pytest

from scripts import check_v71, package_v71, validate_v71 as runner
from src.generation.model_pair import GROQ, structured_output
from src.verification import claims
from src.verification.validator import ANSWER_REVIEW, SUMMARY_REVIEW, VISUAL_REVIEW


def test_offline_package_is_complete_and_detects_modified_files(tmp_path, monkeypatch):
    path = tmp_path / "test.zip"
    package_v71.package(path)
    with ZipFile(path) as archive:
        assert archive.testzip() is None
        archive.extractall(tmp_path)
    assert (tmp_path / "validate_v71.py").read_bytes() == (
        tmp_path / "overlay/scripts/validate_v71.py"
    ).read_bytes()
    assert len(runner.mounts(tmp_path)) == 2 * (len(package_v71.FILES) + 2)
    (tmp_path / "overlay/src/verification/validator.py").write_text("changed")
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    monkeypatch.setattr(runner, "docker", lambda *args: pytest.fail("Docker called on stale package"))
    with pytest.raises(SystemExit, match="changed"):
        runner.windows("offline")


@pytest.mark.parametrize("mode", ["invoices", "resumes"])
def test_live_budget_and_no_follow_redirect(monkeypatch, mode, capsys):
    sent = []
    monkeypatch.setenv("SESSION_AI", "1")
    monkeypatch.setenv("GROQ_API_KEY", "dummy")
    monkeypatch.setattr(runner.sys, "stdin", io.StringIO("unit-secret\n"))

    def local_client(client, request, **kwargs):
        assert not kwargs["follow_redirects"]
        sent.append(request.method)
        return httpx.Response(200)

    def contract(which):
        assert which == mode
        with httpx.Client() as client:
            client.send(httpx.Request("GET", runner.BASE + "/models"))
            for stage in runner.PLANS[mode]:
                spec = structured_output(getattr(claims, stage))
                client.send(
                    httpx.Request(
                        "POST",
                        runner.BASE + "/chat/completions",
                        json={
                            "model": GROQ,
                            "response_format": {"type": "json_schema", "json_schema": spec},
                        },
                    )
                )
            with pytest.raises(SystemExit, match="budget"):
                client.send(httpx.Request("GET", runner.BASE + "/models"))

    monkeypatch.setattr(check_v71, "check", contract)
    monkeypatch.setattr(httpx.Client, "send", local_client)
    runner.inside(mode)
    assert httpx.Client.send is local_client
    assert sent == ["GET"] + ["POST"] * (1 if mode == "invoices" else 3)
    assert "unit-secret" not in capsys.readouterr().out


def test_offline_blocks_all_provider_calls(monkeypatch):
    monkeypatch.setenv("SESSION_AI", "1")
    monkeypatch.setenv("GROQ_API_KEY", "dummy")
    monkeypatch.setattr(httpx.Client, "send", lambda *a, **kw: pytest.fail("Unexpected HTTP call"))
    monkeypatch.setattr(check_v71, "check", lambda mode: httpx.get(runner.BASE + "/models"))
    with pytest.raises(SystemExit, match="budget"):
        runner.inside("offline")


def test_regression_dispatch_excludes_completed_comparisons(monkeypatch):
    events = []
    monkeypatch.setattr(check_v71, "catalog", lambda: events.append("catalog"))
    monkeypatch.setattr(check_v71, "run", pytest.fail)
    monkeypatch.setattr(check_v71, "resumes", pytest.fail)
    monkeypatch.setattr(check_v71, "verify_scan_and_chart", lambda *args: events.append("visuals"))
    monkeypatch.setattr(check_v71, "structured_resume", lambda pool, live: events.append(("summary", live)))
    monkeypatch.setattr(check_v71, "journey", lambda pool, live: events.append(("journey", live)))
    check_v71.check("regression")
    assert events == ["catalog", "visuals", ("summary", True), ("journey", True)]


@pytest.mark.parametrize("stop", ["complete", "repeat", "incomplete", "wrong_model", "wrong_summary"])
def test_regression_budget_and_stage_order(monkeypatch, stop):
    import os
    from src.generation import evidence
    from src.generation.model_pair import GROQ_VISION

    sent = []
    monkeypatch.setenv("SESSION_AI", "1")
    monkeypatch.setattr(runner.sys, "stdin", io.StringIO("unit-secret\n"))

    def offline(client, request, **kwargs):
        assert not kwargs["follow_redirects"]
        sent.append(request.method)
        return httpx.Response(200)

    def contract(mode):
        assert mode == "regression"
        items = [dict(claim_id=f"claim_{i}", field="answer", allowed_evidence_ids=[i]) for i in (1, 2)]
        expected = ["Visual", "Draft", "VisualReview"] * 2 + ["OverviewDraft", "SummaryReview"] + ["Draft", "AnswerReview"] * 5 + ["Draft", "Verdict"]
        expected += ["Visual"] * 2 + ["Draft", "AnswerReview"] + ["Draft", "VisualReview"] * 3
        assert tuple(expected) == runner.PLANS[mode]
        if stop == "repeat":
            expected[2] = "Draft"
        with httpx.Client() as client:
            client.get(runner.BASE + "/models")
            for stage in expected:
                if stage == "Visual":
                    fmt = {"type": "json_object"}
                    model = GROQ if stop == "wrong_model" else GROQ_VISION
                else:
                    schema = (claims.summary_review_schema(items) if stage == "SummaryReview" else
                              getattr(claims if stage in ("VisualReview", "AnswerReview") else evidence, stage))
                    if stage == "OverviewDraft" and stop != "wrong_summary":
                        schema = evidence.MultiTopicDraft
                    fmt = {"type": "json_schema", "json_schema": structured_output(schema)}
                    model = GROQ
                client.post(runner.BASE + "/chat/completions", json={
                    "model": model, "response_format": fmt,
                    "messages": [{"content": {"Verdict": evidence.VERDICT_FORMAT, "SummaryReview": SUMMARY_REVIEW,
                                                "AnswerReview": ANSWER_REVIEW, "VisualReview": VISUAL_REVIEW}.get(stage, "test")},
                                 {"content": json.dumps({"claims": items})}],
                })
                if stop == "incomplete":
                    return
            with pytest.raises(SystemExit, match="budget"):
                client.get(runner.BASE + "/models")

    monkeypatch.setattr(check_v71, "check", contract)
    monkeypatch.setattr(httpx.Client, "send", offline)
    if stop == "complete":
        runner.inside("regression")
    else:
        with pytest.raises(SystemExit, match="blocked|Missing provider|Unexpected model"):
            runner.inside("regression")
    sent_before_stop = {"complete": 30, "repeat": 2, "wrong_model": 0, "incomplete": 1, "wrong_summary": 6}
    assert sent == ["GET"] + ["POST"] * sent_before_stop[stop]
    assert "GROQ_API_KEY" not in os.environ
    assert httpx.Client.send is offline


@pytest.mark.parametrize("state,raw", [
    ("empty", ""), ("nonempty", "PRIVATE"), ("null", None), ("non_string", {"secret": "PRIVATE"}),
])
def test_diagnostic_never_includes_response_or_headers(state, raw):
    response = httpx.Response(400, headers={"x-request-id": "req_1234567890abc", "authorization": "PRIVATE"},
        json={"error": {"code": "json_validate_failed", "message": "PRIVATE failed to validate",
                        "failed_generation": raw, "param": "PRIVATE"}})
    info = runner.rejection_details(response, "SummaryReview")
    assert info["generation_state"] == state
    assert info["request_id"] == "req_1234567890abc"
    assert info["markers"] == ["failed to validate"]
    assert "PRIVATE" not in repr(info)


@pytest.mark.parametrize("mode", ["summary", "remaining"])
def test_isolated_checks_skip_passed_workflows(monkeypatch, mode):
    seen = []
    for name in ("run", "resumes", "verify_scan_and_chart"):
        monkeypatch.setattr(check_v71, name, pytest.fail)
    monkeypatch.setattr(check_v71, "catalog", lambda: seen.append("catalog"))
    monkeypatch.setattr(check_v71, "structured_resume", lambda pool, live: seen.append(("summary", live)))
    monkeypatch.setattr(check_v71, "journey", lambda pool, live: seen.append(("remaining", live)))
    check_v71.check(mode)
    assert seen == ["catalog", (mode, True)]
    assert runner.PLANS["summary"] == ("OverviewDraft", "SummaryReview")
    assert runner.PLANS["remaining"] == runner.PLANS["regression"][8:]
    assert len(runner.PLANS["remaining"]) == 22


@pytest.mark.parametrize("mode,flags", [
    ("experience", {"summary_only": True}),
    ("pending", {"after_experience": True}),
    ("unsupported", {"unsupported_only": True}),
    ("final", {"last_batch_only": True}),
])
def test_experience_and_pending_preserve_order_and_quota(monkeypatch, mode, flags):
    seen = []
    for name in ("run", "resumes", "verify_scan_and_chart", "structured_resume"):
        monkeypatch.setattr(check_v71, name, pytest.fail)
    monkeypatch.setattr(check_v71, "catalog", lambda: seen.append("catalog"))
    monkeypatch.setattr(check_v71, "journey", lambda pool, live, **kwargs: seen.append((live, kwargs)))
    check_v71.check(mode)
    assert seen == ["catalog", (True, flags)]
    assert runner.PLANS["experience"] == ("Draft", "AnswerReview")
    assert runner.PLANS["unsupported"] == ("Draft", "Verdict")
    assert runner.PLANS["final"] == ("Visual", "Visual", "Draft", "AnswerReview") + ("Draft", "VisualReview") * 3
    assert runner.UNSUPPORTED + runner.FINAL == runner.PENDING[2:]
    assert len(runner.PLANS["pending"]) == 16
    assert runner.PLANS["experience"] + runner.PLANS["pending"] == runner.PLANS["remaining"][4:]
    assert [case for case, _ in runner.PENDING] == [
        "notes", "research", "unsupported", "batch-scan", "dashboard",
        "markdown", "scanned-total", "dashboard-color", "dashboard-table",
    ]
