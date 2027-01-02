"""Transport contract tests only. No network calls or live validation."""

import hashlib
import json
from types import SimpleNamespace

import httpx
import pymupdf
import pytest

from scripts import diagnose_verdict as diagnostic
from scripts.check_intelligence import verify_calls
from scripts.validate_v7_live import error_details
from src.generation import evidence
from src.generation.evidence import Draft, Verdict
from src.verification.claims import VisualReview
from src.generation.model_pair import GROQ, GROQ_VISION, InferenceError, structured_output


def test_nested_draft_and_verdict_contracts():
    for schema in (Draft, Verdict):
        spec = structured_output(schema)
        assert spec["strict"] is True
        assert spec["name"] == schema.__name__
        root = spec["schema"]
        assert root["additionalProperties"] is False
        assert root["required"] == (["answers"] if schema is Draft else list(schema.model_fields))
        assert set(root["properties"]) == set(root["required"])
    item = structured_output(Draft)["schema"]["properties"]["answers"]["items"]
    assert item["additionalProperties"] is False
    assert item["required"] == ["answer", "explanation", "values", "citations"]
    fields = item["properties"]
    assert fields["values"] == {"type": "array", "items": {"type": "string"}}
    assert fields["citations"]["items"] == {
        "type": "object", "additionalProperties": False, "required": ["passage", "quote"],
        "properties": {"passage": {"type": "integer"}, "quote": {"type": "string"}},
    }
    assert structured_output(Verdict)["schema"]["properties"] == {
        name: {"type": "boolean"} for name in diagnostic.FIELDS
    }


@pytest.fixture
def wire(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "unit-secret")
    monkeypatch.setattr("src.generation.model_pair.limit", lambda: None)
    monkeypatch.setattr("src.providers.record", lambda *a, **kw: None)
    requests = []
    replies = []

    def respond(request):
        assert request.method == "POST" and str(request.url) == diagnostic.URL
        requests.append(json.loads(request.content))
        return replies.pop(0)

    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        monkeypatch.setattr(httpx, "post", client.post)
        yield requests, replies


def test_injected_400_does_not_retry_or_log_content(wire, capsys):
    requests, replies = wire
    replies.append(httpx.Response(400, json={"error": {
        "type": "invalid_request_error", "code": "json_validate_failed",
        "message": "failed to generate JSON PRIVATE", "param": "PRIVATE",
        "failed_generation": '{"grounded":"PRIVATE","PRIVATE":true}',
    }}))
    with pytest.raises(SystemExit, match="HTTP 400 code json_validate_failed"):
        diagnostic.probe()
    text = capsys.readouterr().out
    assert len(requests) == 1
    assert "unit-secret" not in text and "PRIVATE" not in text and "84200" not in text
    assert '"grounded": "str"' in text and '"extra_count": 1' in text
    assert "AUDIT COMPLETE" not in text


@pytest.mark.parametrize("status", [401, 429, 503])
def test_no_retry_for_other_errors(wire, status):
    requests, replies = wire
    replies.append(httpx.Response(status, text="service unavailable"))
    with pytest.raises(SystemExit, match=f"HTTP {status}"):
        diagnostic.probe()
    assert len(requests) == 1


@pytest.mark.parametrize("content,finish,reason", [
    ('true, false, true', "stop", "malformed JSON"),
    ('{"grounded":true,"grounded":false}', "stop", "duplicate key"),
    ('{"grounded":true}', "stop", "missing"),
    ('{"grounded":1,"addresses_question":true,"covers_documents":true}', "stop", "bool_type"),
    ('{"grounded":true,"addresses_question":true,"covers_documents":true,"x":true}', "stop", "extra_forbidden"),
    ('{"grounded":true,"addresses_question":false,"covers_documents":true}', "stop", "rejected"),
    ('{"grounded":true', "length", "token_limit"),
    ('{"grounded":true,"addresses_question":true,"covers_documents":true}', "stop", None),
])
def test_response_and_evidence_gates(wire, capsys, content, finish, reason):
    requests, replies = wire
    replies.append(httpx.Response(200, json={"model": GROQ, "choices": [
        {"finish_reason": finish, "message": {"content": content}}]}))
    if reason:
        with pytest.raises(SystemExit, match=reason):
            diagnostic.probe()
    else:
        diagnostic.probe()
    assert len(requests) == 1
    assert ("AUDIT COMPLETE" in capsys.readouterr().out) == (reason is None)
    body = requests[0]
    assert body["model"] == GROQ and body["response_format"]["json_schema"] == structured_output(Verdict)
    context = json.loads(body["messages"][1]["content"])
    assert context["passages"][0]["cited_excerpts"] == ["Total: 84200.00"]
    assert context["proposal"]["citations"] == [{"passage": 1, "quote": "Total: 84200.00"}]
    assert "scan.pdf" not in str(body)


def test_wrong_schema_prevents_network_call(wire, monkeypatch):
    monkeypatch.setattr("src.generation.model_pair.structured_output", lambda schema: structured_output(Draft))
    with pytest.raises(SystemExit, match="Unexpected model or Verdict schema"):
        diagnostic.probe()
    assert not wire[0]


@pytest.mark.parametrize("insufficient", [False, True])
def test_review_prompt_requires_one_named_object(insufficient):
    prompt, payload = diagnostic.review_fixture()
    if insufficient:
        draft = Draft(status="insufficient", answer="", explanation="", values=[], citations=[])
        result = evidence.validated(draft, [], [])
        prompt, _ = evidence.review_request(payload, draft, result)
    assert "three JSON booleans" not in prompt
    assert "one JSON object" in prompt
    assert all(name in prompt for name in Verdict.model_fields)


@pytest.mark.parametrize("status", [200, 400])
def test_visual_draft_claim_review_sequence(wire, monkeypatch, status):
    requests, replies = wire
    _, payload = diagnostic.review_fixture()
    passage = payload["passages"][0]

    def completion(model, data):
        return httpx.Response(200, json={"model": model, "choices": [
            {"finish_reason": "stop", "message": {"content": json.dumps(data)}}]})

    replies.append(completion(GROQ_VISION, dict(layout="Invoice", labels=[], rows=[], observations=[])))
    replies.append(completion(GROQ, {"answers": [{k: v for k, v in payload["proposal"].items() if k != "status"}]}))
    if status == 400:
        rejection = httpx.Response(400, json={"error": {
            "code": "json_validate_failed", "failed_generation": "true, false, true"}})
        details = error_details(rejection, VisualReview)
        assert (details["local_error"], details["field"]) == ("malformed JSON", "object")
        replies.append(rejection)
    else:
        review = dict.fromkeys(diagnostic.FIELDS, True)
        review["decisions"] = [dict(claim_id=i, decision="supported", evidence_ids=[1]) for i in (1, 2, 3)]
        replies.append(completion(GROQ, review))

    receipts = []
    with pymupdf.open() as invoice:
        sheet = invoice.new_page(width=240, height=140)
        sheet.insert_text((20, 30), passage["text"])
        jpeg = sheet.get_pixmap().tobytes("jpeg")
    page = dict(text=passage["text"], metadata={}, image_bytes=jpeg)
    evidence.analyze_visual(page, receipts)
    row = dict(document="scan.pdf", document_id="synthetic", page=2, chunk_index=1,
               text=evidence.normalize(page["text"]), visual=page["metadata"]["vision"])
    monkeypatch.setattr(evidence, "passages", lambda *args: [row])
    pipe = SimpleNamespace(touch=lambda: None, collection_ids={"scan.pdf": "synthetic"})
    args = pipe, ["scan.pdf"], payload["question"], receipts
    if status == 400:
        with pytest.raises(InferenceError, match="HTTP 400 code json_validate_failed"):
            evidence.answer(*args)
        assert [r["schema"] for r in receipts] == ["Visual", "Draft"]
    else:
        result = evidence.answer(*args)
        verify_calls(receipts, visual=True)
        assert result.sources[0].visual and result.sources[0].page == 2
    assert len(requests) == 3
    assert requests[-1]["response_format"] == dict(type="json_schema", json_schema=structured_output(VisualReview))
    review_input = json.loads(requests[-1]["messages"][1]["content"])
    assert [c["field"] for c in review_input["claims"]] == ["answer", "explanation", "value"]
    assert review_input["evidence"] == [dict(evidence_id=1, passage=1, quote="Total: 84200.00")]
    assert "scan.pdf" not in str(requests[-1])


@pytest.mark.parametrize("raw,state", [
    (None, "null"), ("", "empty"), ("  \n", "whitespace"), ({"unknown": 1}, "non_string")
])
def test_unavailable_generation_has_no_invented_decoder_error(raw, state):
    response = httpx.Response(400, json={"error": {"failed_generation": raw}})
    details = error_details(response, Verdict)
    assert details["generation_state"] == state
    assert "local_error" not in details and "field" not in details
    assert error_details(httpx.Response(400, json={"error": {}}), Verdict)["generation_state"] == "missing"
    if isinstance(raw, str):
        assert diagnostic.inspect_generation(raw)["generation_state"] == state


def test_empty_field_preserves_only_safe_message_indicators():
    message = "Failed to validate: unexpected token PRIVATE"
    details = error_details(httpx.Response(400, json={"error": {
        "code": "json_validate_failed", "message": message, "failed_generation": "",
    }}), Verdict)
    assert details["markers"] == ["failed to validate", "unexpected token"]
    assert details["message_chars"] == len(message)
    assert details["generation_state"] == "empty" and "local_error" not in details
    assert "PRIVATE" not in repr(details)


@pytest.mark.parametrize("comparison_only", [True, False], ids=["isolated", "full"])
@pytest.mark.parametrize("outcome", ["empty_error", "negative", "accepted"])
def test_comparison_review_boundary(monkeypatch, capsys, wire, comparison_only, outcome):
    """Compare the two-invoice request with the standalone control on local transports."""
    from scripts import validate_v7_live as runner
    from scripts.check_intelligence import verify_comparison

    names = ["invoice.pdf", "other.txt"]
    amounts = ["84200.00", "53219.00"]
    rows = [dict(document=name, document_id=str(i), page=1, chunk_index=0,
                 text=f"Total: {amount}", visual=False)
            for i, (name, amount) in enumerate(zip(names, amounts))]
    pipe = SimpleNamespace(collection_ids={r["document"]: r["document_id"] for r in rows},
                           touch=lambda: None)
    draft = dict(status="supported", answer="A: 84200.00\nB: 53219.00\nA is higher.",
                 explanation="Both invoices state their totals.", values=amounts,
                 citations=[dict(passage=2, quote=rows[1]["text"]), dict(passage=1, quote=rows[0]["text"])])
    verdict = dict(grounded=True, addresses_question=outcome != "negative", covers_documents=True)
    control_requests, replies = wire
    replies.append(httpx.Response(200, json={"model": GROQ, "choices": [
        {"finish_reason": "stop", "message": {"content": json.dumps(dict.fromkeys(diagnostic.FIELDS, True))}}]}))
    diagnostic.probe()
    control, = control_requests
    capsys.readouterr()

    audit = runner.Audit(comparison_only=comparison_only)
    verdict_number = 2 if comparison_only else 8
    audit.catalog, audit.calls = 1, verdict_number - 2
    requests, receipts, reviews = [], [], []
    sent = []

    def respond(request):
        sent.append(request.content)
        body = json.loads(request.content)
        requests.append(body)
        stage = body["response_format"]["json_schema"]["name"]
        assert stage == ["Draft", "Verdict"][len(requests) - 1]
        if stage == "Verdict" and outcome == "empty_error":
            return httpx.Response(400, json={"error": {
                "code": "json_validate_failed", "type": "invalid_request_error",
                "message": "failed to validate PRIVATE failed_generation", "failed_generation": ""}})
        reply = {"answers": [{k: v for k, v in draft.items() if k != "status"}]} if stage == "Draft" else verdict
        return httpx.Response(200, json={"model": GROQ, "choices": [
            {"finish_reason": "stop", "message": {"content": json.dumps(reply)}}]})

    monkeypatch.setattr(evidence, "passages", lambda *args: rows)
    transport = httpx.MockTransport(lambda request: audit.observe(request, lambda: respond(request)))
    with httpx.Client(transport=transport) as client:
        monkeypatch.setattr(httpx, "post", client.post)

        def compare():
            return evidence.answer_v7(pipe, names, "Compare both invoice totals. Give both exact amounts.",
                                   receipts, on_review=lambda *args: reviews.append(True))

        if outcome == "empty_error":
            with pytest.raises(InferenceError, match="HTTP 400 code json_validate_failed"):
                compare()
            assert not reviews and len(receipts) == 1
            log = capsys.readouterr().out
            details = json.loads(log.split(f"AUDIT rejected {verdict_number} comparison Verdict ")[1])
            assert details["request_sha256"] == hashlib.sha256(sent[-1]).hexdigest()
            assert details["request_bytes"] == len(sent[-1])
            system_text = requests[-1]["messages"][0]["content"]
            assert details["review_input"]["system_sha256"] == hashlib.sha256(system_text.encode()).hexdigest()
            assert details["review_input"]["documents"] == details["review_input"]["citations"] == 2
            assert details["characters"] == 0 and details["generation_state"] == "empty"
            assert "local_error" not in details and "field" not in details
            assert details["review_input"]["supported"] is True
            assert details["review_input"]["comparison_rules"] is True
            assert details["review_input"]["excerpts_per_passage"] == [1, 1]
            assert not any(x in log for x in ("PRIVATE", "unit-secret", "offline-placeholder", "84200", "53219", "invoice.pdf"))
        elif outcome == "negative":
            with pytest.raises(InferenceError, match="evidence review rejected"):
                compare()
            assert reviews and receipts[-1]["review"]["addresses_question"] is False
        else:
            result = compare()
            assert reviews and [s.document for s in result.sources] == names[::-1]
            verify_comparison(result, receipts)

    assert len(requests) == 2 and audit.calls == verdict_number and receipts[0]["numeric_check"] == "passed"
    comparison = requests[-1]
    assert {k: v for k, v in comparison.items() if k != "messages"} == {
        k: v for k, v in control.items() if k != "messages"}
    assert comparison["response_format"] == {"type": "json_schema", "json_schema": structured_output(Verdict)}
    instruction, _ = diagnostic.review_fixture()
    system, user = comparison["messages"]
    assert evidence.DRAFT_COMPARISON_RULES in requests[0]["messages"][0]["content"]
    assert evidence.DRAFT_COMPARISON_RULES not in system["content"]
    assert system["content"].count(evidence.REVIEW_COMPARISON_RULES) == 1
    assert system["content"].replace(evidence.REVIEW_COMPARISON_RULES, "").startswith(instruction)
    assert system["content"].replace(evidence.REVIEW_COMPARISON_RULES, "") == control["messages"][0]["content"]
    context = json.loads(user["content"])
    assert context["proposal"] == draft
    assert [(p["passage"], p["document"], p["cited_excerpts"]) for p in context["passages"]] == [
        (1, "A", [rows[0]["text"]]), (2, "B", [rows[1]["text"]])]
