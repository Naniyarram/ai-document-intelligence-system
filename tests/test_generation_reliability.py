"""Offline wire fixtures. No credentials or live model responses are used."""

import json
from types import SimpleNamespace

import httpx
import pytest

from scripts.check_intelligence import verify_calls
from scripts.check_user_documents import STRUCTURED_QUESTION
from src.generation import evidence, model_pair


DRAFT = dict(answer="Employer: Beacon Systems\nRole: Engineer",
             explanation="The profile identifies the employer and role.",
             values=["Beacon Systems"], citations=[dict(passage=1, quote="Beacon Systems Engineer")])
OVERVIEW = dict(sections=[dict(line=line, excerpt_ids=[1]) for line in DRAFT["answer"].splitlines()],
                explanation=DRAFT["explanation"], values=DRAFT["values"])
VERDICT = dict(
    grounded=True, covers_documents=True, addresses_question=True,
    decisions=[dict(claim_id=i, decision="supported", evidence_ids=[1]) for i in (4, 3, 2, 1)],
)


SUMMARY = dict(VERDICT, release_scope="full", decisions={
    f"claim_{i}": dict(decision="supported", evidence_ids=dict(ref_1=1)) for i in (4, 3, 2, 1)
})


def wire_draft(content):
    return json.dumps({"answers": [content]})


@pytest.fixture
def exchange(monkeypatch):
    responses, requests, receipts = [], [], []
    pipe = SimpleNamespace(touch=lambda: None, collection_ids={"profile.pdf": "session-id"})
    row = dict(text="Beacon Systems Engineer", formatted="Beacon Systems\nEngineer",
               document="profile.pdf", document_id="session-id", page=1, chunk_index=0, visual=False)

    def post(url, **kwargs):
        requests.append(kwargs["json"])
        raw, end = responses.pop(0)
        if isinstance(raw, httpx.Response):
            return raw
        return httpx.Response(200, json={
            "model": evidence.GROQ,
            "usage": {"completion_tokens": 123},
            "choices": [{"finish_reason": end, "message": {"content": raw}}],
        })

    monkeypatch.setattr(httpx, "post", post)
    monkeypatch.setattr(model_pair, "limit", lambda: None)
    monkeypatch.setattr("src.providers.record", lambda *a, **kw: None)
    monkeypatch.setenv("GROQ_API_KEY", "unit-test")
    monkeypatch.setattr(evidence, "passages", lambda *a: [row])

    def run(question=STRUCTURED_QUESTION, *, visual=False):
        row["visual"] = visual
        return evidence.answer(pipe, ["profile.pdf"], question, receipts)

    return responses, requests, receipts, run


@pytest.mark.parametrize("raw,reason,field", [
    ('{"answer":"PRIVATE', "malformed JSON", "object"),
    ('{"status":"supported","status":"insufficient"}', "duplicate key", "object"),
    (wire_draft(dict(DRAFT, answer={"PRIVATE": "text"})), "string_type", "answer"),
    (wire_draft(dict(DRAFT, answer="X" * 801)), "string_too_long", "answer"),
    (wire_draft(dict(DRAFT, PRIVATE="unknown")), "extra_forbidden", "object"),
    (wire_draft(dict(DRAFT, citations=[dict(passage="1", quote="Engineer")])), "int_type", "citations"),
])
def test_focused_schema_error_has_one_clean_redraft(exchange, raw, reason, field):
    responses, requests, receipts, run = exchange
    responses.extend([(raw, "stop"), (wire_draft(DRAFT), "stop"), (json.dumps(VERDICT), "stop")])
    result = run("Which employer and role are shown?", visual=True)
    verify_calls(receipts, visual=False, indexed_visual=True)
    assert receipts[0]["validated"] is False
    assert (receipts[0]["reason"], receipts[0]["field"]) == (reason, field)
    assert receipts[0]["finish"] == "stop" and receipts[0]["completion_tokens"] == 123
    assert "PRIVATE" not in repr((requests, receipts))
    assert "profile.pdf" not in repr(requests)
    assert result.sources[0].page == 1 and result.sources[0].chunk_index == 0
    assert requests[0]["messages"][1] == requests[1]["messages"][1]
    for body, schema in zip(requests, ("Draft", "Draft", "VisualReview"), strict=True):
        fmt = body["response_format"]
        assert fmt["type"] == "json_schema"
        config = fmt["json_schema"]
        assert config["name"] == schema and config["strict"] is True
        shape = config["schema"]
        assert set(shape["required"]) == set(shape["properties"])
        assert shape["additionalProperties"] is False
        if schema == "Draft":
            assert shape["required"] == ["answers"]
            item = shape["properties"]["answers"]["items"]
            assert item["additionalProperties"] is False
            assert item["required"] == ["answer", "explanation", "values", "citations"]
            citation = item["properties"]["citations"]["items"]
            assert citation["additionalProperties"] is False
            assert citation["required"] == ["passage", "quote"]
    reviewed = json.loads(requests[-1]["messages"][1]["content"])
    assert reviewed["proposal"]["answer"] == result.answer
    assert reviewed["passages"][0]["text"] == "Beacon Systems\nEngineer"


@pytest.mark.parametrize("responses,reason", [
    ([('{"answer":', "length")], "token_limit"),
    ([('{"answer":', "stop")], "malformed JSON"),
    ([(wire_draft(OVERVIEW), "stop"), (json.dumps(dict(SUMMARY, grounded=False)), "stop")], "review rejected"),
    ([(wire_draft(OVERVIEW), "stop"), ('{"grounded":true}', "stop")], "missing"),
])
def test_incomplete_unverified_or_rejected_answers_never_released(exchange, responses, reason):
    queue, requests, _, run = exchange
    queue.extend(responses)
    with pytest.raises(model_pair.InferenceError, match=reason):
        run()
    assert len(requests) == len(responses)


def test_normalized_values_must_still_match_the_exact_citation():
    rows = [dict(text="Site: Café North", page=1, document="x", visual=False)]
    draft = evidence.Draft(status="supported", **dict(DRAFT, answer="Café North", explanation="Named site.",
                                  values=["Cafe\u0301\nNorth"],
                                  citations=[dict(passage=1, quote="Café  North")]))
    assert evidence.validated(draft, rows, ["x"]).values == ["Café North"]
    draft.citations[0].quote = "Cafe North"
    with pytest.raises(evidence.PassageCitationError):
        evidence.validated(draft, rows, ["x"])


@pytest.mark.parametrize("fault", [
    "missing", "duplicate", "unknown", "empty_ids", "bad_id", "duplicate_ids",
    "unsupported", "contradicted", "insufficient_evidence", "grounded",
    "addresses_question", "covers_documents", "non_boolean", "extra",
])
def test_summary_cannot_pass_on_incomplete_or_negative_review(exchange, fault):
    queue, requests, _, run = exchange
    review = json.loads(json.dumps(SUMMARY))
    rows = review["decisions"]
    if fault == "missing":
        rows.pop("claim_4")
    elif fault == "duplicate":
        rows["claim_5"] = rows["claim_4"]
    elif fault == "unknown":
        rows["claim_5"] = rows.pop("claim_4")
    elif fault in ("empty_ids", "bad_id", "duplicate_ids"):
        rows["claim_4"]["evidence_ids"] = {
            "empty_ids": dict(ref_1=0), "bad_id": dict(ref_1=2), "duplicate_ids": dict(ref_1=1, ref_2=1)
        }[fault]
    elif fault in ("unsupported", "contradicted", "insufficient_evidence"):
        rows["claim_4"]["decision"] = fault
    elif fault == "non_boolean":
        review["grounded"] = "true"
    else:
        review[fault] = False
    raw = json.dumps(review)
    if fault == "duplicate":
        raw = raw.replace('"claim_5"', '"claim_4"')
    queue.extend([(wire_draft(OVERVIEW), "stop"), (raw, "stop")])
    with pytest.raises(model_pair.InferenceError):
        run()
    assert not queue and len(requests) == 2


def test_summary_review_error_is_terminal_and_private(exchange):
    queue, requests, receipts, run = exchange
    error = httpx.Response(400, json={"error": {
        "code": "json_validate_failed", "message": "PRIVATE", "failed_generation": "PRIVATE",
    }})
    queue.extend([(wire_draft(OVERVIEW), "stop"), (error, None)])
    with pytest.raises(model_pair.InferenceError, match="HTTP 400 code json_validate_failed") as exc:
        run()
    assert len(requests) == 2 and [r["schema"] for r in receipts] == ["OverviewDraft"]
    assert "PRIVATE" not in str(exc.value) + repr(receipts)


@pytest.mark.parametrize("wrong", ["number", "value", "none"])
@pytest.mark.parametrize("visual", [True, False])
def test_claim_review_checks_each_reference_and_preserves_context(exchange, monkeypatch, wrong, visual):
    queue, requests, receipts, run = exchange
    rows = [dict(document="profile.pdf", document_id="session-id", page=i + 1, chunk_index=i,
                 text=text, visual=visual) for i, text in enumerate(["Budget 24", "Schedule 35", "Provisional only"])]
    monkeypatch.setattr(evidence, "passages", lambda *args: rows)
    draft = dict(DRAFT, answer="Budget 24\nSchedule 35", explanation="Both figures are provisional.",
                 values=["Schedule"], citations=[
                     dict(passage=2, quote="Schedule 35"), dict(passage=1, quote="Budget 24"),
                     dict(passage=3, quote="Provisional only")])
    decisions = [
        dict(claim_id=i, decision="supported", evidence_ids=ids)
        for i, ids in enumerate([[2], [1], [1, 2, 3], [1]], 1)
    ]
    if not visual:
        draft = dict(sections=[dict(line="Budget 24", excerpt_ids=[1, 3]),
                               dict(line="Schedule 35", excerpt_ids=[2])],
                     explanation=draft["explanation"], values=draft["values"])
        decisions[0]["evidence_ids"] = [1]
        decisions[1]["evidence_ids"] = [2]
        decisions[3]["evidence_ids"] = [2]
    if wrong == "number":
        decisions[0]["evidence_ids"] = [1] if visual else [3]
    if wrong == "value":
        decisions[3]["evidence_ids"] = [2] if visual else [1]
    rows.append(dict(rows[0], text="Subject to approval", page=4, chunk_index=3))
    if not visual:
        decisions[0]["evidence_ids"].append(0)
        decisions = {f"claim_{row['claim_id']}": dict(decision=row["decision"], evidence_ids={
            f"ref_{i}": ref for i, ref in enumerate(row["evidence_ids"], 1)})
                     for row in decisions}
    queue.extend([(wire_draft(draft), "stop"), (json.dumps(dict(VERDICT if visual else SUMMARY, decisions=decisions)), "stop")])
    question = "What figures are shown?" if visual else STRUCTURED_QUESTION
    if wrong != "none":
        reason = "literal_error" if wrong == "value" and not visual else "missing from its cited evidence"
        with pytest.raises(model_pair.InferenceError, match=reason):
            run(question)
    else:
        result = run(question)
        pages = [2, 1, 3] if visual else [1, 3, 2]
        assert [s.page for s in result.sources] == pages
        assert [s.chunk_index for s in result.sources] == [n - 1 for n in pages]
        assert receipts[-1]["decisions"] == {"supported": 4}
    payload = json.loads(requests[-1]["messages"][1]["content"])
    assert requests[-1]["response_format"]["json_schema"]["name"] == ("VisualReview" if visual else "SummaryReview")
    assert len(payload["passages"]) == 4 and len(payload["evidence"]) == 3
    assert [r["text"] for r in payload["claims"]] == [
        "Budget 24", "Schedule 35", draft["explanation"], "Schedule"]
    assert "profile.pdf" not in repr(payload) and "session-id" not in repr(payload)


def test_insufficient_summary_still_requires_independent_review(exchange):
    queue, requests, _, run = exchange
    empty = {"answers": []}
    queue.extend([(json.dumps(empty), "stop"), (json.dumps(dict(SUMMARY, release_scope="abstain", decisions={})), "stop")])
    assert run().status == "insufficient"
    payload = json.loads(requests[-1]["messages"][1]["content"])
    assert payload["claims"] == payload["evidence"] == [] and payload["passages"]


@pytest.mark.parametrize("field", ["answer", "explanation", "values", "citations"])
def test_abstention_cannot_carry_content(field):
    old = dict(status="insufficient", answer="", explanation="", citations=[], values=[])
    old[field] = DRAFT[field]
    with pytest.raises(model_pair.InferenceError, match="invalid insufficient-evidence"):
        evidence.validated(evidence.Draft(**old), [], ["a"])
    for mixed in (old, {"answers": [], field: old[field]}, {"answers": [old]}):
        with pytest.raises(model_pair.OutputError):
            model_pair.decode_output(json.dumps(mixed), evidence.Draft)


@pytest.mark.parametrize("raw", [
    "", "null", "{}", '{"answers": null}', '{"answers":[{}]}',
    '{"answers":[],"answers":[]}', '{"answers": [], "status": "insufficient"}',
    json.dumps({"answers": [DRAFT, DRAFT]}),
])
def test_malformed_response_never_becomes_abstention(raw):
    with pytest.raises(model_pair.OutputError):
        model_pair.decode_output(raw, evidence.Draft)


@pytest.mark.parametrize("reject", [None, "grounded", "addresses_question", "covers_documents"])
@pytest.mark.parametrize("visual", [False, True])
def test_review_abstention_against_every_passage(exchange, monkeypatch, reject, visual):
    queue, requests, receipts, run = exchange
    rows = [dict(document="profile.pdf", document_id="session-id", page=i + 1, chunk_index=i,
                 text=text, visual=visual) for i, text in enumerate(["Data engineer", "SQL and Python"])]
    monkeypatch.setattr(evidence, "passages", lambda *args: rows)
    verdict = dict(grounded=True, addresses_question=True, covers_documents=True)
    if reject:
        verdict[reject] = False
    response = dict(verdict, decisions=[]) if visual else verdict
    queue.extend([('{"answers":[]}', "stop"), (json.dumps(response), "stop")])
    question = "Which languages does the applicant speak?"
    if reject:
        with pytest.raises(model_pair.InferenceError, match="review rejected"):
            run(question)
    else:
        result = run(question)
        assert result.status == "insufficient" and not result.sources and not result.values
    assert [r["schema"] for r in receipts] == ["Draft", "VisualReview" if visual else "Verdict"]
    assert all(r["validated"] for r in receipts)
    assert receipts[-1]["proposal_status"] == "insufficient" and receipts[-1]["review"] == verdict
    original, review = [json.loads(r["messages"][1]["content"]) for r in requests]
    assert original["passages"] == review["passages"] and len(review["passages"]) == 2
    assert review["question"] == question and review["proposal"]["status"] == "insufficient"
    assert review["proposal"]["values"] == []
    if visual:
        assert review["claims"] == review["evidence"] == []
    else:
        assert review["proposal"]["citations"] == []


@pytest.mark.parametrize("fault", ["empty", "legacy", "duplicate", "wrong_id", "contradicted", "extra"])
def test_visual_answer_requires_complete_claim_review(exchange, monkeypatch, fault):
    queue, requests, _, run = exchange
    row = dict(document="profile.pdf", document_id="session-id", page=2, chunk_index=0,
               text="Balance: 400", visual=True)
    monkeypatch.setattr(evidence, "passages", lambda *args: [row])
    draft = dict(answer="400", explanation="The balance is labelled.", values=["400"],
                 citations=[dict(passage=1, quote="Balance: 400")])
    decisions = [dict(claim_id=i, decision="supported", evidence_ids=[1]) for i in (1, 2, 3)]
    review = dict(VERDICT, decisions=decisions)
    if fault == "legacy":
        del review["decisions"]
    elif fault == "duplicate":
        decisions[1]["claim_id"] = 1
    elif fault == "wrong_id":
        decisions[0]["evidence_ids"] = [2]
    elif fault == "contradicted":
        decisions[2]["decision"] = fault
    elif fault == "extra":
        review["extra"] = "PRIVATE"
    queue.extend([(wire_draft(draft), "stop"), ("" if fault == "empty" else json.dumps(review), "stop")])
    with pytest.raises(model_pair.InferenceError) as error:
        run("What balance is shown?")
    assert len(requests) == 2 and not queue and "PRIVATE" not in str(error.value)
    assert requests[-1]["response_format"]["json_schema"]["name"] == "VisualReview"
