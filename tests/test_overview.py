"""Exercise source selection and claim review without sending any documents."""
import json
from types import SimpleNamespace

import httpx
import pytest

from src.generation import evidence, model_pair

def refs(*ids):
    return {f"ref_{i}": ref for i, ref in enumerate(ids, 1)}


QUESTION = "explain the document?"
TEXT = ["Platform engineer at Beacon Labs. Built Python services.",
        "Education: North College. Awarded a degree in 2021."]
CONTENT = dict(sections=[dict(line="Education: North College in 2021", excerpt_ids=[2]),
                         dict(line="Role: Platform engineer", excerpt_ids=[1])],
               explanation="The profile describes employment and education.",
               values=["North College"])
REVIEW = dict(release_scope="full", grounded=True, addresses_question=True, covers_documents=True, decisions={
    f"claim_{i}": dict(decision="supported", evidence_ids=refs(*ids))
    for i, ids in enumerate([[2], [1], [1, 2], [2]], 1)
})


@pytest.fixture
def exchange(monkeypatch):
    requests, replies, receipts = [], [], []
    name = "private.pdf"
    pipe = SimpleNamespace(touch=lambda: None, collection_ids={name: "local-id"})
    rows = [dict(document=name, document_id="local-id", text=t, page=i + 1,
                 visual=False, chunk_index=i) for i, t in enumerate(TEXT)]

    def send(url, **kwargs):
        body = kwargs["json"]
        spec = body["response_format"]["json_schema"]
        assert spec["strict"] and spec["schema"]["additionalProperties"] is False
        assert name not in repr(body) and "local-id" not in repr(body)
        requests.append((spec["name"], json.loads(body["messages"][-1]["content"])))
        response = replies.pop(0)
        if isinstance(response, httpx.Response):
            return response
        text = response if isinstance(response, str) else json.dumps(response)
        return httpx.Response(200, json={
            "model": model_pair.GROQ,
            "choices": [{"finish_reason": "stop", "message": {"content": text}}],
        })

    monkeypatch.setattr(httpx, "post", send)
    monkeypatch.setattr(model_pair, "limit", lambda: None)
    monkeypatch.setattr("src.providers.record", lambda *args, **kw: None)
    monkeypatch.setenv("GROQ_API_KEY", "unit-test")
    monkeypatch.setattr(evidence, "passages", lambda *args: rows)

    def run(question=QUESTION):
        return evidence.answer(pipe, [name], question, receipts)

    return run, replies, requests, receipts


@pytest.mark.parametrize("question", [QUESTION, "Explain my résumé", "What is this PDF about?",
                                      "Describe the uploaded report in detail.", "Walk me through this file"])
def test_broad_intent(question):
    assert evidence.whole_document(question)


@pytest.mark.parametrize("question", ["Explain the amount in the document", "Explain the document's methods",
                                      "Explain the tax", "Explain my resume gaps", "Explain page 2"])
def test_topic_stays_focused(question):
    assert not evidence.whole_document(question)


def test_overview_links_out_of_order_selections_to_original_sources(exchange):
    run, replies, requests, receipts = exchange
    replies.extend([dict(answers=[CONTENT]), REVIEW])
    result = run()
    assert [r[0] for r in requests] == ["OverviewDraft", "SummaryReview"]
    assert requests[0][1]["excerpts"] == [dict(excerpt_id=i, visual=False, text=t) for i, t in enumerate(TEXT, 1)]
    assert requests[1][1]["evidence"] == [
        dict(evidence_id=2, passage=2, quote=TEXT[1]), dict(evidence_id=1, passage=1, quote=TEXT[0])]
    assert [(s.page, s.chunk_index, s.quote) for s in result.sources] == [(2, 1, TEXT[1]), (1, 0, TEXT[0])]
    assert all(s.document_id == "local-id" for s in result.sources)
    assert receipts[0]["numeric_check"] == "passed" and result.status == "supported"
    assert receipts[-1]["decisions"] == {"supported": 4}


@pytest.mark.parametrize("issue", [
    dict(excerpt_ids=[0]), dict(excerpt_ids=[-1]), dict(excerpt_ids=[3]),
    dict(excerpt_ids=[1, 1]), dict(excerpt_ids=[]), dict(excerpt_ids=["1"]),
    dict(excerpt_ids=[True]), dict(excerpt_ids=[1]), dict(quote="forged"),
    dict(sections=[dict(line="Graduated in 2022", excerpt_ids=[2])]), dict(values=["Unknown College"]),
])
def test_invalid_draft_never_reaches_review(exchange, issue):
    run, replies, requests, receipts = exchange
    if "excerpt_ids" in issue:
        issue = dict(sections=[dict(CONTENT["sections"][0], **issue), CONTENT["sections"][1]])
    replies.append(dict(answers=[dict(CONTENT, **issue)]))
    with pytest.raises(model_pair.InferenceError):
        run()
    assert len(requests) == 1 and receipts[0]["grounded"] is False
    assert "College" not in repr(receipts)


@pytest.mark.parametrize("issue", ["unsupported", "missing", "wrong_number", "bad_id", "global"])
def test_incomplete_or_unverified_overview_cannot_be_released(exchange, issue):
    run, replies, requests, _ = exchange
    review = json.loads(json.dumps(REVIEW))
    items = review["decisions"]
    if issue == "unsupported":
        items["claim_1"]["decision"] = "unsupported"
    elif issue == "missing":
        items.pop("claim_4")
    elif issue == "wrong_number":
        items["claim_1"]["evidence_ids"] = refs(1)
    elif issue == "bad_id":
        items["claim_1"]["evidence_ids"] = refs(0)
    else:
        review["covers_documents"] = False
    replies.extend([dict(answers=[CONTENT]), review])
    with pytest.raises(model_pair.InferenceError):
        run()
    assert len(requests) == 2


def test_abstention_must_be_reviewed(exchange):
    run, replies, requests, _ = exchange
    replies.extend([dict(answers=[]), dict(REVIEW, release_scope="abstain", decisions={})])
    assert run().status == "insufficient"
    assert len(requests[1][1]["passages"]) == 2 and not requests[1][1]["evidence"]


@pytest.mark.parametrize("bad", ['{"answers":', httpx.Response(400, json={
    "error": {"code": "json_validate_failed", "failed_generation": "sensitive"}})])
def test_no_provider_retry_or_disclosure(exchange, bad):
    run, replies, requests, receipts = exchange
    replies.append(bad)
    with pytest.raises(model_pair.InferenceError) as caught:
        run()
    assert len(requests) == 1
    assert "sensitive" not in str(caught.value) + repr(receipts)


def test_excerpt_boundaries_and_numeric_precision():
    text = "Analysis. " * 44 + "Total INR 1,234.00 with tax. " + "Methods " * 55 + "A"
    quotes = evidence.overview_excerpts([dict(text=text)])
    assert " ".join(c.quote for c in quotes) == text
    assert all(2 <= len(c.quote) <= 450 and c.passage == 1 for c in quotes)
    assert any("1,234.00" in c.quote for c in quotes)


def test_original_quote_error_reproduced_but_not_auto_corrected():
    rows = [dict(text="Data science | Python", page=1, document="example", visual=False)]
    citation = evidence.Citation(passage=1, quote="Data science: Python")
    with pytest.raises(evidence.PassageCitationError) as error:
        evidence.cited_source(citation, rows)
    assert error.value.reason == "quote is not a verbatim excerpt"


def test_summary_beyond_quote_limit_uses_verified_spans(monkeypatch):
    name = "report.pdf"
    rows = [dict(document=name, document_id="local-id", text="Data. " * 80 + "Outcome.",
                 page=2, chunk_index=4, visual=False)]
    pipe = SimpleNamespace(touch=lambda: None, collection_ids={name: "local-id"})
    monkeypatch.setattr(evidence, "passages", lambda *args: rows)
    receipts = []

    def draft(model, prompt, payload, schema, history):
        assert schema is evidence.OverviewDraft
        history.append({"schema": schema.__name__})
        return schema(answers=[dict(sections=[dict(line="Outcome", excerpt_ids=[2])], explanation="Outcome.", values=[])])

    def review(model, prompt, payload, schema, history):
        assert schema.__name__ == "SummaryReview"
        assert payload["evidence"][0]["passage"] == 1
        assert "Outcome." in payload["evidence"][0]["quote"]
        history.append({"schema": schema.__name__})
        return schema(**dict(REVIEW, decisions={
            f"claim_{i}": dict(decision="supported", evidence_ids=refs(2)) for i in (1, 2)}))

    monkeypatch.setattr(evidence, "ask_model", draft)
    monkeypatch.setattr("src.verification.validator.ask_model", review)
    result = evidence.answer(pipe, [name], "Summarize the document", receipts)
    assert result.sources[0].page == 2 and result.sources[0].chunk_index == 4
    assert [r["schema"] for r in receipts] == ["OverviewDraft", "SummaryReview"]


@pytest.mark.parametrize("question", [
    "Explain the document in structured way?", "Explain the document?",
    "Could you explain the document in a structured way, please?",
    "Explain the document in bullet points.", "Describe the attached report as a table.",
    "Explain the document using clear headings", "Give me an overview of this file in simple terms.",
    "Provide the structured summary for the provided document?",
])
def test_presentation_does_not_change_evidence_contract(exchange, question):
    run, replies, requests, receipts = exchange
    replies.extend([dict(answers=[CONTENT]), REVIEW])
    result = run(question)
    assert [name for name, _ in requests] == ["OverviewDraft", "SummaryReview"]
    assert all(body["question"] == question for _, body in requests)
    assert requests[1][1]["claims"][0]["allowed_evidence_ids"] == [2]
    assert result.answer == "Education: North College in 2021\nRole: Platform engineer"
    from scripts.check_intelligence import verify_calls
    verify_calls(receipts, visual=False, summary=True)


@pytest.mark.parametrize("question", [
    "Explain this document's limitations in a structured way", "Explain the document fees in detail",
    "Explain the tax in this document in simple terms", "Explain the education section in bullet points",
])
def test_format_does_not_broaden_a_factual_question(question):
    assert not evidence.whole_document(question)


def test_long_overview_is_reviewed_in_full(exchange):
    run, replies, requests, _ = exchange
    sections = [dict(line=f"{label}: " + TEXT[i] * 4, excerpt_ids=[i + 1])
                for i, label in [(0, "Role"), (1, "Degree"), (0, "Services"), (1, "Study")]]
    expected = "\n".join(section["line"] for section in sections)
    assert len(expected) > 800
    decisions = {f"claim_{i}": dict(decision="supported", evidence_ids=refs(*ids))
                 for i, ids in enumerate(([[1]] * 5 + [[2]] * 5) * 2 + [[1, 2], [2]], 1)}
    replies.extend([dict(answers=[dict(CONTENT, sections=sections)]), dict(REVIEW, decisions=decisions)])
    result = run("Explain the document in structured way?")
    assert result.answer == expected
    assert requests[1][1]["proposal"] == {"status": "supported"}
    claims = requests[1][1]["claims"]
    assert len(claims) == 22
    for i, line in enumerate(expected.splitlines()):
        assert " ".join(c["text"] for c in claims if c.get("line_index") == i) == line
    assert len(result.sources) == 2


@pytest.mark.parametrize("change,reason,field", [
    (dict(sections=[dict(line="x" * 801, excerpt_ids=[1])]), "string_too_long", "answers.sections.line"),
    (dict(explanation="x" * 801), "string_too_long", "answers.explanation"),
    (dict(sections=[]), "too_short", "answers.sections"),
    (dict(sections=[CONTENT["sections"][0]] * 9), "too_long", "answers.sections"),
    (dict(sections=[dict(line="abc", excerpt_ids=[1], PRIVATE="text")]), "extra_forbidden", "object"),
    (dict(sections=[dict(line="abc", excerpt_ids=["1"])]), "int_type", "answers.sections.excerpt_ids"),
])
def test_invalid_sections_identify_safe_field_and_stop(exchange, change, reason, field):
    run, replies, requests, receipts = exchange
    replies.append(dict(answers=[dict(CONTENT, **change)]))
    with pytest.raises(model_pair.OutputError) as caught:
        run()
    assert len(requests) == 1
    assert (caught.value.kind, caught.value.field) == (reason, field)
    assert "PRIVATE" not in str(caught.value) + repr(receipts)


def test_reviewer_cannot_swap_text_evidence_between_sections(exchange):
    run, replies, requests, _ = exchange
    review = json.loads(json.dumps(REVIEW))
    review["decisions"]["claim_2"]["evidence_ids"] = refs(2)
    replies.extend([dict(answers=[CONTENT]), review])
    with pytest.raises(model_pair.OutputError, match="literal_error"):
        run()
    assert len(requests) == 2


def test_number_in_different_section_is_not_sufficient(exchange):
    run, replies, requests, _ = exchange
    role = dict(line="Role in 2021", excerpt_ids=[1])
    replies.append(dict(answers=[dict(CONTENT, sections=[role, CONTENT["sections"][0]])]))
    with pytest.raises(evidence.NumericCitationError, match="outside section quotes"):
        run()
    assert len(requests) == 1


def test_strict_overview_wire_contract():
    config = model_pair.structured_output(evidence.OverviewDraft)
    assert config["strict"]
    root = config["schema"]
    item = root["properties"]["answers"]["items"]
    section = item["properties"]["sections"]["items"]
    for obj in [root, item, section]:
        assert obj["additionalProperties"] is False
        assert set(obj["required"]) == set(obj["properties"])
    assert set(section["properties"]) == {"line", "excerpt_ids"}
    assert section["properties"]["excerpt_ids"]["items"] == {"type": "integer"}


def summary_row(text):
    return dict(document="private.pdf", document_id="local-id", page=1, chunk_index=0,
                formatted=text, text=evidence.normalize(text), visual=False)


@pytest.mark.parametrize("text", [
    "Warranty\nCoverage lasts 12 months.",
    "Warranty\nCoverage lasts 12 months.\n\nWarranty\nConditions apply.",
    "Warranty\nCoverage lasts 12 months.\n\nSee the agreement for exclusions.",
])
def test_single_topic_needs_only_one_verified_finding(exchange, monkeypatch, text):
    run, replies, requests, _ = exchange
    monkeypatch.setattr(evidence, "passages", lambda *args: [summary_row(text)])
    content = dict(sections=[dict(line="Warranty: 12 months", excerpt_ids=[1])],
                   explanation="The agreement states the coverage period.", values=[])
    replies.extend([dict(answers=[content]), dict(REVIEW, decisions={
        f"claim_{i}": dict(decision="supported", evidence_ids=refs(1)) for i in (1, 2)})])
    result = run("Provide a structured summary of this agreement.")
    assert "headings" not in requests[0][1]
    assert result.status == "supported" and result.answer == "Warranty: 12 months"
    assert result.section_sources == [[1]]


def test_two_column_summary_requires_two_topics_even_with_one_excerpt(exchange, monkeypatch):
    from scripts.check_intelligence import verify_calls
    from scripts.check_user_documents import STRUCTURED_QUESTION, column_resume
    from src.ingestion.guarded import parse

    run, replies, requests, receipts = exchange
    page, = parse("profile.pdf", "application/pdf", column_resume())
    monkeypatch.setattr(evidence, "passages", lambda *args: [summary_row(page["text"])])
    content = dict(first_topic=dict(line="Education: Northbridge College", excerpt_ids=[1]),
                   second_topic=dict(line="Experience: Beacon Systems", excerpt_ids=[1]),
                   additional_topics=[], explanation="The profile lists education and employment.", values=[])
    replies.extend([dict(answers=[content]), dict(REVIEW, decisions={
        f"claim_{i}": dict(decision="supported", evidence_ids=refs(1)) for i in (1, 2, 3)})])
    result = run(STRUCTURED_QUESTION)
    verify_calls(receipts, visual=False, summary=True)
    assert requests[0][1]["headings"] == ["Education", "Experience"]
    assert len(requests[0][1]["excerpts"]) == 1
    assert result.answer.splitlines() == ["Education: Northbridge College", "Experience: Beacon Systems"]
    assert result.section_sources == [[1], [1]]
    source, = result.sources
    assert (source.page, source.chunk_index, source.document_id) == (1, 0, "local-id")
    assert "Northbridge College" in source.quote and "Beacon Systems" in source.quote


@pytest.mark.parametrize("fault", ["missing", "duplicate", "wrong_id", "wrong_number", "rejected"])
def test_multi_topic_summary_still_requires_independent_support(exchange, monkeypatch, fault):
    run, replies, requests, _ = exchange
    row = summary_row("Methods\nInspected 20 units.\n\nResults\nFound 3 defects.")
    monkeypatch.setattr(evidence, "passages", lambda *args: [row])
    fmt = model_pair.structured_output(evidence.MultiTopicDraft)
    item = fmt["schema"]["properties"]["answers"]["items"]
    assert fmt["strict"] and {"first_topic", "second_topic"} <= set(item["required"])
    content = dict(first_topic=dict(line="Methods: inspected 20 units", excerpt_ids=[1]),
                   second_topic=dict(line="Results: 3 defects", excerpt_ids=[1]),
                   additional_topics=[], explanation="The report states the findings.", values=[])
    replies.append(dict(answers=[content]))
    if fault == "missing":
        del content["second_topic"]
    elif fault == "duplicate":
        content["second_topic"] = content["first_topic"]
    elif fault == "wrong_id":
        content["second_topic"]["excerpt_ids"] = [2]
    elif fault == "wrong_number":
        content["second_topic"]["line"] = "Results: 4 defects"
    else:
        decisions = {f"claim_{i}": dict(decision="supported", evidence_ids=refs(1)) for i in (1, 2, 3)}
        decisions["claim_2"] = dict(decision="unsupported", evidence_ids=refs(0))
        replies.append(dict(REVIEW, decisions=decisions))
    with pytest.raises(model_pair.InferenceError):
        run()
    assert len(requests) == (2 if fault == "rejected" else 1)


@pytest.mark.parametrize("reason", ["unsupported", "contradicted", "insufficient_evidence"])
@pytest.mark.parametrize("claim_id", [1, 2, 3, 4])
def test_partial_requires_independent_support_and_explicit_approval(exchange, reason, claim_id):
    run, replies, requests, receipts = exchange
    review = json.loads(json.dumps(REVIEW))
    review["release_scope"] = "partial"
    review["decisions"][f"claim_{claim_id}"].update(decision=reason, evidence_ids=refs(0, 0) if claim_id == 3 else refs(0))
    review["decisions"] = dict(reversed(list(review["decisions"].items())))
    replies.extend([dict(answers=[CONTENT]), review])
    result = run()
    keep = [i for i in (1, 2) if i != claim_id]
    assert result.status == "partial"
    assert result.answer.splitlines() == [CONTENT["sections"][i - 1]["line"] for i in keep]
    assert not result.values and not result.explanation
    assert [s.page for s in result.sources] == [3 - i for i in keep]
    assert result.section_sources == [[i + 1] for i in range(len(keep))]
    assert receipts[-1]["decisions"] == {"supported": 3, reason: 1}
    assert receipts[-1]["proposal_status"] == "partial"
    assert len(requests) == 2 and "College" not in repr(receipts)


@pytest.mark.parametrize("fault", [
    "grounded", "addresses_question", "covers_documents", "withhold", "abstain",
    "empty", "invented", "missing_scope", "extra", "missing", "wrong_section",
])
def test_partial_does_not_override_failed_review_or_bad_references(exchange, fault):
    run, replies, requests, receipts = exchange
    review = json.loads(json.dumps(REVIEW))
    review["release_scope"] = "partial"
    first, second = (review["decisions"][k] for k in ("claim_1", "claim_2"))
    first.update(decision="unsupported", evidence_ids=refs(0))
    if fault in ("grounded", "addresses_question", "covers_documents"):
        review[fault] = False
    elif fault in ("withhold", "abstain"):
        review["release_scope"] = fault
    elif fault == "missing_scope":
        del review["release_scope"]
    elif fault == "empty":
        second.update(decision="contradicted", evidence_ids=refs(0))
    elif fault == "invented":
        first["evidence_ids"] = refs(99)
    elif fault == "wrong_section":
        second["evidence_ids"] = refs(2)
    elif fault == "extra":
        review["decisions"]["claim_5"] = first
    else:
        review["decisions"].pop("claim_3")
    replies.extend([dict(answers=[CONTENT]), review])
    with pytest.raises(model_pair.InferenceError):
        run()
    assert len(requests) == 2 and "College" not in repr(receipts)


def test_conflicting_term_removed_without_hiding_qualification(exchange, monkeypatch):
    run, replies, requests, _ = exchange
    rows = [dict(document="private.pdf", document_id="local-id", text=t, page=i + 1,
                 visual=False, chunk_index=i) for i, t in enumerate([
                     "Term is annual. Service is advisory.", "Term is monthly. Excludes legal advice."])]
    monkeypatch.setattr(evidence, "passages", lambda *args: rows)
    sections = [dict(line="Term is annual.", excerpt_ids=[1]),
                dict(line="Advisory service excludes legal advice.", excerpt_ids=[2, 1])]
    replies.extend([dict(answers=[dict(sections=sections, explanation="Annual service.", values=[])]),
                    dict(REVIEW, release_scope="partial", decisions={
                        "claim_2": dict(decision="supported", evidence_ids=refs(2, 1)),
                        "claim_3": dict(decision="contradicted", evidence_ids=refs(0, 0)),
                        "claim_1": dict(decision="contradicted", evidence_ids=refs(0))})])
    result = run("Summarize the agreement")
    assert len(requests[1][1]["passages"]) == 2
    assert result.answer == sections[1]["line"] and not result.explanation
    assert result.section_sources == [[2, 1]] and [s.page for s in result.sources] == [1, 2]


def test_overview_across_more_than_nine_excerpts(exchange, monkeypatch):
    run, replies, _, _ = exchange
    rows = [dict(document="private.pdf", document_id="local-id", chunk_index=i - 1,
                 page=i, visual=False, text=f"Quarterly result for region {i}.") for i in range(1, 13)]
    monkeypatch.setattr(evidence, "passages", lambda *args: rows)
    sections = [dict(line=f"Results for regions {i} and {i+1}.", excerpt_ids=[i, i+1])
                for i in range(1, 13, 2)]
    decisions = {f"claim_{i}": dict(decision="supported", evidence_ids=refs(*s["excerpt_ids"]))
                 for i, s in enumerate(sections, 1)}
    decisions["claim_7"] = dict(decision="supported", evidence_ids=refs(1, *([0] * 8)))
    replies.extend([dict(answers=[dict(sections=sections, explanation="Quarterly results.", values=[])]),
                    dict(REVIEW, decisions=decisions)])
    result = run()
    assert [s.page for s in result.sources] == list(range(1, 13))
    assert result.section_sources == [s["excerpt_ids"] for s in sections]


@pytest.mark.parametrize("field", ["page_number", "chunk_index", "source_file", "document_id"])
def test_missing_or_changed_source_never_reaches_generation(monkeypatch, field):
    from src.ingestion.guarded import InvalidUpload

    pipe = SimpleNamespace(touch=lambda: None, collection_ids={"doc": "id"},
                           pool=SimpleNamespace(reranker=None))
    meta = dict(source_file="doc", document_id="id", chunk_index=0, page_number=0)
    del meta[field]
    monkeypatch.setattr(evidence, "search", lambda *a, **kw: [dict(metadata=meta, text="sample")])
    with pytest.raises(InvalidUpload, match="metadata"):
        evidence.answer(pipe, ["doc"], QUESTION, [])


@pytest.mark.parametrize("count", [0, 1, 7, 25])
def test_summary_schema_requires_exact_claim_slots(count):
    from src.verification.claims import summary_review_schema
    schema = summary_review_schema([dict(claim_id=f"claim_{i}", field="answer", allowed_evidence_ids=[1])
                                    for i in range(1, count + 1)])
    fmt = model_pair.structured_output(schema)
    slots = fmt["schema"]["properties"]["decisions"]
    keys = [f"claim_{i}" for i in range(1, count + 1)]
    assert fmt["name"] == "SummaryReview" and fmt["strict"]
    assert slots["type"] == "object" and not slots["additionalProperties"]
    assert list(slots["properties"]) == slots["required"] == keys
    for decision in slots["properties"].values():
        assert not decision["additionalProperties"]
        assert set(decision["required"]) == {"decision", "evidence_ids"}
    reply = dict(REVIEW, decisions={key: dict(decision="supported", evidence_ids=refs(1)) for key in reversed(keys)})
    parsed = model_pair.decode_output(json.dumps(reply), schema)
    assert list(dict(parsed.decisions)) == keys
    for bad in ([], dict(reply["decisions"], unexpected={}), *([{}] if count else [])):
        with pytest.raises(model_pair.OutputError):
            model_pair.decode_output(json.dumps(dict(reply, decisions=bad)), schema)


def test_multiline_sections_and_explanation_keep_their_draft_boundaries(exchange):
    run, replies, requests, _ = exchange
    content = dict(CONTENT, sections=[
        dict(line="Education:\nNorth College in 2021", excerpt_ids=[2]),
        dict(line="Role: Platform engineer", excerpt_ids=[1])],
        explanation="Employment is listed.\nEducation is listed.")
    decisions = {f"claim_{i}": dict(decision="supported", evidence_ids=refs(*ids))
                 for i, ids in enumerate([[2], [1], [1, 0], [2, 0], [2]], 1)}
    replies.extend([dict(answers=[content]), dict(REVIEW, decisions=decisions)])
    result = run()
    claims = requests[-1][1]["claims"]
    assert [c["claim_id"] for c in claims] == list(decisions)
    assert [c["text"] for c in claims] == [*result.answer.splitlines(), *result.explanation.splitlines(), *result.values]
    assert claims[2]["line"] == claims[3]["line"] == result.explanation
    assert result.section_sources == [[1], [2]]


def test_duplicate_review_object_key_cannot_overwrite_a_rejection(exchange):
    run, replies, requests, receipts = exchange
    raw = json.dumps(REVIEW).replace('"claim_1":', '"claim_1":{"decision":"contradicted","evidence_ids":[]}, "claim_1":')
    replies.extend([dict(answers=[CONTENT]), raw])
    with pytest.raises(model_pair.OutputError, match="duplicate key"):
        run()
    assert len(requests) == 2 and not receipts[-1]["validated"]


def test_topic_explanation_keeps_continuation_as_separate_evidence():
    def hit(index, page=0, uid="owner", title="Methods", score=.01):
        return dict(metadata=dict(document_id=uid, page_number=page, chunk_index=index, section_title=title),
                    reranker_score=score)
    first, continuation = hit(2, score=.95), hit(3)
    hits = [first, hit(3, page=1), hit(3, uid="other"), hit(3, title="Findings"), hit(4), continuation]
    assert evidence.select_context(hits, "Explain the methods", 3) == [first, continuation]
    assert evidence.select_context(hits, "What is the trial date?", 3) == [first]
    assert evidence.select_context(hits, "Explain the methods", 1) == [first]


@pytest.mark.parametrize("question", [
    "Explain the document in structured way?", "Explain the document section by section.",
    "Summarize this document.",
])
@pytest.mark.parametrize("marker", [".", ")"])
def test_outline_labels_are_presentation_only(exchange, question, marker):
    run, replies, requests, receipts = exchange
    sections = [dict(section, line=f"{i}{marker} " + section["line"])
                for i, section in enumerate(CONTENT["sections"], 1)]
    replies.extend([dict(answers=[dict(CONTENT, sections=sections)]), REVIEW])
    result = run(question)
    assert [r[0] for r in requests] == ["OverviewDraft", "SummaryReview"]
    assert result.answer == "Education: North College in 2021\nRole: Platform engineer"
    assert result.section_sources == [[1], [2]]
    assert [c["text"] for c in requests[1][1]["claims"][:2]] == result.answer.splitlines()
    assert receipts[0]["numeric_check"] == "passed"


@pytest.mark.parametrize("line,location", [
    ("Experience in 2021", "other excerpt"),
    ("2023. Experience", "absent from excerpts"),
    ("1.25 years of experience", "absent from excerpts"),
    ("1 project", "absent from excerpts"),
    ("1. Role: 9000 projects", "absent from excerpts"),
])
def test_numeric_mismatch_is_private_and_never_reassigned(exchange, line, location):
    run, replies, requests, receipts = exchange
    sections = [dict(line=line, excerpt_ids=[1]), dict(line="2. Education", excerpt_ids=[2])]
    replies.append(dict(answers=[dict(CONTENT, sections=sections)]))
    with pytest.raises(evidence.NumericCitationError, match="outside section quotes"):
        run()
    assert len(requests) == 1 and receipts[0]["section"] == 1
    assert receipts[0]["location"] == location and receipts[0]["numeric_issue"]
    assert line not in repr(receipts) and "9000" not in repr(receipts)


@pytest.mark.parametrize("marker", ["[E2021]", "[2021]", "excerpt 2021", "[E2, E2021]"])
def test_inline_citation_cannot_impersonate_a_supported_number(exchange, marker):
    run, replies, requests, receipts = exchange
    sections = [dict(line="Education " + marker, excerpt_ids=[2])]
    replies.append(dict(answers=[dict(CONTENT, sections=sections)]))
    with pytest.raises(evidence.PassageCitationError):
        run()
    assert len(requests) == 1
    assert (receipts[0]["field"], receipts[0]["section"]) == ("line", 1)


@pytest.mark.parametrize("marker", ["[E1]", "[1]", "excerpt 1", "passage #1"])
def test_summary_explanation_cannot_add_references(exchange, marker):
    from scripts.check_user_documents import STRUCTURED_QUESTION

    run, replies, requests, receipts = exchange
    text = "Private wording " + marker
    replies.append(dict(answers=[dict(CONTENT, explanation=text)]))
    with pytest.raises(evidence.PassageCitationError) as failure:
        run(STRUCTURED_QUESTION)
    assert [stage for stage, _ in requests] == ["OverviewDraft"]
    assert failure.value.reason == "inline citation outside excerpt_ids"
    assert receipts[0]["field"] == "explanation" and "section" not in receipts[0]
    assert receipts[0]["grounded"] is False
    assert text not in repr(receipts)


@pytest.mark.parametrize("schema,prompt", [
    (evidence.OverviewDraft, evidence.OVERVIEW_PROMPT),
    (evidence.AnalysisDraft, evidence.ANALYSIS_PROMPT),
])
def test_excerpt_contract_applies_to_both_prose_fields(schema, prompt):
    definitions = schema.model_json_schema()["$defs"]
    content = definitions["OverviewContent" if schema is evidence.OverviewDraft else "Findings"]
    line = definitions["OverviewSection"]["properties"]["line"]
    explanation = content["properties"]["explanation"]
    for instruction in (prompt, line["description"], explanation["description"]):
        assert "excerpt_ids" in instruction and "without inline citations" in instruction


@pytest.mark.parametrize("amount", ["12 %", "12\u00a0%", "12%"])
def test_percent_is_one_fact_in_both_directions(amount):
    assert evidence.prose_facts(amount) == {"12%"}
    assert not evidence.complete_excerpt("12", amount)
    assert evidence.complete_excerpt(amount, amount)


@pytest.mark.parametrize("fact", ["2021 to 2024", "2021 – 2024", "12.80 %"])
def test_excerpt_split_keeps_a_number_with_its_unit_or_range(fact):
    text = "x " * 222 + fact + " in this region."
    excerpts = evidence.overview_excerpts([dict(text=text)])
    assert " ".join(s.quote for s in excerpts) == text
    assert any(fact in s.quote for s in excerpts)


@pytest.mark.parametrize("kind,first,second,claim", [
    ("invoice", "Subtotal 1,000.00.", "Tax 18.00 %.", "Subtotal 1000.00 and tax 18.00%."),
    ("receipt", "Paid 23.50.", "Items 3.", "Paid 23.50 for 3 items."),
    ("financial statement", "Loss -1,203.40.", "Period 2020 to 2022.", "Loss -1203.40 for 2020–2022."),
    ("agreement", "Term 2021–2024.", "Notice 60 days.", "Term 2021 to 2024 with 60 days notice."),
    ("report", "Tested 45 devices.", "Failure rate 4.0%.", "45 devices tested, failure rate 4.0 %."),
    ("form", "Filed 2024-04-12.", "Dependants 2.", "Filed 2024-04-12 with 2 dependants."),
    ("table", "April | 465", "May | 771", "April 465 and May 771."),
    ("scanned PDF", "Booking code 8142.", "Charge 236.00.", "Booking 8142 charged 236.00."),
])
def test_multi_page_facts_are_bound_and_rechecked_per_section(exchange, monkeypatch, kind, first, second, claim):
    run, replies, requests, _ = exchange
    rows = [dict(document="private.pdf", document_id="local-id", page=i, chunk_index=i - 1,
                 visual=kind == "scanned PDF", text=t) for i, t in enumerate([first, second], 1)]
    monkeypatch.setattr(evidence, "passages", lambda *args: rows)
    section = dict(line="• " + claim, excerpt_ids=[2, 1])
    draft = dict(answers=[dict(sections=[section], explanation="Both entries are shown.", values=[])])
    decisions = {f"claim_{i}": dict(decision="supported", evidence_ids=refs(1, 2)) for i in (1, 2)}
    replies.extend([draft, dict(REVIEW, decisions=decisions)])
    question = f"Summarize this {kind}."
    result = run(question)
    assert result.answer == section["line"]
    assert [s.page for s in result.sources] == [2, 1]
    assert result.section_sources == [[2, 1]]
    assert requests[1][1]["claims"][0]["allowed_evidence_ids"] == [2, 1]
    decisions["claim_1"]["evidence_ids"] = refs(1, 0)
    replies.extend([draft, dict(REVIEW, decisions=decisions)])
    with pytest.raises(model_pair.InferenceError, match="Claim number missing"):
        run(question)


def test_split_passage_has_one_public_id_namespace(exchange, monkeypatch):
    run, replies, requests, _ = exchange
    rows = [dict(document="private.pdf", document_id="local-id", text="Entry. " * 62 + "Final amount 128.00.",
                 visual=False, page=3, chunk_index=7)]
    monkeypatch.setattr(evidence, "passages", lambda *args: rows)
    section = dict(line="Final amount: 128.00", excerpt_ids=[2])
    replies.extend([dict(answers=[dict(sections=[section], explanation="The amount is stated.", values=[])]),
                    dict(REVIEW, decisions={f"claim_{i}": dict(decision="supported", evidence_ids=refs(2))
                                            for i in (1, 2)})])
    result = run()
    excerpts = requests[0][1]["excerpts"]
    assert [x["excerpt_id"] for x in excerpts] == [1, 2]
    assert all("passage" not in x for x in excerpts)
    assert requests[1][1]["evidence"] == [dict(evidence_id=2, passage=1, quote=excerpts[1]["text"])]
    assert (result.sources[0].page, result.sources[0].chunk_index) == (3, 7)


def test_section_three_receipt_does_not_identify_the_missing_number(exchange):
    run, replies, requests, receipts = exchange
    for quantity in (72141, 83412):
        third = dict(line=f"Delivered {quantity} projects.", excerpt_ids=[1, 2])
        replies.append(dict(answers=[dict(CONTENT, sections=[*CONTENT["sections"], third])]))
        with pytest.raises(evidence.NumericCitationError) as rejected:
            run("Explain the document?")
        receipt = receipts[-1]
        assert receipt["section"] == 3
        assert receipt["numeric_issue"] == "other_number"
        assert receipt["location"] == "absent from excerpts"
        assert str(quantity) not in repr(receipt) + str(rejected.value)
    assert [name for name, _ in requests] == ["OverviewDraft", "OverviewDraft"]


def test_section_three_requires_its_own_evidence_at_both_stages(exchange):
    run, replies, requests, _ = exchange
    third = dict(line="Graduation year: 2021", excerpt_ids=[2])
    proposal = dict(answers=[dict(CONTENT, sections=[*CONTENT["sections"], third])])
    decisions = {f"claim_{i}": dict(decision="supported", evidence_ids=refs(*ids))
                 for i, ids in enumerate([[2], [1], [2], [1, 2], [2]], 1)}
    replies.extend([proposal, dict(REVIEW, decisions=decisions)])
    answer = run("Explain the document?")
    assert answer.section_sources[2] == [1] and answer.sources[0].page == 2
    assert requests[1][1]["claims"][2]["allowed_evidence_ids"] == [2]
    decisions["claim_3"]["evidence_ids"] = refs(1)
    replies.extend([proposal, dict(REVIEW, decisions=decisions)])
    with pytest.raises(model_pair.OutputError, match="literal_error"):
        run("Explain the document?")


@pytest.mark.parametrize("dash", ["-", "‐", "‑", "‒", "–", "—", "﹣", "－"])
def test_model_identifier_is_one_fact_across_typographic_dashes(dash):
    source = "Qwen2.5-VL-7B"
    claim = source.replace("-", dash)
    assert evidence.prose_facts(claim) == evidence.prose_facts(source) == {source}
    assert evidence.complete_excerpt(claim, f"Integrated {claim}.")
    for fragment in ("2.5", "7", "7B", claim[:-1], claim[-3:]):
        assert not evidence.complete_excerpt(fragment, claim)
    assert evidence.prose_facts(f"2021{dash}2024") == evidence.prose_facts("2021 to 2024")


@pytest.mark.parametrize("source,claim", [
    ("Engine-v3.2.1-XL", "Engine‑v3.2.1–XL"),
    ("Engine−v3.2−XL", "Engine-v3.2-XL"),
    ("v2.10.6", "v2.10.6"),
    ("10+ document formats", "10+ formats"),
    ("20-question benchmark", "20‑question test"),
    ("1.00 retrieval recall@K", "Recall 1.00"),
    ("0.933 key-fact recall", "Recall 0.933"),
    ("Loss -5,100.00", "Loss −5100.00"),
    ("USD1,245.50", "USD 1245.50"),
    ("INR-2,000.00", "INR -2000.00"),
    ("2024-03-12", "2024‑03‑12"),
    ("5–10 days", "5-10 days"),
    ("5 – 10 days", "5-10 days"),
    ("12.5%–15%", "12.5% - 15%"),
    ("Rate 12.50 %", "12.50%"),
])
def test_equivalent_numeric_facts(source, claim):
    facts = evidence.prose_facts(claim)
    assert facts and facts == evidence.prose_facts(source)


@pytest.mark.parametrize("source,claim", [
    ("Qwen2.5-VL-7B", "7 devices"),
    ("Qwen2.5-VL-7B", "Loss -7"),
    ("Qwen2.5-VL-7B and 8 devices", "Qwen2.5-VL-8B"),
    ("Qwen2.5-VL-7B", "Qwen2.5-XL-7B"),
    ("Versions 2.5 and 7", "Qwen2.5‑VL‑7B"),
    ("BM25", "25 devices"),
    ("Engine-3.12 and 1", "Engine-3.12.1"),
    ("1.00", "1.0"),
    ("10 formats", "10+ formats"),
    ("-7%", "7%"),
    ("USD1,245.50", "245.50"),
    ("INR-2,000.00", "2000.00"),
    ("Rate12.5%", "12.5"),
    ("7%", "7"),
    ("2024-03-12", "2024-12-03"),
    ("5–10 days", "10–5 days"),
])
def test_distinct_facts_are_not_interchangeable(source, claim):
    assert evidence.prose_facts(claim) - evidence.prose_facts(source)


def test_section_three_identifier_matches_only_its_own_evidence(exchange, monkeypatch):
    run, replies, requests, receipts = exchange
    texts = [
        "Platform description.", "System evaluation.", "Unrelated count 7.",
        "Built a multimodal RAG pipeline supporting 10+ document formats with BM25 + dense retrieval.",
        "Integrated Qwen2.5-VL-7B. A 20-question benchmark: 1.00 retrieval recall@K and 0.933 key-fact recall.",
    ]
    rows = [dict(document="private.pdf", document_id="local-id", page=i, chunk_index=i - 1,
                 visual=False, text=t) for i, t in enumerate(texts, 1)]
    monkeypatch.setattr(evidence, "passages", lambda *args: rows)
    line = ("Platform: 10+ document formats, Qwen2.5‑VL‑7B, BM25 + dense retrieval. "
            "1.00 retrieval recall@K and 0.933 key‑fact recall on a 20‑question benchmark.")
    sections = [dict(line=texts[i - 1], excerpt_ids=[i]) for i in (1, 2)]
    sections.append(dict(line=line, excerpt_ids=[4, 5]))
    draft = dict(answers=[dict(sections=sections, explanation="Project details.", values=[])])
    decisions = {f"claim_{i}": dict(decision="supported", evidence_ids=refs(*ids))
                 for i, ids in enumerate([[1], [2], [4, 5], [4, 0, 0, 0]], 1)}
    review = dict(REVIEW, decisions=decisions)
    replies.extend([draft, review])
    answer = run("Explain the document?")
    assert answer.status == "supported" and answer.answer.splitlines()[2] == line
    assert receipts[0]["numeric_check"] == "passed"
    assert requests[1][1]["claims"][2]["allowed_evidence_ids"] == [4, 5]
    matching = [x["evidence_id"] for x in requests[1][1]["evidence"]
                if evidence.prose_facts("Qwen2.5‑VL‑7B") <= evidence.prose_facts(x["quote"])]
    assert matching == [5]
    source = answer.sources[answer.section_sources[2][1] - 1]
    assert (source.document_id, source.page, source.chunk_index, source.quote) == ("local-id", 5, 4, texts[4])

    decisions["claim_3"]["evidence_ids"] = refs(4, 0)
    replies.extend([draft, review])
    with pytest.raises(model_pair.InferenceError, match="Claim number missing"):
        run()
    sections[2].update(line="Used Qwen2.5‑VL‑7B.", excerpt_ids=[3, 4])
    replies.append(draft)
    with pytest.raises(evidence.NumericCitationError) as err:
        run()
    assert err.value.section == 3 and err.value.location == "other excerpt"


def test_claim_eight_can_use_late_ids_without_copying_the_entire_summary(exchange, monkeypatch):
    run, replies, requests, receipts = exchange
    rows = [dict(document="private.pdf", document_id="local-id", chunk_index=i - 1,
                 page=i, visual=False, text=f"Region {i} participates.")
            for i in range(1, 15)]
    monkeypatch.setattr(evidence, "passages", lambda *args: rows)
    sections = [dict(line=f"Regions {i} and {i + 1} participate.", excerpt_ids=[i, i + 1])
                for i in range(1, 15, 2)]
    content = dict(sections=sections, explanation="Participation includes regions 1 and 14.", values=[])
    decisions = {f"claim_{i}": dict(decision="supported", evidence_ids=refs(*s["excerpt_ids"]))
                 for i, s in enumerate(sections, 1)}
    decisions["claim_8"] = dict(decision="supported", evidence_ids=refs(1, 14, *([0] * 7)))
    replies.extend([dict(answers=[content]), dict(REVIEW, decisions=decisions)])
    result = run("Explain the document?")
    assert requests[1][1]["claims"][7] == dict(claim_id="claim_8", field="explanation",
                                               text=content["explanation"], allowed_evidence_ids=list(range(1, 15)))
    assert result.status == "supported" and len(result.sources) == 14
    assert [src.page for src in result.sources] == list(range(1, 15))
    assert result.section_sources == [s["excerpt_ids"] for s in sections]
    assert receipts[-1]["decisions"] == {"supported": 8}

    decisions["claim_8"]["evidence_ids"] = refs(1, *([0] * 8))
    replies.extend([dict(answers=[content]), dict(REVIEW, decisions=decisions)])
    with pytest.raises(model_pair.InferenceError, match="Claim number missing"):
        run()


@pytest.mark.parametrize("ids,reason", [
    (list(range(1, 11)), "model_type"),
    (refs(*range(1, 11)), "extra_forbidden"),
    (refs(1, 1, 0, 0, 0, 0, 0, 0, 0), "value_error"),
    (refs(1, 0, 2, 0, 0, 0, 0, 0, 0), "value_error"),
    (refs(0, 0, 0, 0, 0, 0, 0, 0, 0), "value_error"),
    (refs(1), "missing"),
    (refs(99, 0, 0, 0, 0, 0, 0, 0, 0), "literal_error"),
    (refs(True, 0, 0, 0, 0, 0, 0, 0, 0), "value_error"),
    (refs("1", 0, 0, 0, 0, 0, 0, 0, 0), "value_error"),
])
def test_claim_eight_invalid_selection_is_never_repaired(ids, reason):
    from src.verification.claims import summary_review_schema

    items = [dict(claim_id=f"claim_{i}", field="answer", allowed_evidence_ids=[i]) for i in range(1, 8)]
    items.append(dict(claim_id="claim_8", field="explanation", allowed_evidence_ids=list(range(1, 15))))
    schema = summary_review_schema(items)
    decisions = {f"claim_{i}": dict(decision="supported", evidence_ids=refs(i)) for i in range(1, 8)}
    decisions["claim_8"] = dict(decision="supported", evidence_ids=ids)
    with pytest.raises(model_pair.OutputError) as rejected:
        model_pair.decode_output(json.dumps(dict(REVIEW, decisions=decisions)), schema)
    assert rejected.value.kind == reason


def test_provider_schema_limits_each_claim_and_rejects_an_unscoped_array():
    from jsonschema import Draft202012Validator
    from src.verification.claims import summary_review_schema

    items = [dict(claim_id="claim_1", field="answer", allowed_evidence_ids=[3, 11]),
             dict(claim_id="claim_2", field="value", allowed_evidence_ids=[11, 19]),
             dict(claim_id="claim_3", field="explanation", allowed_evidence_ids=list(range(1, 73)))]
    schema = summary_review_schema(items)
    wire = model_pair.structured_output(schema)["schema"]
    Draft202012Validator.check_schema(wire)
    validate = Draft202012Validator(wire).is_valid
    initial = [refs(3, 11), refs(19), refs(72, *([0] * 8))]
    decisions = {f"claim_{i}": dict(decision="supported", evidence_ids=r) for i, r in enumerate(initial, 1)}
    response = dict(REVIEW, decisions=decisions)
    assert validate(response)
    review = model_pair.decode_output(json.dumps(response), schema)
    assert [v.selection().evidence_ids for _, v in review.decisions] == [[3, 11], [19], [72]]
    for key, invalid in [("claim_1", refs(3, 19)), ("claim_1", refs(3)), ("claim_2", refs(11, 19)),
                         ("claim_3", refs(*range(1, 11))), ("claim_3", list(range(1, 11)))]:
        bad = dict(decisions, **{key: dict(decision="supported", evidence_ids=invalid)})
        assert not validate(dict(response, decisions=bad))


@pytest.mark.parametrize("question", [
    "What roles is this candidate targeting? Distinguish roles from specializations.",
    "Explain the technical skills and projects.",
    "Analyze the education and experience.",
])
def test_focused_analysis_binds_source_text_before_review(exchange, question):
    run, replies, requests, receipts = exchange
    content = dict(sections=CONTENT["sections"], explanation="The profile lists the position.")
    decisions = [dict(claim_id=n, decision="supported", evidence_ids=[ref])
                 for n, ref in enumerate([2, 1, 1], 1)]
    replies.extend([dict(answers=[content]), dict(grounded=True, addresses_question=True,
                                                  covers_documents=True, decisions=decisions)])
    result = run(question)
    assert [name for name, _ in requests] == ["AnalysisDraft", "AnswerReview"]
    assert [x["text"] for x in requests[0][1]["excerpts"]] == TEXT
    review = requests[1][1]
    assert [x["allowed_evidence_ids"] for x in review["claims"]] == [[2], [1], [2, 1]]
    assert [(x["evidence_id"], x["passage"], x["quote"]) for x in review["evidence"]] == [
        (2, 2, TEXT[1]), (1, 1, TEXT[0])]
    assert [(s.page, s.chunk_index, s.quote) for s in result.sources] == [(2, 1, TEXT[1]), (1, 0, TEXT[0])]
    assert result.status == "supported" and result.section_sources == [[1], [2]]
    assert not result.values and receipts[0]["numeric_check"] == "passed"


@pytest.mark.parametrize("extra", [{"values": ["Engineer (junior)"]}, {"citations": []}])
def test_analysis_cannot_supply_extraction_fields(exchange, extra):
    run, replies, requests, _ = exchange
    replies.append(dict(answers=[dict(sections=CONTENT["sections"], explanation="Profile.", **extra)]))
    with pytest.raises(model_pair.OutputError, match="extra_forbidden"):
        run("Classify the positions.")
    assert len(requests) == 1


@pytest.mark.parametrize("decision,refs", [("supported", [1]), ("unsupported", [])])
def test_analysis_cannot_release_partial_or_borrow_another_findings_source(exchange, decision, refs):
    run, replies, requests, _ = exchange
    content = dict(sections=[dict(line="Degree at North College", excerpt_ids=[2]),
                             dict(line="Built Python services", excerpt_ids=[1])],
                   explanation="The profile describes education and work.")
    decisions = [dict(claim_id=1, decision=decision, evidence_ids=refs),
                 dict(claim_id=2, decision="supported", evidence_ids=[1]),
                 dict(claim_id=3, decision="supported", evidence_ids=[1, 2])]
    replies.extend([dict(answers=[content]), dict(grounded=True, addresses_question=True,
                                                  covers_documents=True, decisions=decisions)])
    with pytest.raises(model_pair.InferenceError, match="outside the section|review rejected"):
        run("Explain these qualifications.")
    assert len(requests) == 2


@pytest.mark.parametrize("line,ids,error", [
    ("Education", [3], "unknown excerpt ID"),
    ("Education", [2, 2], "duplicate excerpt ID"),
    ("Qualified in 2021", [1], "outside section quotes"),
])
def test_analysis_rejects_bad_links_before_review(exchange, line, ids, error):
    run, replies, requests, receipts = exchange
    replies.append(dict(answers=[dict(sections=[dict(line=line, excerpt_ids=ids)],
                                      explanation="The profile lists education.")]))
    with pytest.raises((evidence.PassageCitationError, evidence.NumericCitationError)) as rejected:
        run("Describe the education.")
    assert rejected.value.reason == receipts[-1]["reason"] == error
    assert receipts[-1]["grounded"] is False
    assert len(requests) == 1


def test_analysis_abstention_still_requires_review(exchange):
    run, replies, requests, _ = exchange
    replies.extend([{"answers": []}, dict(grounded=False, addresses_question=True, covers_documents=True)])
    with pytest.raises(model_pair.InferenceError, match="review rejected"):
        run("Explain the work.")
    assert [name for name, _ in requests] == ["AnalysisDraft", "Verdict"]


def test_analysis_shape_bounds_each_finding_without_a_freeform_answer():
    schema = model_pair.structured_output(evidence.AnalysisDraft)["schema"]
    item = schema["properties"]["answers"]["items"]
    assert set(item["required"]) == {"sections", "explanation"}
    assert set(item["properties"]["sections"]["items"]["required"]) == {"line", "excerpt_ids"}
    content = dict(sections=[dict(line="A" * 420, excerpt_ids=[1]), dict(line="B" * 420, excerpt_ids=[2])],
                   explanation="Independent findings.")
    parsed = model_pair.decode_output(json.dumps(dict(answers=[content])), evidence.AnalysisDraft)
    assert len(parsed.answers[0].sections) == 2
    content["sections"][0]["line"] = "A" * 801
    with pytest.raises(model_pair.OutputError, match="string_too_long"):
        model_pair.decode_output(json.dumps(dict(answers=[content])), evidence.AnalysisDraft)
    assert not evidence.asks_for_analysis("Extract and explain the exact amounts.")


def test_analysis_retains_nonconsecutive_ids_and_shared_evidence(exchange):
    run, replies, requests, _ = exchange
    content = dict(sections=[dict(line="Degree at North College", excerpt_ids=[2]),
                             dict(line="Qualified in 2021", excerpt_ids=[2])],
                   explanation="The education entry lists both.")
    decisions = [dict(claim_id=i, decision="supported", evidence_ids=[2]) for i in (1, 2, 3)]
    replies.extend([dict(answers=[content]), dict(grounded=True, addresses_question=True,
                                                  covers_documents=True, decisions=decisions)])
    result = run("Explain the qualifications.")
    assert [q["evidence_id"] for q in requests[1][1]["evidence"]] == [2]
    assert result.section_sources == [[1], [1]] and result.explanation_sources == [1]
    assert len(result.sources) == 1 and result.sources[0].page == 2


def test_analysis_enforces_combined_reference_budget(monkeypatch):
    rows = [dict(text="One finding.", visual=False)] * 10
    sections = [dict(line="Finding.", excerpt_ids=list(range(1, 10))),
                dict(line="Another finding.", excerpt_ids=[10])]
    response = evidence.AnalysisDraft(answers=[dict(sections=sections, explanation="Findings.")])
    monkeypatch.setattr(evidence, "ask_model", lambda *args: response)
    with pytest.raises(evidence.PassageCitationError) as rejected:
        evidence.checked_sections("Explain the findings", rows, ["report"], [{}], overview=False)
    assert rejected.value.reason == "too many cited excerpts"
