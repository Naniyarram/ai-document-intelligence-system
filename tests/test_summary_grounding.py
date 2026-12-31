"""Offline checks for narrative answers with exact extracted values."""

from types import SimpleNamespace

import pytest

from scripts.check_user_documents import SUMMARY_CASE, fixtures
from src.generation import evidence
from src.ingestion.guarded import parse


@pytest.fixture(scope="module")
def resume():
    name, _, _, page = SUMMARY_CASE
    first = parse(name, "", fixtures()[0][name], previews=True)[page - 1]
    return dict(document=name, document_id="doc-id", chunk_index=0, visual=False,
                text=evidence.normalize(first["text"]), page=first["page_number"] + 1)


def draft(*values):
    return evidence.Draft(
        status="supported",
        answer="The candidate worked as a data engineer at Harbor Labs.",
        explanation="The employment entry lists the employer and role.",
        values=list(values),
        citations=[dict(passage=1, quote="Harbor Labs | Data Engineer")],
    )


def reviewed(grounded=True):
    return evidence.Verdict(grounded=grounded, addresses_question=True, covers_documents=True)


def run_summary(monkeypatch, resume, replies, calls, receipts):
    def respond(model, prompt, context, schema, history):
        assert model == evidence.GROQ
        reply = replies[len(calls)]
        if schema.__name__ == "AnswerReview":
            reply = schema(**reply.model_dump(), decisions=[
                dict(claim_id=c["claim_id"], decision="supported", evidence_ids=[1])
                for c in context["claims"]])
        assert isinstance(reply, schema)
        calls.append((prompt, context))
        history.append(dict(schema=schema.__name__))
        return reply

    monkeypatch.setattr(evidence, "passages", lambda *args: [resume])
    monkeypatch.setattr(evidence, "ask_model", respond)
    monkeypatch.setattr("src.verification.validator.ask_model", respond)
    workspace = SimpleNamespace(touch=lambda: None, collection_ids={resume["document"]: "doc-id"})
    return evidence.answer(workspace, [resume["document"]], SUMMARY_CASE[1], receipts)


def test_summary_rejects_combined_value_before_review(monkeypatch, resume):
    calls, receipts = [], []
    combined = "Data Engineer at Harbor Labs"
    first = draft(combined)
    with pytest.raises(evidence.TextCitationError, match="absent from retrieved text"):
        evidence.validated(first, [resume], [resume["document"]])
    second = draft("Data Engineer", "Harbor Labs")
    result = run_summary(monkeypatch, resume, [first, second, reviewed()], calls, receipts)
    assert [r["schema"] for r in receipts] == ["Draft", "Draft", "AnswerReview"]
    assert receipts[0]["grounded"] is False and receipts[0]["field"] == "values"
    assert calls[0][1] == calls[1][1] and calls[0][0] != calls[1][0]
    assert combined not in repr((receipts, calls))
    assert calls[2][1]["proposal"] == second.model_dump()
    assert result.values == ["Data Engineer", "Harbor Labs"]
    assert result.sources[0].page == 1 and result.sources[0].document_id == "doc-id"


@pytest.mark.parametrize("second", [
    draft("Another employer"), draft(), draft("Harbor Labs", "Senior Engineer"),
    draft("Harbor Labs").model_copy(update={"answer": "Worked for 13 years."}),
    draft("Harbor Labs").model_copy(update={"citations": [
        evidence.Citation(passage=2, quote="Harbor Labs")
    ]}),
])
def test_invalid_second_summary_fails_closed(monkeypatch, resume, second):
    calls, receipts = [], []
    with pytest.raises(evidence.InferenceError):
        run_summary(monkeypatch, resume, [draft("PRIVATE_REJECTED"), second], calls, receipts)
    assert len(calls) == 2 and all(r["grounded"] is False for r in receipts)
    assert "PRIVATE_REJECTED" not in repr((calls, receipts))


def test_summary_still_requires_positive_verdict(monkeypatch, resume):
    replies = [draft("PRIVATE_REJECTED"), draft("Harbor Labs"), reviewed(False)]
    with pytest.raises(evidence.InferenceError, match="review rejected"):
        run_summary(monkeypatch, resume, replies, [], [])


def test_valid_summary_needs_no_second_draft(monkeypatch, resume):
    calls, receipts = [], []
    result = run_summary(monkeypatch, resume, [draft("Harbor Labs"), reviewed()], calls, receipts)
    assert result.status == "supported"
    assert [r["schema"] for r in receipts] == ["Draft", "AnswerReview"]


def test_summary_abstention_requires_review(monkeypatch, resume):
    no_answer = evidence.Draft(status="insufficient", answer="", explanation="", values=[], citations=[])
    calls, receipts = [], []
    result = run_summary(monkeypatch, resume, [draft("PRIVATE_REJECTED"), no_answer, reviewed()], calls, receipts)
    assert result.status == "insufficient" and not result.sources and not result.values
    assert receipts[-1]["schema"] == "Verdict"


@pytest.mark.parametrize("span", ["2021-2024", "2021–2024", "2021 — 2024", "2021 to 2024"])
def test_experience_range_requires_evidence_and_review(monkeypatch, resume, span):
    calls, receipts = [], []
    proposal = draft("Harbor Labs").model_copy(update={
        "explanation": f"The employment record covers {span}.",
        "citations": [evidence.Citation(passage=1, quote="Harbor Labs | Data Engineer | 2021 to 2024")],
    })
    result = run_summary(monkeypatch, resume, [proposal, reviewed()], calls, receipts)
    assert len(calls) == 2 and "500-700" not in calls[0][0]
    assert "Never calculate elapsed" in calls[0][0]
    assert calls[1][1]["proposal"]["explanation"] == result.explanation == proposal.explanation
    assert result.sources[0].quote == proposal.citations[0].quote
    assert receipts[0]["numeric_check"] == "passed"
    assert all(receipts[1]["review"].values())


@pytest.mark.parametrize("text,issue", [
    ("From 2021-2025.", "year_range"),
    ("From 2024 to 2021.", "year_range"),
    ("Passage 1 lists the role.", "reference"),
    ("The candidate has 3 years of experience.", "duration"),
    ("Growth of 74%.", "percentage"),
    ("The amount is -2024.", "other_number"),
    ("The amount is 2021 -2024.", "other_number"),
    ("The result is 2024.0.", "other_number"),
])
def test_unverified_explanation_stops_before_review(monkeypatch, resume, text, issue):
    calls, receipts = [], []
    proposal = draft("Harbor Labs").model_copy(update={
        "explanation": text,
        "citations": [evidence.Citation(passage=1, quote="Harbor Labs | Data Engineer | 2021 to 2024")],
    })
    with pytest.raises(evidence.NumericCitationError, match="explanation") as caught:
        run_summary(monkeypatch, resume, [proposal], calls, receipts)
    assert len(calls) == len(receipts) == 1
    assert receipts[0]["numeric_issue"] == issue
    assert receipts[0]["reason"] == "absent from retrieved text"
    assert text not in repr(receipts) + str(caught.value)
    assert all(token not in repr(receipts) for token in evidence.numbers(text))


def test_unrelated_years_cannot_supply_an_interval(resume):
    proposal = draft().model_copy(update={
        "explanation": "From 2021-2024.",
        "citations": [evidence.Citation(passage=1, quote=t) for t in ("2021", "2024")],
    })
    with pytest.raises(evidence.NumericCitationError, match="outside quotes"):
        evidence.validated(proposal, [resume], [resume["document"]])


@pytest.mark.parametrize("text", [
    "2021-04-16", "INV-2021-2024", "$2021-2024", "2021-2024.00", "2021-2024%",
    "-2024", "+2024", "−2024", "2021 − 2024", "2021 -2024", "1,234.50", "32%",
])
def test_financial_tokens_and_ids_keep_their_signs_and_precision(text):
    assert evidence.prose_facts(text) == evidence.numbers(text)


def test_range_separator_cannot_be_quoted_as_a_negative_value():
    assert not evidence.complete_excerpt("-2024", "Period 2021-2024")
    assert evidence.complete_excerpt("-2024", "Period 2021-2024. Loss: -2024")
    assert evidence.complete_excerpt("2021-2024", "Period 2021-2024")


def test_matching_range_does_not_bypass_semantic_rejection(monkeypatch, resume):
    calls, receipts = [], []
    proposal = draft("Harbor Labs").model_copy(update={
        "explanation": "Employment 2021-2024.",
        "citations": [evidence.Citation(passage=1, quote="Harbor Labs | Data Engineer | 2021 to 2024")],
    })
    with pytest.raises(evidence.InferenceError, match="review rejected"):
        run_summary(monkeypatch, resume, [proposal, reviewed(False)], calls, receipts)
    assert len(calls) == 2 and receipts[-1]["review"]["grounded"] is False
