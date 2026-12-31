"""Offline regression tests for the exact payload handed to the verifier."""

from types import SimpleNamespace

import pytest

from src.generation import evidence as rag


def row(text, name="notes.pdf", page=1):
    return dict(document=name, document_id="local-" + name, page=page,
                chunk_index=page - 1, text=rag.normalize(text), visual=False)


def run(monkeypatch, rows, draft, checks, receipts, trace):
    names = list(dict.fromkeys(r["document"] for r in rows))
    pipe = SimpleNamespace(touch=lambda: None,
                           collection_ids={r["document"]: r["document_id"] for r in rows})
    monkeypatch.setattr(rag, "passages", lambda *args: rows)

    def respond(model, prompt, payload, schema, history):
        history.append(dict(schema=schema.__name__))
        if schema is rag.Draft:
            return draft
        if schema.__name__ == "AnswerReview":
            return schema(**checks, decisions=[
                dict(claim_id=c["claim_id"], decision="supported",
                     evidence_ids=[1 if c["field"] == "answer" else len(draft.citations)])
                for c in payload["claims"]])
        assert schema is rag.Verdict
        return rag.Verdict(**checks)

    monkeypatch.setattr(rag, "ask_model", respond)
    monkeypatch.setattr("src.verification.validator.ask_model", respond)
    return rag.answer_v7(pipe, names, "Where did the team meet?", receipts,
                      on_review=lambda *args: trace.append(args))


PASS = dict(grounded=True, addresses_question=True, covers_documents=True)


def test_repeated_passage_retains_one_id_and_all_verified_quotes(monkeypatch):
    rows = [row("Other meeting."), row("Café Central. The meeting was on Monday.", page=2)]
    draft = rag.Draft(
        status="supported", answer="At Café Central.", explanation="It was on Monday.",
        values=["Monday"], citations=[
            dict(passage=2, quote="Cafe\u0301\n Central"),
            dict(passage=2, quote="on Monday"),
        ])
    trace, receipts = [], []
    result = run(monkeypatch, rows, draft, PASS, receipts, trace)
    retrieved, original, payload, verdict = trace[0]
    assert retrieved == rows and verdict == PASS
    assert original["citations"][0]["quote"] == "Cafe\u0301\n Central"
    assert payload["passages"][1] == dict(passage=2, document="A", text=rows[1]["text"])
    assert [(e["passage"], e["quote"]) for e in payload["evidence"]] == [(2, "Café Central"), (2, "on Monday")]
    assert result.section_sources == [[1]] and result.explanation_sources == [2]
    assert payload["proposal"]["citations"] == [
        dict(passage=2, quote=s.quote) for s in result.sources
    ]
    assert all((s.document_id, s.page, s.chunk_index) == ("local-notes.pdf", 2, 1)
               for s in result.sources)
    assert "local-notes.pdf" not in repr(payload)
    assert "Central" not in repr(receipts)


def test_abstention_reviews_the_message_and_every_document(monkeypatch):
    rows = [row("Monday"), row("Tuesday", "second.pdf")]
    draft = rag.Draft(status="insufficient", answer="", explanation="", values=[], citations=[])
    trace, receipts = [], []
    result = run(monkeypatch, rows, draft, PASS, receipts, trace)
    payload = trace[0][2]
    assert [p["document"] for p in payload["passages"]] == ["A", "B"]
    assert payload["proposal"]["answer"] == result.answer != ""
    assert payload["proposal"]["explanation"] == result.explanation != ""
    assert not result.sources and not result.values and not draft.answer
    assert receipts[-1]["proposal_status"] == "insufficient"


@pytest.mark.parametrize("field", PASS)
@pytest.mark.parametrize("status", ["insufficient", "supported"])
def test_each_review_failure_blocks_release(monkeypatch, field, status):
    rows = [row("The team did not meet at Central Station.")]
    draft = rag.Draft(status=status, answer="", explanation="", values=[], citations=[])
    if status == "supported":
        draft = rag.Draft(status=status, answer="Central Station", explanation="The team met there.",
                          values=[], citations=[dict(passage=1, quote="meet at Central Station")])
    trace, receipts = [], []
    checks = {**PASS, field: False}
    with pytest.raises(rag.InferenceError, match="evidence review rejected"):
        run(monkeypatch, rows, draft, checks, receipts, trace)
    assert trace[0][2]["passages"][0]["text"] == rows[0]["text"]
    assert [r["schema"] for r in receipts] == ["Draft", "AnswerReview" if status == "supported" else "Verdict"]
    assert receipts[-1]["review"] == checks
    assert "Station" not in repr(receipts)


def test_numerical_comparison_retains_original_ids_when_citations_reverse_order(monkeypatch):
    rows = [row("Subtotal: 11.00"), row("Total: 84,200.00", page=2),
            row("Total: 53,219.00", "other.pdf")]
    draft = rag.Draft(status="supported", answer="B has 53,219.00, A has 84,200.00.",
                      explanation="A is higher.", values=["53,219.00", "84,200.00"],
                      citations=[dict(passage=3, quote=rows[2]["text"]),
                                 dict(passage=2, quote=rows[1]["text"])])
    trace = []
    result = run(monkeypatch, rows, draft, PASS, [], trace)
    payload = trace[0][2]
    assert [(p["document"], p["passage"]) for p in payload["passages"]] == [("A", 2), ("B", 3)]
    assert [c["passage"] for c in payload["proposal"]["citations"]] == [3, 2]
    assert [(s.document, s.page) for s in result.sources] == [("other.pdf", 1), ("notes.pdf", 2)]


COMPARISON = "Compare both invoice totals. Give both exact amounts."


def comparison_run(monkeypatch, answers, verdict, receipts, trace, prompts):
    rows = [row("Total: 84200.00", "invoice.pdf"), row("Total: 53219.00", "other.txt")]
    pipe = SimpleNamespace(touch=lambda: None,
                           collection_ids={r["document"]: r["document_id"] for r in rows})
    monkeypatch.setattr(rag, "passages", lambda *args: rows)
    replies = iter(answers)

    def respond(model, prompt, payload, schema, history):
        prompts.append(prompt)
        assert payload["question"] == COMPARISON
        history.append(dict(schema=schema.__name__))
        if schema is rag.Draft:
            return rag.Draft(status="supported", answer=next(replies),
                             explanation="The two totals are stated on the invoices.",
                             values=["84200.00", "53219.00"],
                             citations=[dict(passage=2, quote=rows[1]["text"]),
                                        dict(passage=1, quote=rows[0]["text"])])
        assert schema is rag.Verdict
        return rag.Verdict(**verdict)

    monkeypatch.setattr(rag, "ask_model", respond)
    return rag.answer_v7(pipe, list(pipe.collection_ids), COMPARISON, receipts,
                      on_review=lambda *args: trace.append(args))


CORRECT = "A: 84,200.00\nB: 53,219.00\nA has the higher total."


def test_comparison_verdict_evaluates_instead_of_writing_an_answer(monkeypatch):
    prompts, trace = [], []
    comparison_run(monkeypatch, [CORRECT], PASS, [], trace, prompts)
    draft, review = prompts
    for directive in ("Include requested exact amounts", "amounts state which is higher"):
        assert directive in draft
        assert directive not in review
    assert review.endswith(rag.VERDICT_FORMAT)
    assert "proposal" in review and "exact amounts" in review
    assert trace[0][2]["proposal"]["answer"] == CORRECT
    assert set(rag.Verdict.model_fields) == set(PASS)


@pytest.mark.parametrize("incomplete", [
    "A has the higher total.",
    "A: 84200.00\nB: 53219.00",
    "A: 53219.00\nB: 84200.00\nA is higher.",
    "A: 84200.00\nA: 53219.00\nA is higher.",
    "A: 84200.00\nB: unspecified\nA is higher.",
])
def test_missing_or_swapped_amounts_blocked_before_review(monkeypatch, incomplete):
    receipts, trace = [], []
    with pytest.raises(rag.NumericCitationError):
        comparison_run(monkeypatch, [incomplete, incomplete], PASS, receipts, trace, [])
    assert [r["schema"] for r in receipts] == ["Draft", "Draft"]
    assert all(r["grounded"] is False for r in receipts)
    assert not trace


def test_corrected_comparison_requires_independent_verdict(monkeypatch):
    receipts, trace, prompts = [], [], []
    result = comparison_run(monkeypatch, ["A is higher.", CORRECT], PASS, receipts, trace, prompts)
    assert result.answer == CORRECT
    assert [r["schema"] for r in receipts] == ["Draft", "Draft", "Verdict"]
    assert all(rag.COMPARISON_RULES in prompt for prompt in prompts)
    assert trace[0][2]["proposal"]["answer"] == result.answer
    assert [s.document for s in result.sources] == ["other.txt", "invoice.pdf"]


def test_comparison_relevance_veto_stops_without_retry(monkeypatch):
    receipts, trace = [], []
    checks = dict(PASS, addresses_question=False)
    with pytest.raises(rag.InferenceError, match="No answer released"):
        comparison_run(monkeypatch, [CORRECT], checks, receipts, trace, [])
    assert [r["schema"] for r in receipts] == ["Draft", "Verdict"]
    assert trace[0][3] == checks
    assert receipts[-1]["review"] == checks
    assert "84200" not in repr(receipts)


@pytest.mark.parametrize("question", [
    "Compare the methods in these papers.",
    "List the exact amount in the second document.",
    "Compare the exact phrasing of their conclusions.",
])
def test_unrelated_questions_keep_free_form_answers(question):
    assert not rag.asks_for_exact_comparison(question)
