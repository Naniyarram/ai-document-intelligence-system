"""V7.1 comparison checks. All HTTP responses here are synthetic and stay offline."""

import json
from types import SimpleNamespace

import httpx
import pytest
from pydantic import ValidationError

from scripts.check_intelligence import verify_comparison
from scripts.check_v71 import verify_resume_result
from src.evaluation.scoring import Criterion, Rubric, score_documents
from src.generation import evidence, model_pair
from src.ingestion.guarded import InvalidUpload

from src.verification.claims import ClaimReview, Comparison, EvidenceSelection, ScoredDraft
from src.verification.totals import QUESTION


INVOICES = "Compare both invoice totals. Give both exact amounts."
SKILLS = "Compare the documented skills for the role."
ROLE = Rubric(
    target="Data engineer",
    criteria=[Criterion(name="SQL", weight=60), Criterion(name="Python", weight=40)],
)


def decision(i, ids, status="supported"):
    return dict(claim_id=i, decision=status, evidence_ids=ids)


def proposal(text, ids, kind="comparison", criterion=0, level=0):
    return dict(statement=text, kind=kind, evidence_ids=ids, criterion=criterion, level=level)


@pytest.fixture
def journey(monkeypatch):
    sent, receipts, replies = [], [], []
    monkeypatch.setenv("GROQ_API_KEY", "unit-secret")
    monkeypatch.setattr(model_pair, "limit", lambda: None)
    monkeypatch.setattr("src.providers.record", lambda *a, **kw: None)

    def respond(request):
        body = json.loads(request.content)
        spec = body["response_format"]["json_schema"]
        assert body["model"] == model_pair.GROQ
        assert spec["strict"] and not spec["schema"]["additionalProperties"]
        assert not any(word in str(body) for word in ("invoice.pdf", "other.txt", "private-"))
        sent.append(spec["name"])
        data = replies.pop(0)
        if isinstance(data, httpx.Response):
            return data
        return httpx.Response(
            200,
            json={
                "model": model_pair.GROQ,
                "choices": [{"finish_reason": "stop", "message": {"content": json.dumps(data)}}],
            },
        )

    def run(
        *responses,
        texts=("Total: 84200.00", "Total: 53219.00"),
        question=INVOICES,
        rubric=None,
        quotes=None,
        change=False,
    ):
        names = ["invoice.pdf", "other.txt"]
        pipe = SimpleNamespace(collection_ids={}, all_chunks={})
        rows = []
        for index, (name, text) in enumerate(zip(names, texts, strict=True)):
            uid = f"private-{index}"
            pipe.collection_ids[name] = uid
            pipe.all_chunks[name] = [SimpleNamespace(text=text)]
            rows.append(
                dict(
                    document=name,
                    document_id=uid,
                    chunk_index=0,
                    page=1,
                    text=evidence.normalize(text),
                    formatted=text,
                    visual=False,
                )
            )

        def touch():
            if change:
                pipe.collection_ids[names[0]] = "different"

        pipe.touch = touch
        monkeypatch.setattr(evidence, "passages", lambda *a, **kw: rows)
        if quotes is None:
            quotes = [t.splitlines()[-1] for t in texts]
        replies.append({"citations": [dict(passage=i, quote=t) for i, t in enumerate(quotes, 1)]})
        replies.extend(responses)
        result = evidence.answer(pipe, names, question, receipts, rubric=rubric)
        assert not replies
        assert Comparison.model_validate(result.model_dump(), strict=True) == result
        return result

    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        monkeypatch.setattr(httpx, "post", client.post)
        yield run, sent, receipts


def test_invoice_requires_one_groq_selection_and_verified_arithmetic(journey):
    run, sent, receipts = journey
    result = run()
    verify_comparison(result, receipts)
    assert sent == ["EvidenceSelection"]
    assert [f.document_id for f in result.sources] == ["private-0", "private-1"]
    assert "84200" not in repr(receipts)


@pytest.mark.parametrize(
    "amounts,expected",
    [
        (("USD 1,234.00", "USD 1234.00"), "A = B"),
        (("EUR 90.01", "EUR 90.02"), "B > A"),
        (("9007199254740993.00", "9007199254740992.99"), "A > B"),
        (("USD 34", "EUR 9"), None),
        (("34", "USD 9"), None),
        (("$1", "$2"), None),
    ],
)
def test_comparable_totals(journey, amounts, expected):
    result = journey[0](texts=[f"Total: {amount}" for amount in amounts])
    if expected:
        assert result.status == "supported" and expected in result.answer
    else:
        assert result.status == "partial" and "Numerical order" not in result.answer


@pytest.mark.parametrize(
    "first",
    ["Subtotal: 23", "Total: 23\nTotal: 33", "Total: 23 EUR USD", "Total: 123.456", "Total: 10%"],
)
def test_ambiguous_totals_are_not_ranked(journey, first):
    with pytest.raises(model_pair.InferenceError):
        journey[0](texts=(first, "Total: 55"))


def test_fabricated_quote_and_stale_session_block_results(journey):
    run, sent, _ = journey
    with pytest.raises(evidence.PassageCitationError):
        run(quotes=["Total: 53219.00", "Total: 84200.00"])
    with pytest.raises(InvalidUpload):
        run(change=True)
    assert sent == ["EvidenceSelection", "EvidenceSelection"]


def test_compound_question_keeps_semantic_review():
    assert not QUESTION.fullmatch("Compare invoice totals and explain differences in tax.")


def test_qualitative_comparison_with_partial_review(journey):
    run, sent, _ = journey
    draft = dict(
        claims=[
            proposal("Both report SQL.", [1, 2]),
            proposal("A used Python.", [1], "finding"),
            proposal("An unsupported recommendation.", [1, 2], "recommendation"),
        ]
    )
    result = run(
        draft,
        dict(decisions=[decision(2, [1], "contradicted"), decision(1, [1, 2]), decision(3, [1, 2])]),
        texts=("SQL", "SQL"),
        question=SKILLS,
    )
    assert sent == ["EvidenceSelection", "ClaimDraft", "ClaimReview"]
    assert result.status == "partial" and result.verification.contradicted == 1
    assert len(result.claims) == 1 and result.claims[0].statement == "Both report SQL."
    assert "recommendation" not in result.model_dump_json()


@pytest.mark.parametrize(
    "decisions",
    [
        [decision(1, [2])],
        [decision(3, [1, 2])],
        [decision(1, [1, 2])] * 2,
        [decision(1, [1, 2], "unsupported")],
        [decision(1, [1, 2], "insufficient_evidence")],
    ],
)
def test_missing_swapped_or_unfavorable_reviews_never_release_claims(journey, decisions):
    result = journey[0](
        dict(claims=[proposal("Withheld text", [1, 2])]), dict(decisions=decisions), question=SKILLS
    )
    assert result.status == "insufficient" and not result.claims and not result.sources
    assert "Withheld text" not in result.model_dump_json()


@pytest.mark.parametrize("ids", [[1], [1, 3], [0, 1], [1, 1, 2], [1, 2]])
def test_missing_documents_fabricated_evidence_and_unverified_numbers(journey, ids):
    statement = "Claim with 12345" if ids == [1, 2] else "Claim"
    result = journey[0](dict(claims=[proposal(statement, ids)]), question=SKILLS)
    assert not result.claims and result.verification.rejected == 1
    assert journey[1] == ["EvidenceSelection", "ClaimDraft"]


def test_provider_400_stops_review_without_retry_or_secret_leak(journey):
    response = httpx.Response(
        400,
        json={"error": {"code": "json_validate_failed", "message": "PRIVATE", "failed_generation": ""}},
    )
    with pytest.raises(model_pair.InferenceError, match="json_validate_failed") as exc:
        journey[0](dict(claims=[proposal("Claim", [1, 2])]), response, question=SKILLS)
    assert "PRIVATE" not in str(exc.value)
    assert journey[1] == ["EvidenceSelection", "ClaimDraft", "ClaimReview"]


def test_batch_failure_keeps_only_independently_verified_claims(journey):
    claims = [proposal(f"Claim {word}", [1, 2]) for word in "abcdefg"]
    review = dict(decisions=[decision(i, [1, 2]) for i in range(1, 7)])
    result = journey[0](dict(claims=claims), review, httpx.Response(503), question=SKILLS)
    assert result.status == "partial" and result.verification.unverified == 1
    assert len(result.claims) == 6 and "Claim g" not in result.answer
    assert len(journey[1]) == 4


def test_resume_assessments_are_scored_from_reviewed_claims(journey):
    items = [(1, 1, 4), (1, 2, 2), (2, 1, 3), (2, 2, 1)]
    draft = [
        dict(statement="Documented evidence", evidence_ids=[i], criterion=c, level=level)
        for i, c, level in items
    ]
    checks = [decision(k, [i]) for k, (i, _, _) in enumerate(items, 1)]
    result = journey[0](
        dict(
            assessments=draft,
            comparison=dict(statement="Both list SQL and Python.", evidence_ids=[1, 2]),
            additional=[],
        ),
        dict(decisions=checks + [decision(5, [1, 2])]),
        question=SKILLS,
        texts=("SQL and Python projects.", "Python and SQL."),
        rubric=ROLE,
    )
    assert [(s.points, s.rank) for s in result.scores] == [(80, 1), (55, 2)]
    assert result.scores[1].claim_ids == [3, 4]


@pytest.mark.parametrize(
    "case",
    ["complete", "abstain", "missing_rating", "rejected", "wrong_ids", "one_source", "invented_number"],
)
def test_scored_resume_comparison(journey, case, capsys):
    texts = [
        "Built SQL pipelines and deployed Python services on Azure.",
        "Created SQL reports and automated Python analysis in Tableau.",
    ]
    ratings = [
        dict(statement=text, evidence_ids=[i], criterion=1, level=2)
        for i, text in enumerate(texts, 1)
    ]
    if case == "missing_rating":
        ratings.pop()
    contrast = dict(statement="A built SQL pipelines while B created SQL reports.", evidence_ids=[1, 2])
    if case == "abstain":
        contrast = dict(statement="", evidence_ids=[])
    elif case == "one_source":
        contrast["evidence_ids"] = [1]
    elif case == "invented_number":
        contrast["statement"] = "Both have 8 years of SQL experience."
    reviews = [decision(i, [i]) for i in range(1, len(ratings) + 1)]
    if case not in ("abstain", "one_source", "invented_number"):
        reviews.append(decision(
            len(ratings) + 1,
            [2] if case == "wrong_ids" else [1, 2],
            "insufficient_evidence" if case == "rejected" else "supported",
        ))
    run, sent, receipts = journey
    result = run(
        dict(assessments=ratings, comparison=contrast, additional=[]),
        dict(decisions=reviews[::-1]),
        question="Compare their SQL experience for an analytics role. Cite both profiles.",
        texts=texts,
        rubric=Rubric(target="Analytics", criteria=[Criterion(name="Applied SQL", weight=100)]),
    )
    assert sent == ["EvidenceSelection", "ScoredDraft", "ClaimReview"]
    assert all(r["http"] == 200 and r["validated"] for r in receipts)
    names = ["invoice.pdf", "other.txt"]
    workspace = SimpleNamespace(
        collection_ids={n: f"private-{i}" for i, n in enumerate(names)},
        all_chunks={n: [SimpleNamespace(page_number=0, text=t)] for n, t in zip(names, texts)},
    )
    if case == "complete":
        assert result.status == "supported"
        assert [(s.points, s.rank) for s in result.scores] == [(50, 1), (50, 1)]
        assert result.claims[-1].evidence_ids == [1, 2]
        verify_resume_result(workspace, names, result, receipts)
    else:
        assert result.status == "partial" and all(s.rank is None for s in result.scores)
        if case == "missing_rating":
            assert result.scores[1].coverage == 0 and result.scores[1].points is None
        else:
            assert all(c.kind != "comparison" for c in result.claims)
        with pytest.raises(model_pair.InferenceError, match="Ranks withheld"):
            verify_resume_result(workspace, names, result, receipts)
    output = capsys.readouterr().out
    assert all(key in output for key in ("proposed", "eligible", "decisions", "coverage"))
    assert not any(value in output for value in ("SQL", "private-", "unit-secret", *names))


def test_scored_draft_requires_explicit_comparison_or_abstention():
    schema = model_pair.structured_output(ScoredDraft)
    assert schema["strict"]
    root = schema["schema"]
    assert set(root["required"]) == {"assessments", "comparison", "additional"}
    for node in root["properties"].values():
        obj = node.get("items", node)
        assert not obj["additionalProperties"] and set(obj["required"]) == set(obj["properties"])
    with pytest.raises(ValidationError):
        ScoredDraft(assessments=[], additional=[])
    for text, ids in [("Claim", []), ("", [1, 2])]:
        with pytest.raises(ValidationError):
            ScoredDraft(assessments=[], comparison=dict(statement=text, evidence_ids=ids), additional=[])


def test_missing_criteria_withhold_rank_and_duplicate_ratings_fail():
    ratings = [("A", 1, 4, 1), ("B", 1, 4, 2), ("A", 2, 2, 3)]
    a, b = score_documents(ROLE, ["A", "B"], ratings)
    assert a.points == 80 and b.coverage == 60 and b.points is a.rank is b.rank is None
    assert b.missing == ["Python"]
    with pytest.raises(ValueError):
        score_documents(ROLE, ["A", "B"], ratings + [ratings[0]])
    assert [s.rank for s in score_documents(ROLE, ["A", "B"], ratings + [("B", 2, 2, 4)])] == [1, 1]


def test_closed_output_shapes_and_invalid_rubric():
    for schema in (EvidenceSelection, ClaimReview):
        root = model_pair.structured_output(schema)["schema"]
        nested = next(iter(root["properties"].values()))["items"]
        assert not nested["additionalProperties"] and set(nested["required"]) == set(
            nested["properties"]
        )
    with pytest.raises(ValidationError):
        Rubric(target="Research quality", criteria=[Criterion(name="Methods", weight=90)])
    with pytest.raises(ValidationError):
        ClaimReview.model_validate({"decisions": [decision(True, [1])]})
    with pytest.raises(ValidationError):
        ClaimReview.model_validate({"decisions": [decision(1, [1])], "approved": True})


def test_cross_document_number_swap_never_reaches_reviewer(journey):
    swapped = proposal("A: 53219.00\nB: 84200.00\nB is higher.", [1, 2])
    result = journey[0](dict(claims=[swapped]), question="Compare the exact prices and payment terms.")
    assert result.status == "insufficient" and result.verification.rejected == 1
    assert journey[1] == ["EvidenceSelection", "ClaimDraft"]


def test_currency_outside_total_line_cannot_be_assumed(journey):
    result = journey[0](texts=["Currency: USD\nTotal: 100", "Currency: EUR\nTotal: 200"])
    assert result.status == "partial" and "Numerical order" not in result.answer


def test_exact_amounts_must_cover_each_document(journey):
    only_relation = proposal("A is higher.", [1, 2])
    result = journey[0](
        dict(claims=[only_relation]),
        dict(decisions=[decision(1, [1, 2])]),
        question="Compare exact prices.",
    )
    assert result.status == "insufficient" and not result.claims
