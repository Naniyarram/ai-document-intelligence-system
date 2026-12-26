"""Offline schema, OCR, evidence and failure-path checks. No live inference."""

from io import BytesIO

import pytest
from PIL import Image
from pydantic import ValidationError

from scripts.upload_samples import examples
from src.generation.evidence import Draft, validated, numbers
from src.generation.model_pair import (
    GROQ,
    GROQ_VISION,
    InferenceError,
    client_for,
    ask_model,
)
from src.ingestion.guarded import parse

rows = [
    dict(text="Total: 400.50", document="A.pdf", page=2, visual=True),
    dict(text="Total: 300.00", document="B.pdf", page=1, visual=False),
]
names = [r["document"] for r in rows]


def evidence(**overrides):
    data = dict(
        status="supported",
        answer="A exceeds B.",
        explanation="A has the higher total.",
        values=["400.50", "300.00"],
        citations=[dict(passage=i + 1, quote=r["text"]) for i, r in enumerate(rows)],
    )
    return Draft.model_validate({**data, **overrides})


def test_provenance():
    result = validated(evidence(), rows, names)
    assert [(s.document, s.page) for s in result.sources] == [
        ("A.pdf", 2),
        ("B.pdf", 1),
    ]
    assert result.sources[0].visual


@pytest.mark.parametrize(
    "change",
    [
        {"answer": "A is 999."},
        {"explanation": "A is -400.50."},
        {"values": ["999"]},
        {"citations": [dict(passage=1, quote=rows[0]["text"])]},
        {"citations": [dict(passage=77, quote=rows[0]["text"])]},
        {"citations": [dict(passage=1, quote=rows[1]["text"])]},
        {"status": "insufficient"},
    ],
)
def test_unsupported(change):
    with pytest.raises(InferenceError):
        validated(evidence(**change), rows, names)


def test_schema_and_abstention():
    with pytest.raises(ValidationError):
        evidence(extra="unknown")
    draft = evidence(
        status="insufficient", answer="", explanation="", values=[], citations=[]
    )
    assert not validated(draft, rows, names).sources
    assert numbers("€1,200.00 and 9%") == {"1200.00", "9%"}


def test_exact_providers_no_fallback(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    assert client_for(GROQ).url == "https://api.groq.com/openai/v1"
    assert client_for(GROQ_VISION).url == "https://api.groq.com/openai/v1"
    for model in [GROQ, GROQ_VISION]:
        with pytest.raises(InferenceError, match="missing credential"):
            ask_model(model, "", {}, Draft, [])
    with pytest.raises(InferenceError):
        client_for("unapproved")


@pytest.mark.parametrize("kind", ["png", "scan.pdf", "tiff"])
def test_visual_preview(kind):
    pages = parse("bill." + kind, "", dict(examples())[kind], previews=True)
    visual = pages[-1]
    with Image.open(BytesIO(visual["image_bytes"])) as im:
        assert im.format == "JPEG" and max(im.size) <= 1600
    assert "84200" in visual["text"]
    assert visual["page_number"] == int(kind == "scan.pdf")


def test_visual_is_required_and_cannot_switch_models(monkeypatch):
    from src.generation.evidence import Visual
    import httpx

    monkeypatch.setenv("GROQ_API_KEY", "test")
    monkeypatch.setattr(httpx, "post", lambda *a, **k: pytest.fail("Unexpected request"))
    for model, image in ((GROQ, b"pixels"), (GROQ_VISION, None), (GROQ_VISION, b"bad")):
        with pytest.raises(InferenceError):
            ask_model(model, "Analyze", {}, Visual, [], image=image)


@pytest.mark.parametrize("failure", ["unavailable", "wrong_model", "bad_json", "truncated"])
def test_groq_visual_failure_stops_indexing(monkeypatch, failure):
    import httpx
    import base64
    from src.generation.evidence import analyze_visual
    from src.generation import model_pair

    monkeypatch.setenv("GROQ_API_KEY", "test")
    monkeypatch.setattr(model_pair, "limit", lambda: None)
    monkeypatch.setattr("src.providers.record", lambda *a, **kw: None)
    image = BytesIO()
    Image.new("RGB", (128, 128), "green").save(image, format="JPEG")
    requests = []

    def reject(url, **kwargs):
        body = kwargs["json"]
        requests.append(body["model"])
        assert url == "https://api.groq.com/openai/v1/chat/completions"
        assert body["response_format"] == {"type": "json_object"}
        assert "models" not in body and body["reasoning_effort"] == "none"
        parts = body["messages"][0]["content"]
        assert "Visual" in parts[0]["text"]
        assert "PRIVATE_OCR" not in parts[0]["text"]
        assert base64.b64decode(parts[1]["image_url"]["url"].split(",")[1]) == image.getvalue()
        if failure == "unavailable":
            return httpx.Response(503, json={"error": {"code": 503, "message": "PRIVATE"}})
        return httpx.Response(200, json={
            "model": GROQ if failure == "wrong_model" else GROQ_VISION,
            "choices": [{"finish_reason": "length" if failure == "truncated" else "stop",
                         "message": {"content": '{"unexpected":"PRIVATE"}'}}],
        })

    monkeypatch.setattr(httpx, "post", reject)
    page = {"image_bytes": image.getvalue(), "metadata": {}, "text": "PRIVATE_OCR"}
    receipts = []
    with pytest.raises(InferenceError) as caught:
        analyze_visual(page, receipts)
    assert "PRIVATE" not in str(caught.value)
    assert requests == ["qwen/qwen3.8-27b"]
    assert receipts == [] and "vision" not in page["metadata"]


def test_no_silent_fourth_page_downgrade():
    from src.ingestion.guarded import InvalidUpload

    frames = [Image.new("RGB", (120, 120), color) for color in ["red", "blue", "green", "black"]]
    out = BytesIO()
    frames[0].save(out, "TIFF", save_all=True, append_images=frames[1:])
    with pytest.raises(InvalidUpload, match="three visual pages"):
        parse("four.tiff", "image/tiff", out.getvalue(), previews=True)


def test_session_cannot_index_scan_without_vision(monkeypatch):
    from src.ingestion.guarded import InvalidUpload
    from src.session_documents import Workspace

    monkeypatch.setenv("SESSION_AI", "1")
    workspace = Workspace()
    with pytest.raises(InvalidUpload, match="Visual analysis is required"):
        workspace.upload("scan.pdf", "application/pdf", dict(examples())["scan.pdf"])
    assert not workspace.collection_ids


def comparison_fixture(**changes):
    documents = [
        dict(document="invoice.pdf", page=1, visual=False,
             text="Invoice number: INV-314 Vendor: Acorn Total: 84200.00"),
        dict(document="other.txt", page=1, visual=False,
             text="Invoice number: ABC-121 Total: 53219.00"),
    ]
    draft = evidence(
        answer="A totals 84,200.00 and B totals 53,219.00.",
        explanation="The total on A is higher.",
        values=["84200.00", "53219.00"],
        citations=[
            dict(passage=1, quote="Total: 84200.00"),
            dict(passage=2, quote="Total: 53219.00"),
        ],
    ).model_copy(update=changes)
    return draft, documents, [r["document"] for r in documents]


def test_two_exact_source_amounts():
    result = validated(*comparison_fixture())
    assert numbers(result.answer) == {"84200.00", "53219.00"}
    assert [(s.document, s.page) for s in result.sources] == [
        ("invoice.pdf", 1), ("other.txt", 1)
    ]


@pytest.mark.parametrize("field,claim", [
    ("answer", "The difference is 30,981.00."),
    ("explanation", "Passages 1 and 2 confirm both totals."),
    ("explanation", "Invoice INV-314 is higher."),
    ("answer", "The amount is 84200."),
    ("answer", "The amount is -84,200.00."),
    ("explanation", "The value is 53219.00%."),
    ("values", ["4200.00"]),
])
def test_numeric_errors_do_not_leak_contents(field, claim):
    from src.generation.evidence import NumericCitationError

    with pytest.raises(NumericCitationError) as exc:
        validated(*comparison_fixture(**{field: claim}))
    assert exc.value.field == field
    assert str(claim) not in str(exc.value)


@pytest.mark.parametrize("full,fragment", [
    ("-84200.00", "84200.00"),
    ("84200.00%", "84200.00"),
    ("184200.00", "84200.00"),
    ("84200.00", "84200"),
    ("84,200.00", "200.00"),
])
def test_partial_numeric_quotes_rejected(full, fragment):
    from src.generation.evidence import complete_excerpt

    assert not complete_excerpt(fragment, "Total: " + full)
    assert complete_excerpt(full, "Total: " + full)


def test_second_unsupported_comparison_stops(monkeypatch):
    from src.generation import evidence as module

    bad, documents, selected = comparison_fixture(explanation="See passages 1 and 2.")
    receipts = []
    prompts = []

    def invalid_draft(model, prompt, context, schema, history):
        assert model == GROQ and schema is Draft
        prompts.append(prompt)
        history.append({"schema": "Draft"})
        return bad

    monkeypatch.setattr(module, "ask_model", invalid_draft)
    with pytest.raises(module.NumericCitationError):
        module.checked_draft("Compare", {}, documents, selected, receipts)
    assert len(prompts) == 2 and prompts[0] != prompts[1]
    assert [r["grounded"] for r in receipts] == [False, False]


def test_single_document_failure_is_not_retried(monkeypatch):
    from src.generation import evidence as module

    def invalid_draft(model, prompt, context, schema, history):
        history.append({"schema": "Draft"})
        return evidence(answer="Invented 888.", values=[],
                        citations=[dict(passage=1, quote=rows[0]["text"])])

    monkeypatch.setattr(module, "ask_model", invalid_draft)
    receipts = []
    with pytest.raises(module.NumericCitationError):
        module.checked_draft("Extract", {}, rows[:1], names[:1], receipts)
    assert len(receipts) == 1


def test_corrected_comparison_still_needs_groq_review(monkeypatch):
    from src.generation import evidence as module

    good, documents, selected = comparison_fixture()
    bad = good.model_copy(update={"explanation": "See passages 1 and 2."})
    drafts = iter([bad, good])
    receipts = []

    def review_unavailable(model, prompt, context, schema, history):
        assert model == GROQ
        if schema is Draft:
            history.append({"schema": "Draft"})
            return next(drafts)
        assert schema is module.Verdict
        assert context["proposal"] == good.model_dump()
        raise InferenceError("Review unavailable")

    monkeypatch.setattr(module, "passages", lambda *args: documents)
    monkeypatch.setattr(module, "ask_model", review_unavailable)
    with pytest.raises(InferenceError, match="Review unavailable"):
        module.answer(None, selected, "Compare both invoice totals.", receipts)
    assert receipts[0]["grounded"] is False
    assert receipts[1]["numeric_check"] == "passed"


def test_comparison_check_rejects_swapped_sources():
    from scripts.check_intelligence import verify_comparison

    result = validated(*comparison_fixture())
    result.sources[0].document, result.sources[1].document = (
        result.sources[1].document, result.sources[0].document
    )
    with pytest.raises(InferenceError, match="original document"):
        verify_comparison(result, [], True)
