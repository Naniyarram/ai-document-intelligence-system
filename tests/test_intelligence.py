"""Deterministic validation and OCR checks. No simulated provider completions."""

from io import BytesIO

import pytest
from PIL import Image
from pydantic import ValidationError

from scripts.upload_samples import examples
from src.generation.evidence import Draft, validated, numbers
from src.generation.model_pair import (
    GROQ,
    NVIDIA,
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
    assert client_for(NVIDIA).url == "https://openrouter.ai/api/v1"
    for model in [GROQ, NVIDIA]:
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
