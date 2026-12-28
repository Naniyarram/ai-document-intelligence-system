import pytest
from src.chunking.semantic_chunker import TextChunk
from src.extraction.structured import extract, validate, Candidates


def test_totals():
    record = extract(
        "invoice",
        [TextChunk("Quantity: 3\nUnit Price: 4.00\nTax: 1\nTotal: 10", "inv", 2)],
    )
    assert record["fields"]["due"] is None and record["issues"] == ["total mismatch"]
    assert record["evidence"]["unit_price"][0]["raw"] == "4.00"


def test_bad_fields():
    with pytest.raises(ValueError):
        extract("invoice", [])
    with pytest.raises(ValueError):
        Candidates.model_validate({"values": [{"field": "vendor", "page": -1}]})
    fields, issues = validate("invoice", {"issued": "2024-02-30", "quantity": "-1"})
    assert len(issues) == 2 and fields["issued"] is None
    record = extract("contract", [TextChunk("Total: 4\nTotal: 7", "x", 0)])
    assert record["fields"]["total"] is None and record["issues"]


def test_financial():
    assert validate("financial report", {"revenue": 20, "expenses": 10, "profit": 9})[1]
    assert validate("contract", {"issued": "2024-03-01", "expires": "2023-03-01"})[1]


def test_unverified_model_values(monkeypatch):
    from unittest.mock import Mock
    import src.extraction.structured as module

    client = Mock()
    client.complete.return_value = Candidates(
        values=[
            dict(field="vendor", raw="Acme", page=0),
            dict(field="total", raw="300", page=9),
        ]
    )
    monkeypatch.setattr(module, "provider", lambda: client)
    data = extract("invoice", [TextChunk("Vendor: Acme", "doc", 0)], True)
    assert data["fields"]["vendor"] == "Acme"
    assert data["fields"]["total"] is None
    assert "unverified evidence" in data["issues"]


def test_agreement_uses_contract_evidence():
    from pipeline import DocumentPipeline

    pipe = DocumentPipeline()
    pages = pipe.loader.load("data/sample_consulting_agreement.txt")
    record = extract("contract", pipe.chunker.chunk(pages))
    fields = record["fields"]
    assert fields["identifier"] is None
    assert fields["issued"] == "2024-01-15"
    assert fields["total"] == "84200.00"
    assert "Acme Corporation" in fields["parties"]
    assert "installments" in fields["payment_terms"]
    assert "Delaware" in fields["clauses"]
    assert record["evidence"]["total"][0]["raw"] == "$84,200.00"
