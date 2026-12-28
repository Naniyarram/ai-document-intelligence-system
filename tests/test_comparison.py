from src.extraction.structured import extract
from src.chunking.semantic_chunker import TextChunk
from src.comparison import compare


def test_three_way():
    group = {}
    for kind, qty, price in [
        ("order", 12, "2"),
        ("invoice", 14, "2.00"),
        ("receipt", 12, "3"),
    ]:
        text = f"Identifier: P1\nPO Reference: p1\nQuantity: {qty}\nUnit Price: {price}\nVendor: ACME"
        group[kind] = extract(kind, [TextChunk(text, kind, 1)])
    problems = compare(group)
    assert {p["field"] for p in problems if p["type"] == "discrepancy"} == {
        "quantity",
        "unit_price",
    }
    assert all(
        p["sources"]["order"][0]["page"] == 1
        for p in problems
        if p["type"] == "discrepancy"
    )
    assert any(p["type"] == "missing" for p in problems)
    assert (
        compare({"a": group["invoice"], "b": group["invoice"]})[0]["type"]
        == "duplicate"
    )
