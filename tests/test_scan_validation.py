"""Check the synthetic invoice oracle independently of provider availability."""

import pytest

from scripts.check_intelligence import matches_amount, run, verify_visual_answer
from src.generation.evidence import Answer, Source
from src.generation.model_pair import InferenceError


def invoice_amount(text):
    return matches_amount(text, "84200")


@pytest.mark.parametrize("text", [
    "84200", "84200.", "$84,200.00", "The invoice total is $84,200.00.",
    "84200.00, per the invoice.", "Total: 84,200.", "Total | 84200.00 |",
])
def test_whole_invoice_amount(text):
    assert invoice_amount(text)


@pytest.mark.parametrize("text", [
    "184200", "842000", "84,200.01", "84200.1", "84200.000", "84200.00.01",
    "1,84,200.00", "84200,000", "-84200", "−84,200.00", "-$84,200.00",
    "84200.00%", "84200%", "INV84200", "84200USD", "84200e3", "",
])
def test_reject_other_numbers(text):
    assert not invoice_amount(text)


def result():
    source = Source(document="scan.pdf", page=2, visual=True, quote="Total: 84200.00")
    return Answer(status="supported", answer="The invoice total is $84,200.00.",
                  explanation="Invoice total.", values=["84200.00"], sources=[source])


def check(reply):
    verify_visual_answer(reply, "scan.pdf", 2, invoice_amount)


def test_sentence_and_exact_page_are_accepted(capsys):
    check(result())
    output = capsys.readouterr().out
    assert "page_2_citation_match=True" in output and "84200" not in output


@pytest.mark.parametrize("field,value", [
    ("document", "other.pdf"), ("page", 1), ("quote", "Total: 84200.01"), ("visual", False)
])
def test_require_original_visual_citation(field, value):
    reply = result()
    setattr(reply.sources[0], field, value)
    with pytest.raises(InferenceError, match="citation on page 2"):
        check(reply)


def test_expected_value_only_in_sources_does_not_pass(capsys):
    reply = result()
    reply.answer = "PRIVATE_CONTENT"
    with pytest.raises(InferenceError, match="answer missing") as exc:
        check(reply)
    assert "PRIVATE_CONTENT" not in str(exc.value) + capsys.readouterr().out


def test_abstention_is_reported_separately():
    reply = Answer(status="insufficient", answer="", explanation="", values=[], sources=[])
    with pytest.raises(InferenceError, match="insufficient evidence"):
        check(reply)


def test_scan_only_must_be_explicitly_live():
    with pytest.raises(ValueError):
        run(scan_only=True)
    with pytest.raises(ValueError):
        run(live=True, scan_only=True, chart_only=True)
