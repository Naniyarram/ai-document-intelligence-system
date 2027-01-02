"""Offline contract tests. These do not measure provider answer quality."""

import json
from types import SimpleNamespace

import pytest

from src.generation import evidence, model_pair


def decode(answer, explanation, values):
    content = dict(answer=answer, explanation=explanation, values=values,
                   citations=[dict(passage=1, quote="Python and SQL")])
    return model_pair.decode_output(json.dumps(dict(answers=[content])), evidence.Draft)


@pytest.mark.parametrize("field", ["answer", "explanation"])
@pytest.mark.parametrize("blank", ["", "   ", "\t\n", "\u00a0"])
def test_populated_draft_requires_both_fields(field, blank):
    item = dict(answer="Python", explanation="Listed skill.", values=["Python"])
    item[field] = blank
    with pytest.raises(model_pair.OutputError) as error:
        decode(**item)
    assert (error.value.field, error.value.kind) == (field, "string_too_short")
    assert "Python" not in str(error.value)


def test_abstention_is_still_explicit():
    draft = model_pair.decode_output('{"answers":[]}', evidence.Draft)
    assert draft.status == "insufficient" and not draft.citations


def test_rejected_value_is_numbered_but_never_recorded():
    draft = decode("Python", "Listed skill.", ["Python", "PRIVATE_MISSING"])
    rows = [dict(document="a", text="Python and SQL", page=1, visual=False)]
    with pytest.raises(evidence.TextCitationError) as rejected:
        evidence.validated(draft, rows, ["a"])
    assert rejected.value.position == 2
    assert rejected.value.reason == "absent from retrieved text"
    assert "PRIVATE_MISSING" not in repr(vars(rejected.value)) + str(rejected.value)


def test_private_diagnostics_never_change_matching():
    from deploy.intelligence.questions import value_matches

    draft = decode("Python", "Listed skill.", ["Ｐython"])
    rows = [dict(document="a", text="Python and SQL", page=1, visual=False)]
    assert value_matches(draft.values[0], rows[0]["text"]) == "compatibility form"
    with pytest.raises(evidence.TextCitationError):
        evidence.validated(draft, rows, ["a"])


def test_local_inspection_excludes_replaced_session_data(monkeypatch):
    from deploy.intelligence import questions

    rows = [dict(document_id="previous", document="a", chunk_index=0)]
    pipe = SimpleNamespace(collection_ids={"a": "new"})
    monkeypatch.setattr(questions.st, "expander", lambda *args: pytest.fail("wrong session"))
    questions.inspect_value(pipe, "value", rows, [])


@pytest.mark.parametrize("second", ["", "Listed skill."])
def test_incomplete_output_uses_only_existing_draft_budget(monkeypatch, second):
    prompts = []

    def generate(model, prompt, context, schema, receipts):
        prompts.append(prompt)
        explanation = " " if len(prompts) == 1 else second
        receipts.append({})
        return decode("Python", explanation, ["Python"])

    monkeypatch.setattr(evidence, "ask_model", generate)
    rows = [dict(document="a", text="Python and SQL", page=1, visual=False)]
    args = ("Use evidence.", {"question": "Which skills?"}, rows, ["a"], [])
    if second:
        _, result = evidence.checked_draft(*args)
        assert result.sources[0].quote == rows[0]["text"]
    else:
        with pytest.raises(model_pair.OutputError):
            evidence.checked_draft(*args)
    assert len(prompts) == 2
    assert "explanation (string_too_short)" in prompts[1]
