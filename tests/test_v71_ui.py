"""Exercise the actual comparison form and the scoring consent boundary."""

from streamlit.testing.v1 import AppTest

from deploy.intelligence import questions
from src.evaluation.scoring import score_documents
from src.verification.claims import Comparison, ReviewSummary


def test_rubric_form_requires_valid_weights_and_consent(monkeypatch):
    seen = []

    def evaluate(pipe, names, question, receipts, rubric):
        seen.append((names, rubric.target))
        return Comparison(
            status="insufficient",
            task_type="evaluation",
            sources=[],
            answer="No verified claims.",
            explanation="Missing evidence.",
            rubric=rubric,
            scores=score_documents(rubric, ["A", "B"], []),
            verification=ReviewSummary(method="semantic", missing_documents=["A", "B"]),
        )

    monkeypatch.setattr(questions, "answer", evaluate)
    app = AppTest.from_string(
        """
from types import SimpleNamespace
import streamlit as st
from deploy.intelligence.questions import render_qa
st.session_state.setdefault("results", {})
render_qa(SimpleNamespace(collection_ids={"a.pdf":"first", "b.pdf":"second"}), "a.pdf")
""",
        default_timeout=45,
    ).run()
    app.checkbox[0].check().run()
    app.checkbox[1].check().run()
    assert not app.exception
    app.text_input[1].input("Compare both profiles.")
    app.button[0].click().run()
    assert not seen and "Confirm" in app.warning[0].value
    app.checkbox[2].check()
    app.text_area[0].input("70 SQL")
    app.button[0].click().run()
    assert not seen and "100" in app.warning[0].value
    app.text_input[0].input("Data engineer")
    app.text_area[0].input("100 SQL")
    app.button[0].click().run()
    assert not app.exception and not app.error and app.table and app.json
    assert seen == [(["a.pdf", "b.pdf"], "Data engineer")]
    assert "Insufficient" in app.warning[0].value
    app.run()
    assert app.table and len(seen) == 1
