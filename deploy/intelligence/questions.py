"""Document and comparison questions share attribution, review and consent controls."""

import streamlit as st
from src.evaluation.scoring import Criterion, Rubric
from src.verification.claims import Comparison
from src.generation.evidence import answer
from src.generation.model_pair import InferenceError
from src.ingestion.guarded import InvalidUpload


def show_receipts(receipts):
    for r in receipts:
        status = "schema validated"
        if not r.get("validated"):
            status = f"invalid output ({r['field']}, {r['reason']})"
        elif r.get("grounded") is False:
            status = "rejected by citation check"
        elif "review" in r and not all(r["review"].values()):
            status = "rejected by evidence review"
        st.text(f"{r['provider']} · {r['requested']} · HTTP {r['http']} · {r['schema']} {status}")


RUBRICS = {
    "Generative AI engineer": """15 Python and software engineering
15 Machine learning
20 LLM applications
20 Retrieval and vector search
15 Cloud deployment
10 MLOps and monitoring
5 Multimodal processing""",
    "Research quality": """30 Methodology
30 Evidence quality
25 Reproducibility
15 Limitations""",
    "Report quality": """40 Evidence
35 Clarity
25 Actionable recommendations""",
    "Custom": "",
}


def parse_rubric(target, text):
    criteria = []
    for line in text.splitlines():
        if line.strip():
            weight, name = line.split(maxsplit=1)
            criteria.append(Criterion(weight=int(weight), name=name))
    return Rubric(target=target, criteria=criteria)


def display_comparison(result):
    review = result.verification
    if result.status != "supported":
        st.warning(
            "Partial analysis" if result.status == "partial" else "Insufficient verified evidence"
        )
    if review.unverified or review.rejected or review.contradicted:
        st.text(
            f"Withheld · {review.unverified} unverified, {review.rejected} unsupported, "
            f"{review.contradicted} contradicted"
        )
    if review.missing_documents:
        st.text("Missing evidence · " + ", ".join(review.missing_documents))
    if result.scores:
        st.subheader("Evidence scores")
        st.text(result.rubric.target)
        st.table(
            [
                {
                    "Document": s.document,
                    "Coverage": f"{s.coverage}%",
                    "Score / 100": "—" if s.points is None else str(s.points),
                    "Rank": str(s.rank or "—"),
                    "Missing criteria": ", ".join(s.missing) or "—",
                }
                for s in result.scores
            ]
        )
        st.caption(
            "Ratings describe evidence in the selected passages. Review the sources before making decisions."
        )
    with st.expander("Verified result JSON"):
        st.json(result.model_dump(mode="json"))


def display(question, result):
    st.text(question)
    if isinstance(result, Comparison):
        display_comparison(result)
    else:
        st.badge("Source matched" if result.sources else "Insufficient evidence")
    st.subheader("Answer")
    st.text(result.answer)
    st.text(result.explanation)
    if result.values:
        st.caption("Extracted values")
        st.text(" · ".join(result.values))
    for source in result.sources:
        label = f"E{source.evidence_id} · {source.alias} · " if isinstance(result, Comparison) else ""
        st.text(f"{label}{source.document} · Page {source.page}")
        if not source.document.lower().endswith(".pdf"):
            st.caption("Page numbers refer to logical sections, slides or image frames.")
        if source.visual:
            st.caption("Includes machine-read visual evidence. Check the original.")
        st.text(source.quote)


def ask(pipe, name, mode):
    state = st.session_state
    names = [name]
    if mode == "qa" and len(pipe.collection_ids) > 1 and st.checkbox("Compare selected documents"):
        names = st.multiselect("Documents", list(pipe.collection_ids), default=list(pipe.collection_ids))
        if len(names) < 2:
            st.info("Choose at least two documents.")
            return
    for index, source in enumerate(names):
        st.text(f"{chr(65 + index)} · {source}")
    preset = None
    if len(names) > 1 and st.checkbox("Score against a rubric"):
        preset = st.selectbox("Rubric", list(RUBRICS))
        st.caption(
            "Evidence levels from 1 to 4 reflect a mention, applied example, outcome or repeated outcomes. "
            "Only complete evidence earns an overall score. Use job-relevant criteria for role comparisons."
        )
    key = (mode, tuple(pipe.collection_ids[n] for n in names), preset)
    with st.form(f"question-{mode}-{'-'.join(key[1])}", clear_on_submit=False):
        if preset:
            target = st.text_input(
                "Evaluation target", value=preset if preset != "Custom" else "", max_chars=120
            )
            weights = st.text_area(
                "One weight and criterion per line, up to seven. Weights must total 100.",
                value=RUBRICS[preset],
                max_chars=500,
            )
        question = st.text_input("Question", max_chars=320)
        if preset:
            st.caption("The target and criteria are also sent to Groq.")
        consent = st.checkbox(
            "Send this question and relevant passages to Groq for drafting and review. Use only non-sensitive material."
        )
        submit = st.form_submit_button("Ask document", type="primary")
    if submit:
        if not question.strip():
            st.warning("Enter a question first.")
            return
        if not consent:
            st.warning("Confirm external processing to ask a question.")
            return
        state.results.pop(key, None)
        try:
            rubric = parse_rubric(target, weights) if preset else None
        except ValueError:
            st.warning(
                "Enter a target and 1–7 distinct criteria with positive integer weights totaling 100."
            )
            return
        receipts = []
        try:
            with st.spinner("Retrieving passages, drafting an answer and checking the evidence…"):
                result = answer(pipe, names, question, receipts, rubric=rubric)
            state.results[key] = (question, result, receipts)
        except (InferenceError, InvalidUpload) as exc:
            st.error(str(exc))
        except Exception:
            st.error("Could not verify the selected evidence. No answer released.")
        if key not in state.results:
            show_receipts(receipts)
    if key in state.results:
        q, result, receipts = state.results[key]
        display(q, result)
        show_receipts(receipts)


def render_qa(pipe, name):
    st.title("Ask a question")
    ask(pipe, name, "qa")


def render_extract(pipe, name):
    with st.expander("Ask about clauses, entities or deadlines"):
        ask(pipe, name, "extract")
