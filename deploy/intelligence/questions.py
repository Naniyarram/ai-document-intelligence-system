"""Document and comparison questions share attribution, review and consent controls."""

import streamlit as st
from src.generation.evidence import answer
from src.generation.model_pair import InferenceError
from src.ingestion.guarded import InvalidUpload


def show_receipts(receipts):
    for r in receipts:
        status = "schema validated"
        if r.get("grounded") is False:
            status = "rejected by numeric citation check"
        st.text(f"{r['provider']} · {r['requested']} · HTTP {r['http']} · {r['schema']} {status}")


def display(question, result):
    st.text(question)
    st.badge("Source matched" if result.sources else "Insufficient evidence")
    st.subheader("Answer")
    st.text(result.answer)
    st.text(result.explanation)
    if result.values:
        st.caption("Extracted values")
        st.text(" · ".join(result.values))
    for source in result.sources:
        st.text(f"{source.document} · Page {source.page}")
        if source.visual:
            st.caption("Includes machine-read visual evidence. Check the original.")
        st.text(source.quote)


def ask(pipe, name, mode):
    state = st.session_state
    names = [name]
    if (
        mode == "qa"
        and len(pipe.collection_ids) > 1
        and st.checkbox("Compare selected documents")
    ):
        names = st.multiselect(
            "Documents", list(pipe.collection_ids), default=list(pipe.collection_ids)
        )
        if len(names) < 2:
            st.info("Choose at least two documents.")
            return
    for index, source in enumerate(names):
        st.text(f"{chr(65 + index)} · {source}")
    key = (mode, tuple(pipe.collection_ids[n] for n in names))
    with st.form(f"question-{mode}-{'-'.join(key[1])}", clear_on_submit=True):
        question = st.text_input("Question", max_chars=320)
        consent = st.checkbox(
            "Send this question and relevant passages to Groq for drafting and review. Use only non-sensitive material."
        )
        submit = st.form_submit_button("Ask document", type="primary")
    if submit:
        if not consent:
            st.warning("Confirm external processing to ask a question.")
            return
        state.results.pop(key, None)
        receipts = []
        try:
            with st.spinner(
                "Retrieving passages, drafting an answer and checking the evidence…"
            ):
                result = answer(pipe, names, question, receipts)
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
