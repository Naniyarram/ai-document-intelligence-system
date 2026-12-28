import streamlit as st
from time import monotonic

from ui.components import label, table
from ui.documents import SAMPLE, model_lock

SAMPLE_QUESTIONS = [
    "What are the three payment milestones and their amounts?",
    "How can either party terminate this agreement, and what notice is required?",
    "What confidentiality obligations survive after the agreement ends?",
]


TEMPLATES = {
    "All entities (dates, names, amounts)": (
        "Extract all named entities: dates, organizations, people, money amounts, and key terms."
    ),
    "Key clauses (contracts)": (
        "List all key clauses with their clause numbers and brief descriptions."
    ),
    "Table of contents": "List all sections and headings found in this document.",
    "Important numbers & figures": (
        "Extract all numerical data, statistics, and financial figures."
    ),
    "Action items / deadlines": (
        "List all action items, deadlines, and obligations mentioned."
    ),
    "Custom": "",
}


def query(pipe, name, question, mode):
    if len(question) > 320:
        st.warning("Use 320 characters or fewer.")
        return
    if not question.strip():
        st.warning("Enter a question or choose a suggestion.")
        return
    now = monotonic()
    if now - st.session_state.get("last_search", -10) < 2:
        st.warning("Wait a moment before starting another search.")
        return
    st.session_state.last_search = now
    history = st.session_state.results.setdefault((pipe.collection_ids[name], mode), [])
    with st.spinner("Searching the document…"), model_lock:
        try:
            if mode != "qa":
                pipe.reset_conversation()
            result = pipe.query(
                question=question.strip(), collection_name=name, mode=mode
            )
        except Exception:
            st.error("Search failed. Check the document index and try again.")
            return
        finally:
            if mode != "qa":
                pipe.reset_conversation()
    history.append((question, result))
    del history[:-5]


def response(pipe, name, question, result):
    sources = result.get("sources", [])
    with st.container(border=True):
        st.text(question)
        if not sources:
            st.warning(
                "No matching evidence was returned. Try a phrase from the document or check processing details."
            )
            return
        if result.get("model") == "local-fallback":
            st.badge("Local excerpts", icon=":material/format_quote:", color="blue")
            if result.get("reason") not in ("disabled", "missing_key", None):
                st.caption(
                    "The answer provider was unavailable. Check the passages directly."
                )
        elif result.get("reason"):
            st.warning("Answer generation failed. Check the retrieved pages below.")
        else:
            st.badge("Generated answer", color="violet")
            st.caption(
                "Model references may use zero-based page offsets. The source list starts at page one."
            )
        if not result.get("reason") or result.get("model") == "local-fallback":
            if "does not provide enough information" in result["answer"]:
                st.info(
                    "The document does not provide enough information to answer this."
                )
            else:
                st.text(result["answer"])
        st.markdown("**Source pages**")
        st.caption(
            "Open a retrieved page to check the wording. Text blocks, slides and sheets use logical pages."
        )
        for source in sources:
            page = source["page"]
            number = int(page) + 1 if str(page).isdigit() else "unknown"
            with st.expander(f"Page {number}", icon=":material/article:"):
                st.text(
                    " · ".join(
                        filter(
                            None,
                            [name, source.get("section"), source.get("content_type")],
                        )
                    )
                )
                for chunk in pipe.all_chunks[name]:
                    if str(chunk.page_number) == str(page):
                        st.text(chunk.text)
        with st.expander("Retrieval details"):
            if result.get("model"):
                st.text(result["model"])
            stats = result.get("retrieval")
            if stats:
                table([{label(k): v for k, v in stats.items()}])


def render_qa(pipe, name):
    st.title("Ask a question")
    st.text(name)
    uid = pipe.collection_ids[name]
    history = st.session_state.results.setdefault((uid, "qa"), [])
    with st.form(f"ask-{uid}", clear_on_submit=True):
        question = st.text_input(
            "Question", placeholder="What are the payment terms?", max_chars=320
        )
        if st.form_submit_button(
            "Ask document", type="primary", icon=":material/search:"
        ):
            query(pipe, name, question, "qa")
    with st.expander("Suggested questions", expanded=not history):
        suggestions = [
            "Summarize this document",
            "What are the key entities?",
            "List all important dates",
            "What are the main topics?",
        ]
        if name == SAMPLE.name:
            suggestions = SAMPLE_QUESTIONS + suggestions
        for suggestion in suggestions:
            if st.button(suggestion, type="tertiary", icon=":material/north_west:"):
                query(pipe, name, suggestion, "qa")
                st.rerun()
    if history:
        response(pipe, name, *history[-1])
        if len(history) > 1:
            with st.expander(f"Earlier questions ({len(history) - 1})"):
                for previous in reversed(history[:-1]):
                    response(pipe, name, *previous)
        if st.button("Clear conversation"):
            history.clear()
            pipe.reset_conversation()
            st.rerun()


def render_extract(pipe, name):
    uid = pipe.collection_ids[name]
    with st.expander(
        "Find clauses, entities or deadlines", icon=":material/manage_search:"
    ):
        choice = st.selectbox("Template", TEMPLATES)
        prompt = st.text_area(
            "Instructions", TEMPLATES[choice], max_chars=320, key=f"prompt-{uid}-{choice}"
        )
        if st.button("Search passages"):
            query(pipe, name, prompt, "extract")
        results = st.session_state.results.get((uid, "extract"))
        if results:
            question, result = results[-1]
            response(pipe, name, question, result)
            entities = [
                {"Category": label(k), "Value": v}
                for k, values in result.get("entities", {}).items()
                for v in values
            ]
            if entities:
                st.markdown("**Entities in retrieved passages**")
                table(entities)
    with st.expander("Check for numerical anomalies", icon=":material/troubleshoot:"):
        st.caption(
            "Checks the retrieved passages for unusual amounts. This scan may miss values elsewhere in the file."
        )
        if st.button("Scan for anomalies"):
            query(
                pipe,
                name,
                "Flag unusual amounts, duplicate values and inconsistent dates.",
                "anomaly",
            )
        results = st.session_state.results.get((uid, "anomaly"))
        if results:
            question, result = results[-1]
            if result.get("anomalies"):
                table(result["anomalies"])
            elif result.get("sources"):
                st.info("The statistical check flagged no values in these passages.")
            response(pipe, name, question, result)
