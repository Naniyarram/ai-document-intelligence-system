from copy import deepcopy
from threading import Lock

import streamlit as st

from src.jobs import SAMPLE, validate_file
from ui.components import link

# One CPU is shared by all sessions. Keep model calls serial.
model_lock = Lock()


@st.cache_resource(show_spinner=False)
def agreement_index():
    from pipeline import DocumentPipeline

    validate_file(SAMPLE.name, SAMPLE.read_bytes())
    builder = DocumentPipeline()
    with model_lock:
        summary = builder.index(str(SAMPLE), original_filename=SAMPLE.name)
        if type(builder.embedder.model).__name__ != "SentenceTransformer":
            raise RuntimeError("Local embedding weights are unavailable.")
        if not summary["indexed_chunks"] or summary["indexed_chunks"] != summary["total_chunks"]:
            raise RuntimeError("Incomplete sample index.")
    return builder.embedder, builder.all_chunks[SAMPLE.name], summary


def open_agreement():
    from pipeline import DocumentPipeline

    embedder, chunks, summary = agreement_index()
    pipe = DocumentPipeline()
    pipe._embedder = embedder
    pipe.collection_ids[SAMPLE.name] = SAMPLE.name
    pipe.all_chunks[SAMPLE.name] = deepcopy(chunks)
    pipe.indexed_documents[SAMPLE.name] = summary.copy()
    st.session_state.pipeline = pipe
    st.session_state.active_doc = SAMPLE.name


def documents():
    st.title("Consulting agreement")
    st.write("Find the fee, check the payment schedule and review the contract terms against the source.")
    if not st.session_state.active_doc:
        st.caption("The first visit loads the search models. This can take a couple of minutes.")
        if st.button("Open sample agreement", icon=":material/description:", type="primary"):
            with st.spinner("Preparing the agreement for search…"):
                open_agreement()
            st.rerun()
    else:
        stats = st.session_state.pipeline.indexed_documents[SAMPLE.name]
        st.badge("Ready", color="green", icon=":material/check_circle:")
        st.caption(f"{stats['total_pages']} logical pages · {stats['indexed_chunks']} indexed passages")
        with st.container(horizontal=True):
            link("Ask a question", "Ask", "search", SAMPLE.name, True)
            link("Extract fields", "Extract", "fact_check", SAMPLE.name)
    with st.expander("Read the original agreement"):
        validate_file(SAMPLE.name, SAMPLE.read_bytes())
        st.text(SAMPLE.read_text(encoding="utf-8"))
