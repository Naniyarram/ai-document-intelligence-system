import logging
import shutil
import sys
from pathlib import Path
from uuid import uuid4

import streamlit as st

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ui import documents, evaluation, questions, workflows
from ui.components import link, navigate, remote_enabled, select

PAGES = {
    "Documents": "folder_open",
    "Ask": "search",
    "Extract": "fact_check",
    "Compare": "difference",
    "Review": "rule",
    "History": "history",
    "Evaluation": "monitoring",
}


def sidebar(pipe):
    state = st.session_state
    with st.sidebar:
        st.subheader(":material/description: Document Intelligence")
        st.caption("WORKSPACE")
        for page, icon in PAGES.items():
            if page == "Evaluation":
                st.divider()
            st.button(
                page,
                key="nav-" + page,
                icon=f":material/{icon}:",
                width="stretch",
                type="primary" if page == state.page else "tertiary",
                on_click=navigate,
                args=(page,),
            )
        st.divider()
        names = pipe.get_document_list()
        if names:
            # Jobs can select a new revision without a change event from the picker.
            if state.get("document_choice") != state.active_doc:
                state.document_choice = state.active_doc
            st.selectbox(
                "Active document",
                names,
                key="document_choice",
                on_change=change_document,
            )
        if state.pending:
            st.caption(f"Awaiting processing updates · {len(state.pending)}")
        st.caption(
            "External answers enabled" if remote_enabled() else "Local excerpts mode"
        )
        if remote_enabled(True):
            st.caption("External vision enabled")
        else:
            st.caption("Local OCR" if shutil.which("tesseract") else "OCR unavailable")


def change_document():
    select(st.session_state.document_choice)


def main():
    st.set_page_config(
        page_title="Document Intelligence",
        page_icon=":material/description:",
        layout="wide",
    )
    state = st.session_state
    for key, value in dict(
        workspace=uuid4().hex,
        pending=[],
        page="Documents",
        records={},
        active_doc=None,
        upload_number=0,
        results={},
    ).items():
        state.setdefault(key, value)
    try:
        if "pipeline" not in state:
            from pipeline import DocumentPipeline

            with st.spinner("Opening workspace…"):
                state.pipeline = DocumentPipeline()
        pipe = state.pipeline
        if state.page == "Documents":
            documents.refresh(pipe)
        sidebar(pipe)
        name = state.active_doc
        if state.page == "Documents":
            documents.documents(pipe)
        elif state.page == "Evaluation":
            evaluation.render_evaluation()
        elif not name:
            st.title(state.page)
            st.info(
                "Open Documents to upload a file, check processing status or try the sample agreement."
            )
            link("Open documents", "Documents", "folder_open", primary=True)
        elif state.page == "Ask":
            questions.render_qa(pipe, name)
        elif state.page == "Extract":
            workflows.structured(pipe, name)
            questions.render_extract(pipe, name)
        elif state.page == "Compare":
            workflows.comparison(pipe)
        elif state.page == "Review":
            workflows.review(pipe, name)
        elif state.page == "History":
            workflows.version_history(pipe, name)
    except Exception as exc:
        logging.error("Streamlit view %s failed (%s)", state.page, type(exc).__name__)
        st.error(
            "This view couldn't load. Retry or check the document store and service configuration."
        )
        st.button("Retry")


if __name__ == "__main__":
    main()
