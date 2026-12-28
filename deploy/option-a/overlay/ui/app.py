from uuid import uuid4

import streamlit as st

from ui import documents, questions, workflows
from ui.components import link, navigate

PAGES = {"Documents": "folder_open", "Ask": "search", "Extract": "fact_check", "Review": "rule"}


def main():
    st.set_page_config(page_title="Document Intelligence", page_icon=":material/description:", layout="wide")
    state = st.session_state
    state.setdefault("workspace", uuid4().hex)
    state.setdefault("active_doc", None)
    state.setdefault("page", "Documents")
    state.setdefault("records", {})
    state.setdefault("results", {})

    with st.sidebar:
        st.subheader(":material/description: Document Intelligence")
        st.caption("INTERACTIVE DEMO")
        for page, icon in PAGES.items():
            st.button(page, key="nav-" + page, icon=f":material/{icon}:", width="stretch",
                      type="primary" if page == state.page else "tertiary",
                      on_click=navigate, args=(page,))
        st.divider()
        st.caption("Sample agreement only · Local search and excerpts")
        st.caption("Questions and reviews stay in this session. Please avoid personal information.")

    if state.page == "Documents":
        documents.documents()
    elif not state.active_doc:
        st.info("Open the sample agreement to get started.")
        link("Open documents", "Documents", "folder_open", primary=True)
    elif state.page == "Ask":
        questions.render_qa(state.pipeline, state.active_doc)
    elif state.page == "Extract":
        workflows.structured(state.pipeline, state.active_doc)
        questions.render_extract(state.pipeline, state.active_doc)
    elif state.page == "Review":
        workflows.review(state.pipeline, state.active_doc)
