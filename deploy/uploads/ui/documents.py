"""Public document controls. Keep the raw filename out of markdown and disk paths."""

import os
import time


import streamlit as st

from src.ingestion.guarded import InvalidUpload, MAX_MB, MAX_DOCS, MIME
from src.jobs import SAMPLE, validate_file
from src.session_documents import TTL, exclusive, model_lock, start_sweeper, Workspace
from ui.components import link

AI = os.getenv("SESSION_AI") == "1"

__all__ = ["SAMPLE", "model_lock", "documents"]


@st.cache_resource
def cleanup_task():
    start_sweeper()
    return True


def prepare():
    cleanup_task()
    s = st.session_state
    if "pipeline" in s:
        try:
            with exclusive():
                s.pipeline.touch()
            return
        except InvalidUpload as exc:
            if not s.pipeline.expired:
                st.info(str(exc))
                st.stop()
            s.clear()
            st.info("The temporary session expired. Choose a document to start again.")
    pipe = Workspace()
    s.update(
        pipeline=pipe,
        workspace=pipe.owner,
        records=pipe.records,
        results=pipe.results,
        demo_reviews=pipe.reviews,
        page="Documents",
        active_doc=None,
        upload_number=0,
    )


def sidebar():
    s = st.session_state
    names = list(s.pipeline.collection_ids)
    if names:
        previous = s.active_doc
        if previous not in names:
            previous = names[-1]
        s.active_doc = st.selectbox(
            "Active document",
            names,
            index=names.index(previous),
            key=f"active-{s.upload_number}",
        )
        if st.button("Clear session", icon=":material/delete:"):
            try:
                with exclusive():
                    s.pipeline.clear()
            except InvalidUpload as exc:
                st.warning(str(exc))
                return
            s.clear()
            st.rerun()
    st.caption(f"Temporary session · expires after {TTL // 60} minutes of inactivity.")
    st.caption("Use non-sensitive documents. Search and OCR run locally.")
    if AI:
        st.caption("AI questions use Groq and OpenRouter. Visual pages use OpenRouter.")


def process(name, mime, data):
    s = st.session_state
    if time.monotonic() - s.get("last_upload", -10) < 2:
        st.warning("Please wait a moment before uploading another document.")
        return
    s.last_upload = time.monotonic()
    with st.status("Processing document", expanded=True) as status:
        try:
            if AI:
                from src.generation.evidence import analyze_visual
                from src.generation.model_pair import InferenceError

                receipts = []
                try:
                    summary = s.pipeline.upload(
                        name,
                        mime,
                        data,
                        status.write,
                        vision=lambda page: analyze_visual(page, receipts),
                    )
                    summary["calls"] = receipts
                except InferenceError as exc:
                    status.update(
                        label="Vision verification failed", state="error", expanded=True
                    )
                    st.error(str(exc))
                    return
            else:
                s.pipeline.upload(name, mime, data, status.write)
        except InvalidUpload as exc:
            status.update(label="Document rejected", state="error", expanded=True)
            st.error(str(exc))
            return
        except Exception:
            status.update(label="Processing failed", state="error", expanded=True)
            st.error(
                "Could not index this document. Try a smaller file or retry later."
            )
            return
        s.active_doc = name
        s.upload_number += 1
        status.update(label="Document ready", state="complete")
    st.rerun()


def documents():
    st.title("Documents")
    s = st.session_state
    st.caption(
        f"Up to {MAX_DOCS} files per session, {MAX_MB} MiB each. PDFs up to 15 pages. English OCR."
    )
    if len(s.pipeline.collection_ids) < MAX_DOCS:
        with st.form(f"upload-{s.upload_number}", clear_on_submit=True):
            file = st.file_uploader(
                "Choose a document", type=list(MIME), max_upload_size=MAX_MB
            )
            consent = not AI or st.checkbox(
                "I agree to send the first three visual pages to OpenRouter for analysis. Remaining visual pages use local OCR only."
            )
            submit = st.form_submit_button("Process document", type="primary")
        if submit:
            if not consent:
                st.warning("Review the processing notice before uploading.")
            elif file is None:
                st.warning("Choose a document first.")
            elif file.name == SAMPLE.name:
                st.warning("This name is reserved for the sample. Rename the file.")
            else:
                process(file.name, file.type, file.getvalue())
        if SAMPLE.name not in s.pipeline.collection_ids and st.button(
            "Open sample agreement"
        ):
            data = SAMPLE.read_bytes()
            validate_file(SAMPLE.name, data)
            process(SAMPLE.name, "text/plain", data)
    else:
        st.info("Clear the session to process more documents.")
    if s.active_doc:
        name = s.active_doc
        summary = s.pipeline.indexed_documents[name]
        st.badge("Ready", color="green")
        st.text(name)
        st.caption(
            f"{summary['pages']} readable pages or sections · {summary['chunks']} indexed passages · "
            f"{summary['ocr']} with OCR · {summary['tables']} table sections"
        )
        if AI and summary["ocr"]:
            st.caption(
                f"{summary['visuals']} visual pages analyzed with Nemotron. Check visual interpretations against the original."
            )
            for receipt in summary.get("calls", []):
                st.text(
                    f"{receipt['provider']} · {receipt['requested']} · HTTP {receipt['http']} · {receipt['schema']} validated"
                )
        with st.container(horizontal=True):
            link("Ask a question", "Ask", "search", name, True)
            link("Extract fields", "Extract", "fact_check", name)
        with st.expander("Inspect source text"):
            for c in s.pipeline.all_chunks[name]:
                st.caption(f"Page {c.page_number + 1}")
                st.text(c.text)
