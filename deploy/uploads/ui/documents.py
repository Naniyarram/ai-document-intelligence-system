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
    st.caption("Use non-sensitive documents. Search and OCR run locally. Keep this tab open. Reloading starts a new session.")
    if AI:
        st.caption("Groq processes images with Qwen and answers questions with GPT-OSS.")


def process(files, consent):
    """Keep each successful upload even if a later file in the batch fails."""
    s = st.session_state
    if len(files) > MAX_DOCS - len(s.pipeline.collection_ids):
        st.warning("Too many files for the remaining slots. Remove some or clear the session.")
        return
    if time.monotonic() - s.get("last_upload", -10) < 2:
        st.warning("Please wait a moment before submitting another batch.")
        return
    s.last_upload = time.monotonic()
    failures = []
    added = []
    for position, (name, mime, data) in enumerate(files, 1):
        with st.status(f"Processing document {position} of {len(files)}", expanded=True) as status:
            try:
                if AI:
                    from src.generation.evidence import analyze_visual
                    from src.generation.model_pair import InferenceError

                    receipts = []

                    def analyze(page):
                        if not consent:
                            raise InvalidUpload(
                                "Visual pages detected. Confirm Groq image processing and submit again."
                            )
                        analyze_visual(page, receipts)

                    try:
                        summary = s.pipeline.upload(name, mime, data, status.write, vision=analyze)
                    except InferenceError as exc:
                        failures.append((position, f"Vision verification failed. {exc}"))
                        status.update(label="Vision verification failed", state="error")
                        continue
                    summary["calls"] = receipts
                else:
                    s.pipeline.upload(name, mime, data, status.write)
            except InvalidUpload as exc:
                failures.append((position, str(exc)))
                status.update(label="Document rejected", state="error")
                continue
            except Exception:
                failures.append((position, "Indexing failed. Retry with a smaller file or clear the session."))
                status.update(label="Processing failed", state="error")
                continue
            added.append(name)
            status.update(label="Document ready", state="complete")
    if added:
        s.active_doc = added[-1]
        s.upload_number += 1
        s.upload_errors = failures
        st.rerun()
    for position, reason in failures:
        st.error(reason if len(files) == 1 else f"File {position}: {reason}")


def documents():
    st.title("Documents")
    s = st.session_state
    st.caption(
        f"Up to {MAX_DOCS} files per session, {MAX_MB} MiB each. PDFs up to 15 pages. English OCR."
    )
    for position, reason in s.pop("upload_errors", []):
        st.error(f"File {position}: {reason} Other successful uploads are still available.")
    if len(s.pipeline.collection_ids) < MAX_DOCS:
        remaining = MAX_DOCS - len(s.pipeline.collection_ids)
        st.caption(f"{remaining} slots available. Use distinct names. Select files together or add them individually.")
        with st.form(f"upload-{s.upload_number}", clear_on_submit=False):
            files = st.file_uploader(
                "Choose documents", type=list(MIME), max_upload_size=MAX_MB,
                accept_multiple_files=True
            )
            consent = not AI or st.checkbox(
                "I agree to send visual pages to Groq for analysis. Upload up to three visual pages per document."
            )
            submit = st.form_submit_button("Process document", type="primary")
        if submit:
            if not files:
                st.warning("Choose a document first.")
            elif any(f.name == SAMPLE.name for f in files):
                st.warning("One filename is reserved for the sample. Rename that file and try again.")
            elif len(files) > remaining:
                st.warning(f"Select at most {remaining} more files or clear the session.")
            else:
                process([(f.name, f.type, f.getvalue()) for f in files], consent)
        if SAMPLE.name not in s.pipeline.collection_ids and st.button(
            "Open sample agreement"
        ):
            data = SAMPLE.read_bytes()
            validate_file(SAMPLE.name, data)
            process([(SAMPLE.name, "text/plain", data)], False)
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
                f"{summary['visuals']} visual pages analyzed with Qwen 3.8 27B. Check visual interpretations against the original."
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
