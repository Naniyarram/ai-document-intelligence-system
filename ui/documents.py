import os
from pathlib import Path

import streamlit as st

from config import Config
from src import jobs
from ui.components import link, remote_enabled, select, table, timestamp

SAMPLE = Path(__file__).resolve().parents[1] / "data/sample_consulting_agreement.txt"


def attach(pipe, job):
    name, uid = job["filename"], job["id"]
    if pipe.collection_ids.get(name) != uid:
        chunks = pipe.all_chunks.pop(uid, None) or pipe._rebuild_chunks_from_chroma(uid)
        pipe.indexed_documents.pop(uid, None)
        if not chunks:
            return False
        for chunk in chunks:
            chunk.source_file = name
            chunk.metadata["source_file"] = name
        pipe.collection_ids[name] = uid
        pipe.all_chunks[name] = chunks
        pipe.indexed_documents[name] = job["summary"]
        st.session_state.records.pop(name, None)
        pipe.reset_conversation()
    select(name)
    return True


def refresh(pipe):
    state = st.session_state
    if not state.pending:
        return
    versions = jobs.versions(state.workspace)
    latest = {j["filename"]: j for j in versions if j["state"] == "completed"}
    for job in versions:
        if job["id"] not in state.pending:
            continue
        if job["state"] == "completed":
            # A slower worker can finish an older revision after the latest one.
            if not attach(pipe, latest[job["filename"]]):
                st.warning(
                    "Processing finished but the index could not be opened. Refresh to retry."
                )
                continue
        elif job["state"] == "failed":
            st.error(
                "Processing failed. Check that the file contains readable text or a clear scan."
            )
        else:
            continue
        state.pending.remove(job["id"])


def process(pipe, name, data):
    scope = st.session_state.workspace
    if os.getenv("REDIS_URL"):
        return jobs.submit(scope, name, data)
    job, created = jobs.register(scope, name, data)
    if not created:
        return job
    progress = st.progress(0, text="Opening document")

    def update(step, percent):
        progress.progress(
            percent, text="Reading images and scans" if percent == 30 else step
        )

    pipe.progress_callback = update
    try:
        return jobs.process(jobs.root(scope), job, pipe)
    except Exception:
        jobs.save(jobs.root(scope) / (job["id"] + ".json"), dict(job, state="failed"))
        raise
    finally:
        pipe.progress_callback = lambda *_: None
        progress.empty()


def submit(pipe, name, data):
    try:
        jobs.validate_file(name, data)
    except ValueError:
        st.error(
            "Check the file size and format. Empty files and files with the wrong extension cannot be processed."
        )
        return
    state = st.session_state
    try:
        known_ids = {
            j["id"] for j in jobs.versions(state.workspace) if j["state"] == "completed"
        }
        job = process(pipe, name, data)
    except Exception:
        st.error(
            "Processing failed. Check file readability and retry. If this continues, check storage and worker availability."
        )
        return
    if job["id"] not in state.pending:
        state.pending.append(job["id"])
    if job["id"] in known_ids:
        state.duplicate = True
    state.upload_number += 1
    st.rerun()


def remove(pipe, name):
    # Keep stored versions and reviews available for a later re-upload.
    pipe.indexed_documents.pop(name, None)
    pipe.collection_ids.pop(name, None)
    pipe.all_chunks.pop(name, None)
    st.session_state.records.pop(name, None)
    select(next(iter(pipe.indexed_documents), None))


def documents(pipe):
    state = st.session_state
    st.title("Documents")
    st.write(
        "Find answers with sources, extract business terms and check related documents for discrepancies."
    )
    if remote_enabled() or remote_enabled(True):
        st.warning(
            "External inference is enabled. Only upload files approved for processing by the configured providers."
        )
    if state.pop("duplicate", False):
        st.info(
            "This file is already indexed. The latest completed revision is selected."
        )
    versions = jobs.versions(state.workspace)
    if state.pending:
        st.subheader("Processing")
        for job in versions:
            if job["id"] in state.pending:
                st.text(f"{job['filename']} · {job['state'].capitalize()}")
        st.button("Refresh processing status", icon=":material/refresh:")
    name = state.active_doc
    if name:
        with st.container(border=True):
            summary = pipe.indexed_documents[name]
            revisions = [
                j
                for j in versions
                if j["filename"] == name and j["state"] == "completed"
            ]
            revision = next(
                i
                for i, j in enumerate(revisions, 1)
                if j["id"] == pipe.collection_ids[name]
            )
            if summary["indexed_chunks"] != summary["total_chunks"]:
                st.warning(
                    "Only part of this document was indexed. Search results may be incomplete."
                )
            else:
                st.badge(
                    f"Ready · v{revision}",
                    color="green",
                    icon=":material/check_circle:",
                )
            st.text(name)
            st.caption(
                f"{summary['total_pages']} pages · {summary['indexed_chunks']} indexed passages · {summary['processing_time_sec']} s to process"
            )
            with st.container(horizontal=True):
                link("Ask a question", "Ask", "search", name, True)
                link("Extract fields", "Extract", "fact_check", name)
                link("View history", "History", "history", name)
            with st.expander("Processing details"):
                st.caption("Text blocks, sheets and slides use logical page numbers.")
                table(
                    [
                        {
                            "Pages": summary["total_pages"],
                            "With visuals": summary["visual_pages"],
                            "Tables": summary["table_pages"],
                            "Passages": summary["total_chunks"],
                            "Indexed": summary["indexed_chunks"],
                        }
                    ]
                )
                st.button(
                    "Remove from session",
                    on_click=remove,
                    args=(pipe, name),
                    help="Keeps the stored file, versions and reviews.",
                )
    with st.container(border=True):
        st.subheader("Add a document")
        with st.popover("Supported formats", icon=":material/info:", type="tertiary"):
            st.write(", ".join(ext.upper() for ext in Config.SUPPORTED_FORMATS))
            st.caption(f"Maximum size · {Config.MAX_UPLOAD_MB} MB per file")
        uploaded = st.file_uploader(
            "Choose a document",
            type=Config.SUPPORTED_FORMATS,
            max_upload_size=Config.MAX_UPLOAD_MB,
            key=f"upload-{state.upload_number}",
            label_visibility="collapsed",
        )
        if uploaded:
            if st.button(
                "Process document", type="primary", icon=":material/upload_file:"
            ):
                with st.spinner("Submitting document…"):
                    submit(pipe, uploaded.name, uploaded.getvalue())
        else:
            st.caption("Upload a revision with the same filename to track changes.")
    if name and SAMPLE.name not in pipe.collection_ids and not state.pending:
        if st.button("Open sample agreement", icon=":material/description:"):
            submit(pipe, SAMPLE.name, SAMPLE.read_bytes())
    if not name and not state.pending:
        with st.container(border=True):
            st.subheader("Try a consulting agreement")
            st.write(
                "Use the included sample to find the fixed fee, inspect payment milestones and review the extracted contract terms."
            )
            if st.button(
                "Open sample agreement", icon=":material/description:", type="primary"
            ):
                with st.spinner("Opening sample agreement…"):
                    submit(pipe, SAMPLE.name, SAMPLE.read_bytes())
    if versions:
        st.subheader("Processing activity")
        table(
            [
                {
                    "Document": j["filename"],
                    "Status": j["state"].capitalize(),
                    "Uploaded": timestamp(j["created"]),
                    "Pages": j.get("summary", {}).get("total_pages"),
                }
                for j in reversed(versions)
            ]
        )
