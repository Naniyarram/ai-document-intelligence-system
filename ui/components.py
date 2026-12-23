from datetime import datetime, timezone

import streamlit as st

from src.providers import ProviderError, provider


def navigate(page, name=None):
    st.session_state.page = page
    if name:
        select(name)


def select(name):
    if name != st.session_state.active_doc:
        st.session_state.pipeline.reset_conversation()
        st.session_state.active_doc = name


def link(label, page, icon, name=None, primary=False):
    st.button(
        label,
        icon=f":material/{icon}:",
        key=f"open-{page}-{name}",
        type="primary" if primary else "secondary",
        on_click=navigate,
        args=(page, name),
    )


def timestamp(epoch):
    return datetime.fromtimestamp(epoch, timezone.utc).strftime(
        "%d %b %Y, %H:%M:%S UTC"
    )


def remote_enabled(vision=False):
    try:
        client = provider(vision)
    except ProviderError:
        return False
    return bool(client.enabled and client.key)


def pages(evidence):
    return ", ".join(str(n + 1) for n in sorted({e["page"] for e in evidence or []}))


def label(field):
    return field.replace("_", " ").capitalize().replace("Po reference", "PO reference")


def table(rows, **options):
    st.dataframe(rows, hide_index=True, width="stretch", placeholder="—", **options)


def raw_data(data, title="View JSON"):
    with st.expander(title):
        st.caption("Page numbers in the raw data start at zero.")
        st.json(data, expanded=False)
