from datetime import datetime, timezone
import os
from src.extraction.structured import validate


def history(scope, identity):
    import streamlit as st

    reviews = st.session_state.setdefault("demo_reviews", {})
    return reviews.setdefault((scope, identity), [])


def decide(scope, identity, record, edits, reviewer, decision):
    if len(reviewer) > 100 or any(len(value or "") > 1000 for value in edits.values()):
        raise ValueError("Please shorten the review.")
    events = history(scope, identity)
    if len(events) >= 10:
        raise ValueError("This sample allows ten reviews per session.")
    if not reviewer.strip() or decision not in {"approved", "rejected", "pending"}:
        raise ValueError("Reviewer and decision required")
    if set(edits) - set(record["fields"]):
        raise ValueError("Unknown field")
    values, issues = validate(record["kind"], {**record["fields"], **edits})
    required = os.getenv("REVIEW_REQUIRED_FIELDS", "identifier").split(",")
    missing = [
        k.strip() for k in required if k.strip() and values.get(k.strip()) is None
    ]
    if decision == "approved" and (
        issues or missing or not any(v is not None for v in values.values())
    ):
        raise ValueError(
            "Resolve validation errors and required fields before approval"
        )
    event = dict(
        time=datetime.now(timezone.utc).isoformat(),
        reviewer=reviewer.strip(),
        status=decision,
        original=record,
        corrected=values,
        issues=issues,
        missing=missing,
    )
    events.append(event)
    return event
