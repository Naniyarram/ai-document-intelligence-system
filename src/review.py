from datetime import datetime, timezone
import os
from uuid import uuid4
import json

from src.jobs import root, save, digest
from src.extraction.structured import validate


def history(scope, identity):
    path = root(scope) / "reviews" / digest(identity.encode())
    return sorted(
        (json.loads(p.read_text()) for p in path.glob("*.json")),
        key=lambda e: e["time"],
    )


def decide(scope, identity, record, edits, reviewer, decision):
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
    path = root(scope) / "reviews" / digest(identity.encode())
    path.mkdir(parents=True, exist_ok=True)
    save(path / (uuid4().hex + ".json"), event)
    return event
