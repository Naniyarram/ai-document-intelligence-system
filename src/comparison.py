from datetime import date
from decimal import Decimal

from src.ingestion.guarded import check
from src.retrieval.hybrid_retriever import HybridRetriever


def normalize(key, value):
    if key in {"quantity", "total", "unit_price", "tax"}:
        return Decimal(value)
    return " ".join(str(value).casefold().split())


def compare(records):
    findings = []
    seen = {}
    for name, record in records.items():
        ref = record["fields"].get("identifier")
        if ref:
            key = record["kind"], normalize("identifier", ref)
            if key in seen:
                findings.append(
                    {
                        "type": "duplicate",
                        "field": "identifier",
                        "files": [seen[key], name],
                        "sources": [
                            records[n]["evidence"].get("identifier")
                            for n in [seen[key], name]
                        ],
                    }
                )
            seen[key] = name
        for issue in record["issues"]:
            findings.append(
                {
                    "type": "validation",
                    "file": name,
                    "issue": issue,
                    "sources": record["evidence"],
                }
            )
    for key in (
        "vendor",
        "po_reference",
        "item",
        "quantity",
        "currency",
        "unit_price",
        "total",
        "issued",
        "payment_terms",
    ):
        values, sources, dates = {}, {}, {}
        for name, record in records.items():
            field = (
                "identifier"
                if key == "po_reference" and record["kind"] == "order"
                else key
            )
            if field not in record["fields"]:
                continue
            value = record["fields"][field]
            values[name] = value
            sources[name] = record["evidence"].get(field, [])
            if key == "issued" and value:
                dates[record["kind"]] = date.fromisoformat(value)
        if len(values) < 2:
            continue
        detail = dict(field=key, values=values, sources=sources)
        if None in values.values():
            findings.append(dict(type="missing", **detail))
        if key == "issued":
            if "order" in dates and any(d < dates["order"] for d in dates.values()):
                findings.append(dict(type="date_sequence", **detail))
        elif len({normalize(key, v) for v in values.values() if v is not None}) > 1:
            findings.append(dict(type="discrepancy", **detail))
    return findings


def search(pipe, names, question, *, reranker=None, top_k=2):
    evidence = []
    for name in names:
        options = {"reranker": reranker} if reranker is not None else {}
        retriever = HybridRetriever(pipe.embedder, pipe.all_chunks[name], **options)
        hits = retriever.retrieve(
            question,
            pipe.collection_ids.get(name, name),
            top_k=top_k,
            **({"fusion": "rrf"} if reranker is not None else {}),
        )
        if reranker is not None:
            check(hits and all("reranker_score" in h for h in hits),
                  "No verified search results for one selected document. Check its extracted text.")
        for hit in hits:
            # A display label belongs to this request, never to the indexed hit.
            meta = dict(hit["metadata"])
            if reranker is not None:
                uid = pipe.collection_ids[name]
                check(meta.get("source_file") == uid and meta.get("document_id", uid) == uid,
                      "Search returned evidence outside the selected document.")
                meta["document_id"] = uid
            meta["source_file"] = name
            evidence.append(dict(hit, metadata=meta))
    return evidence
