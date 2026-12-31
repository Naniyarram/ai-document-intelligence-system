"""Offline PDF acceptance checks. All example content is fictional."""
import os

import pymupdf

from scripts.check_user_documents import illustrated_report, pdf_bytes
from scripts.upload_samples import examples
from src.extraction.structured import extract
from src.generation.evidence import Citation, cited_source, normalize, passages
from src.session_documents import Workspace, resources


def ledger():
    with pymupdf.open() as doc:
        page = doc.new_page()
        page.insert_text((40, 40), "Statement and settlement")
        for y, title, prefix in [(80, "Deposit", "IN"), (435, "Withdrawal", "OUT")]:
            for x in (40, 155, 295, 430, 555):
                page.draw_line((x, y), (x, y + 300))
            for i in range(13):
                page.draw_line((40, y + i * 25), (555, y + i * 25))
            for i in range(12):
                row = (["Reference", title, "Branch", "Status"] if not i else
                       [f"{prefix}-{100+i}", f"{i * (2 if prefix == 'IN' else 3)}.00",
                        "North" if i % 2 else "South", "Settled"])
                for x, label in zip((45, 160, 300, 435), row):
                    page.insert_text((x, y + i * 25 + 16), label)
        return doc.tobytes()


def diagram():
    with pymupdf.open() as doc:
        page = doc.new_page()
        page.insert_text((40, 60), "Process map")
        for x, label in [(40, "Intake"), (220, "Inspection"), (400, "Dispatch")]:
            page.draw_rect((x, 90, x + 120, 150), fill=(.9, .9, .9))
            page.insert_text((x + 10, 125), label)
            if x < 400:
                page.draw_line((x + 120, 120), (x + 180, 120))
        return doc.tobytes()


def cases():
    yield "statement", ledger(), "Find the withdrawal entry OUT-111", "OUT-111 | 33.00", 1
    yield "receipt", pdf_bytes([("Payment receipt", "Paid by card\nGrand Total INR 216.50")]), (
        "What is the grand total?"), "INR 216.50", 1
    yield "agreement", pdf_bytes([("Scope", "Consulting services"), ("Termination",
        "Either party may terminate with 45 days of written notice.")]), (
        "How much notice is required for termination?"), "45 days", 2
    yield "order", pdf_bytes([("Purchase order", "PO Number: PO-684\nQuantity: 12\nUnit Price: 15.00\n"
                               "Tax: 20.00\nTotal: 200.00")]), "What is the PO number?", "PO-684", 1
    yield "report", pdf_bytes([(f"Region {i}", "Orders were checked by the regional office. " * 22
        + f"\nInspection code: ZONE-{i}X") for i in range(6)]), "Find ZONE-4X", "ZONE-4X", 5
    yield "scan", dict(examples())["scan.pdf"], "What is the invoice total?", "84200.00", 2
    yield "dashboard", illustrated_report()[0], "How many tickets in May?", "May | 180", 1
    yield "diagram", diagram(), "Which process map includes inspection?", "Inspection", 1
    yield "form", pdf_bytes([("Intake form", "Department: Field operations\nContact: \n"
                              "Authorization code: ORCHID-46")]), "What is the authorization code?", "ORCHID-46", 1


def evaluate(pool=resources):
    if os.getenv("SESSION_AI") == "1" or not __debug__:
        raise RuntimeError("Run in an isolated offline test process with assertions enabled.")
    count = 0
    for case, data, question, target, page in cases():
        w = Workspace(pool)
        name = case + ".pdf"
        try:
            stats = w.upload(name, "application/pdf", data)
            chunks = w.all_chunks[name]
            assert len(chunks) == stats["chunks"] > 0
            rows = passages(w, [name], question)
            matches = [i for i, row in enumerate(rows, 1)
                       if target in normalize(row["text"]) and row["page"] == page]
            assert matches, f"{case}: required passage missing"
            source = cited_source(Citation(passage=matches[0], quote=target), rows)
            assert source.document_id == w.collection_ids[name] and source.page == page
            assert target in normalize(chunks[source.chunk_index].text)
            if case in {"receipt", "order"}:
                record = extract(case, chunks)
                assert not record["issues"] and record["fields"]["total"] == (
                    "216.50" if case == "receipt" else "200.00")
            print(case, "passages", len(chunks), "first matching context position", matches[0])
            count += 1
        finally:
            w.clear()
            assert not pool.sessions and not pool.pending and not pool.encoder.get_collection_names()
    print("Verified PDF cases", count)


if __name__ == "__main__":
    evaluate()
