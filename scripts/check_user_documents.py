"""Synthetic document journeys. Live mode uses the configured Groq pair only."""

import argparse
import json
from pathlib import Path
import time

import pymupdf

from scripts.check_intelligence import catalog, chart, matches_amount, verify_calls
from scripts.upload_samples import examples
from src.generation.evidence import analyze_visual, answer, passages
from src.generation.model_pair import calls, InferenceError
from src.ingestion.guarded import InvalidUpload
from src.session_documents import Workspace, resources


def pdf_bytes(sections):
    with pymupdf.open() as pdf:
        for title, body in sections:
            page = pdf.new_page()
            page.insert_text((44, 55), title, fontsize=18)
            page.draw_line((44, 68), (545, 68))
            assert page.insert_textbox((44, 92, 545, 740), body, fontsize=12) >= 0
        return pdf.tobytes()


def illustrated_report():
    with pymupdf.open() as pdf:
        page = pdf.new_page()
        page.insert_text((48, 60), "Monthly ticket counts", fontsize=18)
        for x in (48, 200, 360):
            page.draw_line((x, 90), (x, 180))
        for i, line in enumerate([("Month", "Tickets"), ("April", "120"), ("May", "180")]):
            y = 90 + i * 30
            page.draw_line((48, y), (360, y))
            for x, cell in zip((55, 210), line):
                page.insert_text((x, y + 20), cell, fontsize=12)
        page.draw_line((48, 180), (360, 180))
        image, color = chart()
        page.insert_image((48, 240, 508, 540), stream=image)
        return pdf.tobytes(), color


def fixtures():
    report, color = illustrated_report()
    resume = pdf_bytes([
        ("River Stone | Data Engineer",
         "Experience\nHarbor Labs | Data Engineer | 2021 to 2024\n"
         "Designed pipelines for inventory planning. Reduced batch latency by 32%.\n"
         "Technical skills: Python, SQL, Apache Airflow, Docker and Azure."),
        ("Education and projects",
         "BSc Computer Science, Larch College, 2020.\n"
         "Built a search tool for a community archive using public data."),
    ])
    notes = pdf_bytes([("Personal field notes", "Pack binoculars for the marsh survey.\n"
                         "Meet the volunteers at Willow Bridge before sunrise.")])
    paper = pdf_bytes([
        ("Air quality study", "We tested whether a canopy reduced particle exposure."),
        ("Methods", "The team used paired sensors on parallel streets."),
        ("Results", "Tree cover was associated with lower afternoon readings."),
        ("Limitations", "Rainfall interrupted the final sampling week. Causality was not established."),
    ])
    return {
        "resume.pdf": resume,
        "notes.pdf": notes,
        "research.pdf": paper,
        "scan.pdf": dict(examples())["scan.pdf"],
        "dashboard.pdf": report,
        "plan.md": b"# Workshop\n\nThe workshop venue is Cedar Hall.",
    }, color


def allow_calls(count):
    # Avoid hitting the demo's own per-minute limit during a long synthetic run.
    while len([t for t in calls if time.monotonic() - t < 60]) + count > 12:
        time.sleep(1)


def verify_source(workspace, source):
    name = source.document
    assert source.document_id == workspace.collection_ids[name]
    chunk = workspace.all_chunks[name][source.chunk_index]
    assert source.page == chunk.page_number + 1
    from src.generation.evidence import complete_excerpt, normalize
    assert complete_excerpt(source.quote, normalize(chunk.text))


SUMMARY_CASE = ("resume.pdf", "Summarize the candidate's work experience and employer.", "Harbor Labs", 1)


STRUCTURED_QUESTION = "Provide the structured summary for the provided document?"


def column_resume():
    with pymupdf.open() as pdf:
        page = pdf.new_page()
        for x, lines in [
            (40, ["Education", "Northbridge College", "Computer Science", "Skills", "Python and SQL"]),
            (310, ["Experience", "Beacon Systems", "Platform Engineer", "Projects", "Built a transit search index."]),
        ]:
            for i, line in enumerate(lines):
                page.insert_text((x, 70 + i * 20), line, fontsize=12)
        return pdf.tobytes()


def structured_resume(pool, live=False):
    workspace = Workspace(pool)
    name = "profile.pdf"
    receipts = []
    try:
        workspace.upload(name, "application/pdf", column_resume())
        rows = passages(workspace, [name], STRUCTURED_QUESTION)
        assert all(row["page"] == 1 for row in rows)
        facts = ("Northbridge College", "Beacon Systems")
        for fact in facts:
            assert any(fact in row["text"] for row in rows)
        print("CHECK Two-column resume indexed and retrieved")
        if live:
            allow_calls(3)
            result = answer(workspace, [name], STRUCTURED_QUESTION, receipts)
            verify_calls(receipts, visual=False, summary=True)
            assert result.status == "supported" and len(result.answer.splitlines()) >= 2
            for source in result.sources:
                verify_source(workspace, source)
            for fact in facts:
                assert fact.casefold() in result.answer.casefold()
                assert any(source.page == 1 and fact in source.quote for source in result.sources)
            print("CHECK Structured summary, employer and education citations passed")
    finally:
        for receipt in receipts:
            print("CHECK", json.dumps(receipt))
        workspace.clear()
        pool.cleanup()
        assert not pool.pending and not pool.sessions


def journey(pool, live=False, *, summary_only=False, unsupported_only=False, dashboard_only=False,
            after_experience=False, last_batch_only=False, trace=None):
    files, color = fixtures()
    cases = [
        ("resume.pdf", "Which programming skills are listed?", "Python", 1),
        ("resume.pdf", "Where did the candidate study?", "Larch College", 2),
        SUMMARY_CASE,
        ("notes.pdf", "Where should the volunteers meet?", "Willow Bridge", 1),
        ("research.pdf", "What disrupted sampling in the final week?", "Rainfall", 4),
        ("plan.md", "Which venue is booked for the workshop?", "Cedar Hall", 2),
        ("scan.pdf", "What is the invoice total?", "84200", 2),
        ("dashboard.pdf", "What color is the tallest bar?", color, 1),
        ("dashboard.pdf", "How many tickets were recorded in May?", "180", 1),
    ]
    visual = {"scan.pdf", "dashboard.pdf"}
    batches = [["resume.pdf", "notes.pdf", "research.pdf"], ["plan.md", "scan.pdf", "dashboard.pdf"]]
    if last_batch_only:
        if not live or summary_only or unsupported_only or dashboard_only or after_experience:
            raise ValueError("Run the final upload batch separately.")
        batches = batches[1:]
    elif after_experience:
        if not live or summary_only or unsupported_only or dashboard_only:
            raise ValueError("Resume the live journey without any other filter.")
        cases = cases[cases.index(SUMMARY_CASE) + 1:]
    elif dashboard_only:
        if not live:
            raise ValueError("Dashboard validation requires vision.")
        batches = [["dashboard.pdf"]]
    elif unsupported_only:
        if not live or summary_only:
            raise ValueError("The unsupported question needs its own live check.")
        cases = []
        batches = batches[:1]
    elif summary_only:
        cases = [SUMMARY_CASE]
        batches = batches[:1]
    for batch in batches:
        active, other = Workspace(pool), Workspace(pool)
        receipts = []
        try:
            for name in batch:
                if name in visual and not live:
                    continue
                if live:
                    allow_calls(1)
                metadata = active.upload(name, "application/octet-stream", files[name],
                                         vision=lambda p: analyze_visual(p, receipts))
                if name in visual:
                    assert metadata["visuals"] == 1
                assert metadata["chunks"] > 0
            assert len(set(active.collection_ids.values())) == len(active.collection_ids)
            try:
                passages(other, [batch[0]], "Summarize.")
            except InvalidUpload:
                pass
            else:
                raise AssertionError("Cross-session retrieval was accepted")
            if "resume.pdf" in batch:
                joined = passages(active, batch[:2], "What skills and meeting place are mentioned?")
                assert {r["document_id"] for r in joined} == {active.collection_ids[n] for n in batch[:2]}
            for name, question, expected, page in cases:
                if name not in active.collection_ids:
                    continue
                summary = (name, question, expected, page) == SUMMARY_CASE
                if summary:
                    print("CHECK Starting work experience summary")
                def contains(text):
                    if expected.isdecimal():
                        return matches_amount(text, expected)
                    return expected.casefold() in text.casefold()
                rows = passages(active, [name], question)
                assert any(r["page"] == page and contains(r["text"]) for r in rows), name
                if live:
                    allow_calls(3)
                    start = len(receipts)
                    result = answer(active, [name], question, receipts)
                    verify_calls(receipts[start:], visual=False, indexed_visual=name in visual,
                                 focused=name not in visual)
                    if result.status != "supported":
                        raise InferenceError(f"{name} returned insufficient evidence.")
                    if not contains(result.answer):
                        raise InferenceError(f"{name} answer missing the requested fact.")
                    for source in result.sources:
                        verify_source(active, source)
                    if not any(s.document == name and s.page == page and contains(s.quote)
                               for s in result.sources):
                        raise InferenceError(f"{name} missing a matching citation on page {page}.")
                    if summary:
                        print("CHECK Work experience summary and employer citation passed on page 1")
                print("CHECK", name, "page", page, "answer and citations" if live else "retrieval")
            if live and not summary_only and "resume.pdf" in batch:
                print("CHECK Starting unsupported question on synthetic resume.pdf")
                allow_calls(3)
                start = len(receipts)

                def capture(rows, draft, payload, checks):
                    # Opt-in QA report for this synthetic fixture only, including rejected proposals.
                    if trace is not None:
                        evidence = [
                            dict(row, passage=i, original=active.all_chunks["resume.pdf"][row["chunk_index"]].text)
                            for i, row in enumerate(rows, 1)
                        ]
                        trace(dict(case="unsupported", retrieved=evidence, draft=draft,
                                   review=payload, verdict=checks))

                try:
                    result = answer(active, ["resume.pdf"], "What is the candidate's blood type?",
                                    receipts, on_review=capture)
                finally:
                    for receipt in receipts[start:]:
                        receipt["case"] = "unsupported"
                verify_calls(receipts[start:], visual=False)
                if result.status != "insufficient" or result.sources or result.values:
                    raise InferenceError("The unsupported question must be withheld without citations or values.")
                review = receipts[-1]
                if (review.get("proposal_status") != "insufficient" or
                        review.get("review") != dict(grounded=True, addresses_question=True, covers_documents=True)):
                    raise InferenceError("Missing independent approval of the abstention.")
                print("CHECK unsupported question withheld")
        finally:
            for receipt in receipts:
                print("CHECK", json.dumps(receipt))
            active.clear()
            other.clear()
            pool.cleanup()
            assert not pool.pending and not pool.sessions
            if pool.encoder is not None:
                assert not pool.encoder.get_collection_names()
    print("CHECK Session cleanup passed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--live", action="store_true")
    mode.add_argument("--samples", type=Path)
    args = parser.parse_args()
    if args.samples:
        args.samples.mkdir(parents=True, exist_ok=False)
        for name, data in fixtures()[0].items():
            (args.samples / name).write_bytes(data)
    else:
        if not __debug__:
            raise SystemExit("Enable Python assertions.")
        try:
            if args.live:
                catalog()
            structured_resume(resources, args.live)
            journey(resources, args.live)
        except (InferenceError, InvalidUpload) as exc:
            raise SystemExit(str(exc)) from None
