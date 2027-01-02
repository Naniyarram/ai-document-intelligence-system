"""Run in the intelligence container. Network tests require an explicit --live flag."""

import argparse
import json
import os
import re
from pathlib import Path

from scripts.upload_samples import examples
from src.verification.claims import Comparison
from src.generation.evidence import answer, passages, analyze_visual, numbers
from src.generation.model_pair import (
    GROQ,
    GROQ_VISION,
    InferenceError,
    client_for,
    GROQ_URL,
)
from src.session_documents import Workspace, resources
from src.ingestion.guarded import InvalidUpload, parse


def catalog():
    import httpx

    key = client_for(GROQ).key
    if not key:
        raise InferenceError("Missing Groq key.")
    try:
        response = httpx.get(
            GROQ_URL + "/models", headers={"Authorization": "Bearer " + key}, timeout=20
        )
        if response.status_code != 200:
            raise InferenceError(f"Groq catalog HTTP {response.status_code}")
        active = {m["id"] for m in response.json()["data"] if m.get("active", True)}
    except (httpx.HTTPError, ValueError, KeyError, TypeError, AttributeError):
        raise InferenceError("Cannot read the Groq model catalog.") from None
    for model in [GROQ, GROQ_VISION]:
        if model not in active:
            raise InferenceError(f"Groq catalog missing {model}. No inference requested.")
        print("CHECK Listed by Groq", model)


def chart():
    import secrets
    import pymupdf

    colors = {"red": (1, 0, 0), "blue": (0, 0, 1), "green": (0, 0.65, 0)}
    left, right = secrets.SystemRandom().sample(list(colors), 2)
    with pymupdf.open() as doc:
        page = doc.new_page(width=460, height=300)
        page.insert_text((125, 35), "Sales by region", fontsize=24)
        for x, top, region, name in [(75, 170, "East", left), (275, 60, "West", right)]:
            page.draw_rect((x, top, x + 100, 245), color=None, fill=colors[name])
            page.insert_text((x + 18, 275), region, fontsize=23)
        return page.get_pixmap(matrix=pymupdf.Matrix(2, 2)).tobytes("png"), right


def verify_calls(receipts, *, visual, summary=False, indexed_visual=False, focused=False):
    """Only an explicitly rejected first draft can precede a fresh draft."""
    offset = int(visual)
    expected = ["Visual"] if visual else []
    rejected = [i for i, r in enumerate(receipts) if r.get("grounded") is False]
    if rejected:
        assert not summary and rejected == [offset]
        expected.append("Draft")
    review = "VisualReview" if visual or indexed_visual else "AnswerReview" if focused else "Verdict"
    expected.extend(["OverviewDraft", "SummaryReview"] if summary else ["Draft", review])
    assert [r["schema"] for r in receipts] == expected
    assert receipts[-2].get("numeric_check") == "passed"
    for r in receipts:
        model = GROQ_VISION if r["schema"] == "Visual" else GROQ
        assert r["requested"] == r["returned"] == model
        assert r["http"] == 200 and r["provider"] == "groq"
        if not r["validated"]:
            assert r["schema"] == "Draft" and r.get("grounded") is False and r.get("reason")
    assert receipts[-2]["validated"] and receipts[-1]["validated"]
    if summary or visual or indexed_visual or focused:
        assert receipts[-1]["review"] == dict(grounded=True, addresses_question=True, covers_documents=True)
        assert receipts[-1]["proposal_status"] == "supported"
        assert set(receipts[-1]["decisions"]) == {"supported"}


def matches_amount(text, expected):
    """Check a whole, positive fixture amount. A final period is sentence punctuation."""
    digits = str(int(expected))
    grouped = format(int(expected), ",")
    pattern = rf"(?<![\w.,+−$-])\$?(?:{digits}|{grouped})(?:\.00)?(?![\w%]|[.,]\d)"
    return bool(re.search(pattern, text))


def verify_visual_answer(result, filename, page_number, matches):
    answer_matches = matches(result.answer)
    source_matches = any(
        s.document == filename and s.visual and s.page == page_number and matches(s.quote)
        for s in result.sources
    )
    print(f"CHECK {filename} status={result.status} answer_match={answer_matches} "
          f"page_{page_number}_citation_match={source_matches}")
    if result.status != "supported":
        raise InferenceError(f"{filename} returned insufficient evidence.")
    if not answer_matches:
        raise InferenceError(f"{filename} answer missing the expected value or wrong format.")
    if not source_matches:
        raise InferenceError(f"{filename} lacks a matching visual citation on page {page_number}.")


def verify_scan_and_chart(workspace, fixtures, receipts, *, chart_only=False, scan_only=False):
    cases = []
    if not chart_only:
        cases.append(("scan.pdf", "application/pdf", fixtures["scan.pdf"], 2, "84200",
                      "What is the invoice total? Give the exact amount."))
    if not scan_only:
        png, color = chart()
        cases.append(
            ("chart.png", "image/png", png, 1, color,
             "What color is the tallest bar? Cite the visual evidence.")
        )
    for filename, mime, data, page_number, wanted, question in cases:
        start = len(receipts)

        def visual(page):
            assert page["page_number"] + 1 == page_number
            if filename == "scan.pdf":
                assert matches_amount(page["text"], wanted)
            else:
                assert wanted not in page["text"].lower()
            analyze_visual(page, receipts)
            _, marker, interpretation = page["text"].partition(
                "Visual interpretation (verify against original):"
            )
            assert marker and matches(interpretation), "Visual evidence missing"

        def matches(text):
            if filename == "scan.pdf":
                return matches_amount(text, wanted)
            return bool(re.search(r"\b" + re.escape(wanted) + r"\b", text.lower()))

        print("CHECK Starting", filename)
        info = workspace.upload(filename, mime, data, vision=visual)
        assert info["visuals"] == 1
        result = answer(workspace, [filename], question, receipts)
        verify_calls(receipts[start:], visual=True)
        verify_visual_answer(result, filename, page_number, matches)
        print("CHECK Visual retrieval, answer and citation passed", filename, "page", page_number)


def verify_comparison(result, receipts):
    if result.status != "supported":
        raise InferenceError("The comparison did not return a supported answer.")
    expected = {"invoice.pdf": "84200.00", "other.txt": "53219.00"}
    for name, total in expected.items():
        if total not in numbers(result.answer):
            raise InferenceError("The comparison omitted an exact invoice total.")
        if not any(
            s.document == name and s.page == 1 and total in numbers(s.quote)
            for s in result.sources
        ):
            raise InferenceError("Invoice total lacks its original document and page.")
    if isinstance(result, Comparison):
        assert result.verification.method == "decimal" and "A > B" in result.answer
        assert len(receipts) == 1
        receipt = receipts[0]
        assert receipt["provider"] == "groq" and receipt["requested"] == receipt["returned"] == GROQ
        assert receipt["http"] == 200 and receipt["finish"] == "stop" and receipt["validated"]
        assert receipt["schema"] == "EvidenceSelection" and receipt["numeric_check"] == "passed"
    else:
        verify_calls(receipts, visual=False)
    print("CHECK Both exact totals matched their own source on page 1.")
    print("CHECK Cross-document invoice comparison passed.")


def run(live=False, comparison_only=False, *, chart_only=False, scan_only=False, trace=None):
    if scan_only and (not live or comparison_only or chart_only):
        raise ValueError("Scan-only validation requires live inference and no other filter")
    if chart_only and (not live or comparison_only):
        raise ValueError("Chart validation requires live inference without comparison_only")
    if comparison_only and not live:
        raise ValueError("Comparison requires live inference")
    if live and not comparison_only:
        catalog()
    a, b = Workspace(), Workspace()
    receipts = []
    fixtures = {} if chart_only else dict(examples())
    if not live:
        # Exercise actual raster decoding and OCR in isolation. No fabricated VLM output.
        from streamlit.testing.v1 import AppTest

        page = parse(
            "scan.pdf", "application/pdf", fixtures["scan.pdf"], previews=True
        )[1]
        assert page["image_bytes"].startswith(b"\xff\xd8") and "84200" in page["text"]
        app = AppTest.from_file("/app/app.py", default_timeout=120).run()
        assert app.file_uploader and not app.exception
        print("Streamlit loaded. Scanned invoice rendered and OCR matched.")
    try:
        if live and not comparison_only:
            verify_scan_and_chart(a, fixtures, receipts, chart_only=chart_only, scan_only=scan_only)
            if chart_only or scan_only:
                return
            a.clear()
            a = Workspace()
        a.upload("invoice.pdf", "application/pdf", fixtures["pdf"])
        a.upload("other.txt", "text/plain", b"Invoice number: ABC-121\nTotal: 53219.00")
        b.upload("invoice.pdf", "application/pdf", fixtures["pdf"])
        names = ["invoice.pdf", "other.txt"]
        q = "Compare both invoice totals. Give both exact amounts."

        def check_rows(rows):
            for name, amount in zip(names, ("84200.00", "53219.00")):
                assert any(r["document"] == name and r["document_id"] == a.collection_ids[name]
                           and r["page"] == 1 and amount in numbers(r["text"]) for r in rows)

        assert not set(a.collection_ids.values()).intersection(
            b.collection_ids.values()
        )
        try:
            passages(b, names, q)
        except InvalidUpload:
            pass
        else:
            raise AssertionError("Cross-session access")
        if live:
            print("CHECK Starting cross-document invoice comparison")
            start = len(receipts)
            try:
                result = answer(a, names, q, receipts)
                assert isinstance(result, Comparison)
                for source in result.sources:
                    assert source.document_id == a.collection_ids[source.document]
                    chunk = a.all_chunks[source.document][source.chunk_index]
                    assert source.page == chunk.page_number + 1
                    assert source.quote in " ".join(chunk.text.split())
                if trace is not None:
                    trace(result.model_dump())
            finally:
                for receipt in receipts[start:]:
                    receipt["case"] = "comparison"
            verify_comparison(result, receipts[start:])
        else:
            check_rows(passages(a, names, q))
            assert not client_for(GROQ).key and not client_for(GROQ_VISION).key
            try:
                answer(a, names, q, receipts)
            except InferenceError as exc:
                assert "missing credential" in str(exc)
            else:
                raise AssertionError("A missing key must stop generation")
            print("Missing credentials stopped generation. No live inference tested.")
        print("Hybrid retrieval and reranking across two documents passed. Foreign name denied.")
    finally:
        for receipt in receipts:
            print('CHECK', json.dumps(receipt))
        a.clear()
        b.clear()
        resources.cleanup()
        if resources.encoder is not None:
            assert not resources.pending and not resources.encoder.get_collection_names()
        print("CHECK Session cleanup passed.")
    for key in ("memory.peak", "memory.events", "cpu.max"):
        path = Path("/sys/fs/cgroup", key)
        if path.exists():
            print("CHECK", key, path.read_text().strip().replace("\n", " "))


if __name__ == "__main__":
    flags = argparse.ArgumentParser()
    flags.add_argument("--live", action="store_true")
    selection = flags.add_mutually_exclusive_group()
    selection.add_argument("--scan-only", action="store_true", help="Use with --live for the scanned invoice.")
    selection.add_argument("--chart-only", action="store_true", help="Use with --live for just the chart.")
    args = flags.parse_args()
    if (args.scan_only or args.chart_only) and not args.live:
        flags.error("Selecting one fixture requires --live")
    if os.getenv("SESSION_AI") != "1":
        raise SystemExit("Use the intelligence image")
    try:
        run(args.live, chart_only=args.chart_only, scan_only=args.scan_only)
    except InferenceError as exc:
        raise SystemExit(str(exc)) from None
