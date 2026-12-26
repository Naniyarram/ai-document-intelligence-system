"""Run in the intelligence container. Network tests require an explicit --live flag."""

import argparse
import json
import os
from pathlib import Path

from scripts.upload_samples import examples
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


def verify_calls(receipts, *, visual):
    """Only an explicitly rejected first draft can precede a fresh draft."""
    offset = int(visual)
    expected = ["Visual"] if visual else []
    rejected = [i for i, r in enumerate(receipts) if r.get("grounded") is False]
    if rejected:
        assert rejected == [offset]
        expected.append("Draft")
    expected.extend(["Draft", "Verdict"])
    assert [r["schema"] for r in receipts] == expected
    assert receipts[-2].get("numeric_check") == "passed"
    for r in receipts:
        model = GROQ_VISION if r["schema"] == "Visual" else GROQ
        assert r["requested"] == r["returned"] == model
        assert r["validated"] and r["http"] == 200 and r["provider"] == "groq"


def verify_scan_and_chart(workspace, fixtures, receipts, *, chart_only=False):
    import re

    png, color = chart()
    cases = []
    if not chart_only:
        cases.append(("scan.pdf", "application/pdf", fixtures["scan.pdf"], 2, "84200",
                      "What is the invoice total? Give the exact amount."))
    cases.append(
        ("chart.png", "image/png", png, 1, color,
         "What color is the tallest bar? Cite the visual evidence.")
    )
    for filename, mime, data, page_number, wanted, question in cases:
        start = len(receipts)

        def visual(page):
            assert page["page_number"] + 1 == page_number
            if filename == "scan.pdf":
                assert "84200" in page["text"].replace(",", "")
            else:
                assert wanted not in page["text"].lower()
            analyze_visual(page, receipts)
            _, marker, interpretation = page["text"].partition(
                "Visual interpretation (verify against original):"
            )
            assert marker and matches(interpretation), "Visual evidence missing"

        def matches(text):
            cleaned = text.lower().replace(",", "")
            if filename == "scan.pdf":
                return bool(re.search(r"(?<![\d.])84200(?:\.00)?(?![\d.])", cleaned))
            return bool(re.search(r"\b" + wanted + r"\b", cleaned))

        print("CHECK Starting", filename)
        info = workspace.upload(filename, mime, data, vision=visual)
        assert info["visuals"] == 1
        result = answer(workspace, [filename], question, receipts)
        verify_calls(receipts[start:], visual=True)
        assert result.status == "supported" and matches(result.answer)
        assert any(s.document == filename and s.visual and s.page == page_number
                   and matches(s.quote) for s in result.sources)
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
    verify_calls(receipts, visual=False)
    print("CHECK Both exact totals matched their own source on page 1.")
    print("CHECK Cross-document invoice comparison passed.")


def run(live=False, comparison_only=False, *, chart_only=False):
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
            verify_scan_and_chart(a, fixtures, receipts, chart_only=chart_only)
            if chart_only:
                return
            a.clear()
            a = Workspace()
        a.upload("invoice.pdf", "application/pdf", fixtures["pdf"])
        a.upload("other.txt", "text/plain", b"Invoice number: ABC-121\nTotal: 53219.00")
        b.upload("invoice.pdf", "application/pdf", fixtures["pdf"])
        names = ["invoice.pdf", "other.txt"]
        q = "Compare both invoice totals. Give both exact amounts."
        rows = passages(a, names, q)
        assert any(r["document"] == names[0] and "84200" in r["text"] for r in rows)
        assert any(r["document"] == names[1] and "53219" in r["text"] for r in rows)
        assert not set(a.collection_ids.values()).intersection(
            b.collection_ids.values()
        )
        try:
            passages(b, names, q)
        except InvalidUpload:
            pass
        else:
            raise AssertionError("Cross-session access")
        print(
            "Hybrid retrieval and reranking across two documents passed. Foreign name denied."
        )
        if live:
            start = len(receipts)
            result = answer(a, names, q, receipts)
            verify_comparison(result, receipts[start:])
        else:
            assert not client_for(GROQ).key and not client_for(GROQ_VISION).key
            try:
                answer(a, names, q, receipts)
            except InferenceError as exc:
                assert "missing credential" in str(exc)
            else:
                raise AssertionError("A missing key must stop generation")
            print("Missing credentials stopped generation. No live inference tested.")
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
    flags.add_argument("--chart-only", action="store_true", help="Use with --live for just the chart.")
    args = flags.parse_args()
    if args.chart_only and not args.live:
        flags.error("--chart-only requires --live")
    if os.getenv("SESSION_AI") != "1":
        raise SystemExit("Use the intelligence image")
    try:
        run(args.live, chart_only=args.chart_only)
    except InferenceError as exc:
        raise SystemExit(str(exc)) from None
