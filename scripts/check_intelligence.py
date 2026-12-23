"""Run in the intelligence container. Network tests require an explicit --live flag."""

import argparse
import json
import os
from pathlib import Path

from scripts.upload_samples import examples
from src.generation.evidence import answer, passages, analyze_visual
from src.generation.model_pair import (
    GROQ,
    NVIDIA,
    InferenceError,
    client_for,
    require_vision,
)
from src.session_documents import Workspace, resources
from src.ingestion.guarded import InvalidUpload, parse


def run(live=False):
    a, b = Workspace(), Workspace()
    receipts = []
    fixtures = dict(examples())
    if live:
        for model in (GROQ, NVIDIA):
            if not client_for(model).key:
                raise InferenceError(f"{model} missing key")
        require_vision()
        print("OpenRouter catalog confirms text and image input.")
    else:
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
        a.upload("invoice.pdf", "application/pdf", fixtures["pdf"])
        a.upload("other.txt", "text/plain", b"Invoice number: ABC-121\nTotal: 53219.00")
        b.upload("invoice.pdf", "application/pdf", fixtures["scan.pdf"])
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
            result = answer(a, names, q, receipts)
            assert result.status == "supported" and len(result.sources) >= 2
            assert all(v in result.answer.replace(",", "") for v in ["84200", "53219"])
            a.upload(
                "scan.pdf",
                "application/pdf",
                fixtures["scan.pdf"],
                vision=lambda page: analyze_visual(page, receipts),
            )
            result = answer(a, ["scan.pdf"], "What is the total?", receipts)
            assert any(s.page == 2 and "84200" in s.quote for s in result.sources)
            print("Live invoice comparison and scan passed.")
        else:
            assert not client_for(GROQ).key and not client_for(NVIDIA).key
            try:
                answer(a, names, q, receipts)
            except InferenceError as exc:
                assert "missing credential" in str(exc)
            else:
                raise AssertionError("A missing key must stop generation")
            print("Missing credentials stopped generation. No live inference tested.")
    finally:
        for receipt in receipts:
            print(json.dumps(receipt))
        ids = set(a.collection_ids.values()) | set(b.collection_ids.values())
        a.clear()
        b.clear()
        assert not ids.intersection(resources.encoder.get_collection_names())
    for key in ("memory.peak", "memory.events", "cpu.max"):
        path = Path("/sys/fs/cgroup", key)
        if path.exists():
            print(key, path.read_text().strip())


if __name__ == "__main__":
    flags = argparse.ArgumentParser()
    flags.add_argument("--live", action="store_true")
    args = flags.parse_args()
    if os.getenv("SESSION_AI") != "1":
        raise SystemExit("Use the intelligence image")
    try:
        run(args.live)
    except InferenceError as exc:
        raise SystemExit(str(exc)) from None
