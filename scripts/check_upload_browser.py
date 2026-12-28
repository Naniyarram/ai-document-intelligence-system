"""Exercise real Streamlit uploads in two isolated browser contexts with synthetic data only."""

import argparse
import os
import shutil
from pathlib import Path
from playwright.sync_api import sync_playwright, expect


def verify(url, samples):
    expect.set_options(timeout=180000)
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(
            channel="msedge" if os.name == "nt" else None,
            executable_path=None
            if os.name == "nt"
            else (shutil.which("google-chrome") or shutil.which("chromium")),
            headless=True,
        )
        contexts = [browser.new_context() for _ in range(2)]
        first, second = [context.new_page() for context in contexts]
        for page in [first, second]:
            page.set_default_timeout(180000)
            page.goto(url, wait_until="domcontentloaded")
            if page.url.rstrip("/") != url.rstrip("/"):
                raise RuntimeError("Unexpected redirect")
            expect(page.get_by_text("Process document", exact=True)).to_be_visible()

        def click(page, label):
            page.get_by_role("button", name=label, exact=True).click()

        def upload(page, data, name="invoice.txt", mime="text/plain"):
            with page.expect_response(
                lambda r: (
                    "/_stcore/upload_file/" in r.url
                    and r.request.method in ("PUT", "POST")
                )
            ) as uploaded:
                page.locator("input[type=file]").set_input_files(
                    dict(name=name, mimeType=mime, buffer=data)
                )
            if not uploaded.value.ok:
                raise RuntimeError("Streamlit did not accept the transfer")
            expect(page.get_by_text(name, exact=True).first).to_be_visible()
            expect(
                page.locator('[data-testid="stFileUploader"] [role="progressbar"]')
            ).to_have_count(0)
            click(page, "Process document")

        def ask(page, total, page_no):
            expect(
                page.get_by_text("indexed passages", exact=False).first
            ).to_be_visible()
            click(page, "Ask a question")
            page.get_by_label("Question", exact=True).fill("What is the total?")
            click(page, "Ask document")
            expect(
                page.get_by_text("Page " + str(page_no), exact=True).first
            ).to_be_visible()
            expect(
                page.locator('[data-testid="stText"]').filter(has_text=total).first
            ).to_be_visible()
            print("Verified citation and amount", total, "page", page_no)

        upload(
            first, (samples / "scan.pdf").read_bytes(), "scan.pdf", "application/pdf"
        )
        ask(first, "84200.00", 2)
        click(first, "Extract")
        click(first, "Extract fields")
        click(first, "Review fields")
        expect(first.get_by_label("Total", exact=True)).to_have_value("84200.00")
        first.get_by_label("Reviewer", exact=True).fill("DemoTester")
        click(first, "Record decision")
        expect(first.get_by_text("Review history", exact=True)).to_be_visible()
        expect(second.get_by_text("scan.pdf", exact=True)).to_have_count(0)
        expect(second.get_by_text("Clear session", exact=True)).to_have_count(0)
        # Same original filename in both browsers must still create different indexes.
        upload(
            second, (samples / "second.pdf").read_bytes(), "scan.pdf", "application/pdf"
        )
        ask(second, "53219.00", 1)
        expect(second.get_by_text("84200.00", exact=False)).to_have_count(0)
        click(second, "Review")
        expect(
            second.get_by_text(
                "Extract fields for this revision before making a decision.", exact=True
            )
        ).to_be_visible()
        expect(second.get_by_text("DemoTester", exact=False)).to_have_count(0)
        click(second, "Documents")
        click(second, "Clear session")
        expect(second.get_by_text("Clear session", exact=True)).to_have_count(0)
        click(first, "Ask")
        expect(first.get_by_text("Page 2", exact=True).first).to_be_visible()
        click(first, "Clear session")
        expect(first.get_by_text("Clear session", exact=True)).to_have_count(0)
        upload(first, b"invalid", "broken.pdf", "application/pdf")
        expect(
            first.get_by_text("Invalid or incomplete PDF.", exact=True)
        ).to_be_visible()
        browser.close()
        print(
            "Passed two browser sessions, OCR, extraction, review, cleanup and rejection."
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("url")
    parser.add_argument("samples", type=Path)
    args = parser.parse_args()
    verify(args.url, args.samples)
