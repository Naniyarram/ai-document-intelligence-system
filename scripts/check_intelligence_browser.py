"""Verify the local upload UI with two isolated sessions and no Groq consent."""

import argparse
import os
import re
import shutil
from pathlib import Path

from playwright.sync_api import expect, sync_playwright


def verify(url, samples=None):
    if not re.fullmatch(r"http://127\.0\.0\.1:\d+/?", url):
        raise ValueError("Use the loopback URL of the local test container.")
    if samples is None:
        from scripts.check_user_documents import fixtures
        files, _ = fixtures()
    else:
        files = {name: (samples / name).read_bytes() for name in ("resume.pdf", "notes.pdf")}
    files["broken.pdf"] = b"invalid"
    with sync_playwright() as pw:
        browser = pw.chromium.launch(
            channel="msedge" if os.name == "nt" else None,
            executable_path=None if os.name == "nt" else (shutil.which("google-chrome") or shutil.which("chromium")),
        )
        page = browser.new_page()
        page.set_default_timeout(90000)
        page.goto(url)
        selector = page.get_by_role("combobox", name="Active document")

        def process(*names):
            page.locator("input[type=file]").set_input_files([
                dict(name=name, mimeType="application/pdf", buffer=files[name])
                for name in names
            ])
            for name in names:
                page.locator('[data-testid="stFileUploader"]').get_by_text(name, exact=True).first.wait_for()
            expect(page.locator('[data-testid="stFileUploader"] [role="progressbar"]')).to_have_count(0)
            page.get_by_role("button", name="Process document", exact=True).click()

        def clear():
            clear_button = page.get_by_role("button", name="Clear session")
            clear_button.click()
            # The uploader can already be visible on the old Documents page.
            clear_button.wait_for(state="detached")
            page.get_by_text("Choose documents", exact=True).wait_for()
            expect(selector).to_have_count(0)

        process("resume.pdf", "notes.pdf")
        page.get_by_text("indexed passages", exact=False).first.wait_for(timeout=180000)
        expect(selector).to_have_value("notes.pdf")
        selector.click()
        page.get_by_role("option", name="resume.pdf").click()
        page.get_by_text("Inspect source text").click()
        page.get_by_text("Larch College", exact=False).first.wait_for()
        print("Multiple uploads and document selection passed.")
        page.get_by_role("button", name="Ask a question").click()
        page.get_by_text("Compare selected documents").click()
        for alias in ("A · resume.pdf", "B · notes.pdf"):
            expect(page.get_by_text(alias, exact=True)).to_be_visible()
        field = page.get_by_role("textbox", name="Question")
        question = "Which skills and meeting place are mentioned?"
        field.fill(question)
        page.get_by_role("button", name="Ask document").click()
        page.get_by_text("Confirm external processing", exact=False).wait_for()
        expect(field).to_have_value(question)
        expect(page.get_by_role("heading", name="Answer", exact=True)).to_have_count(0)
        other = browser.new_page()
        other.goto(url)
        other.get_by_text("Choose documents", exact=True).wait_for()
        expect(other.get_by_role("combobox", name="Active document")).to_have_count(0)
        other.close()
        clear()
        print("Consent, question retention, session isolation and cleanup passed.")
        process("broken.pdf", "notes.pdf")
        page.get_by_text("Invalid or incomplete PDF", exact=False).wait_for()
        expect(selector).to_have_value("notes.pdf")
        # Respect the two-second submission limit between batches.
        page.wait_for_timeout(2100)
        process("notes.pdf")
        page.get_by_text("already open", exact=False).wait_for()
        clear()
        browser.close()
        print("Partial batch success and duplicate rejection passed.")


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("url")
    args.add_argument("--samples", type=Path, help="Synthetic files exported by check_user_documents.")
    options = args.parse_args()
    verify(options.url, options.samples)
