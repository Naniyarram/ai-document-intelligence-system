"""Bounded parsing for anonymous uploads on Linux. Never use a client filename as a path."""

import csv
import io
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import unicodedata
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

MB = 1024**2
MAX_MB = min(10, max(1, int(os.getenv("MAX_UPLOAD_MB", "5"))))
MAX_DOCS = min(5, max(1, int(os.getenv("MAX_DOCUMENTS", "3"))))
MAX_PAGES = 15
MAX_CHARS = 60000
TIMEOUT = min(120, max(5, int(os.getenv("PARSE_SECONDS", "75"))))
OFFICE = {
    "docx": "word/document.xml",
    "pptx": "ppt/presentation.xml",
    "xlsx": "xl/workbook.xml",
}
MIME = {
    "pdf": {"application/pdf"},
    "txt": {"text/plain"},
    "md": {"text/plain", "text/markdown", "text/x-markdown"},
    "markdown": {"text/plain", "text/markdown", "text/x-markdown"},
    "csv": {"text/csv", "application/csv", "text/plain", "application/vnd.ms-excel"},
    "png": {"image/png"},
    "jpg": {"image/jpeg", "image/jpg"},
    "jpeg": {"image/jpeg", "image/jpg"},
    "tiff": {"image/tiff", "image/x-tiff"},
    "tif": {"image/tiff", "image/x-tiff"},
}
for key, kind in zip(
    OFFICE,
    ("wordprocessingml.document", "presentationml.presentation", "spreadsheetml.sheet"),
):
    MIME[key] = {"application/vnd.openxmlformats-officedocument." + kind}


class InvalidUpload(ValueError):
    """Only messages from this class are safe to display."""


def check(ok, message):
    if not ok:
        raise InvalidUpload(message)


def validate(name, mime, data):
    check(
        isinstance(name, str)
        and 1 <= len(name) <= 128
        and name == name.strip()
        and not name.startswith(".")
        and ".." not in name
        and not any(
            c in '/\\:*?"<>|' or unicodedata.category(c).startswith("C") for c in name
        ),
        "Use a simple filename without folder names or special characters.",
    )
    ext = Path(name).suffix[1:].lower()
    check(ext in MIME, "Unsupported format. Choose a listed document type.")
    check(0 < len(data) <= MAX_MB * MB, f"Choose a nonempty file up to {MAX_MB} MiB.")
    declared = (mime or "").split(";")[0].strip().lower()
    # Some browsers have no MIME mapping for Office or TIFF. Always verify the bytes too.
    check(
        declared in MIME[ext] | {"", "application/octet-stream"},
        "File type and extension disagree.",
    )
    if ext == "pdf":
        check(
            data.startswith(b"%PDF-") and b"%%EOF" in data[-2048:],
            "Invalid or incomplete PDF.",
        )
    elif ext in OFFICE:
        check(data.startswith(b"PK\x03\x04"), "Invalid Office document.")
    elif ext in {"txt", "md", "markdown", "csv"}:
        check(
            len(data) <= 4 * MAX_CHARS
            and not data.startswith((b"%PDF-", b"PK\x03\x04")),
            "Use a smaller UTF-8 text document.",
        )
        try:
            text = data.decode("utf-8-sig")
        except UnicodeError:
            raise InvalidUpload("Save the text as UTF-8.") from None
        check(
            text.strip()
            and len(text) <= MAX_CHARS
            and not re.search(r"[\x00-\x08\x0b-\x0c\x0e-\x1f]", text),
            "Invalid, blank or overly long text.",
        )
        if ext == "csv":
            try:
                rows = csv.reader(io.StringIO(text), strict=True)
                header = next(rows)
                check(1 <= len(header) <= 60 and any(header), "Invalid CSV header.")
                for i, row in enumerate(rows):
                    check(
                        i < 1000 and (not row or len(row) == len(header)),
                        "Check CSV columns and row count.",
                    )
            except (StopIteration, csv.Error):
                raise InvalidUpload("Malformed CSV.") from None
    return ext


def office_parts(path, ext):
    from xml.etree import ElementTree as ET

    with ZipFile(path) as archive:
        members = archive.infolist()
        names = set(archive.namelist())
        check(
            len(members) == len(names) <= 512
            and sum(m.file_size for m in members) <= 20 * MB
            and OFFICE[ext] in names
            and "[Content_Types].xml" in names,
            "Invalid or oversized Office archive.",
        )
        images = []
        for entry in members:
            name = entry.filename
            lower = name.lower()
            check(
                not (
                    entry.flag_bits & 1
                    or name.startswith("/")
                    or "\\" in name
                    or ".." in PurePosixPath(name).parts
                    or "vbaproject" in lower
                    or "/embeddings/" in lower
                    or "/activex/" in lower
                    or "/externallinks/" in lower
                ),
                "Encrypted or active Office content is unsupported.",
            )
            if lower.endswith((".xml", ".rels")):
                xml = archive.read(entry)
                check(
                    b"\0" not in xml
                    and not re.search(rb"<!\s*(?:DOCTYPE|ENTITY)", xml, re.I),
                    "Use Office files without XML entities.",
                )
                if lower.endswith(".rels"):
                    for link in ET.fromstring(xml):
                        if link.get("TargetMode", "").lower() == "external":
                            check(
                                link.get("Type", "").endswith("/hyperlink"),
                                "External media is unsupported.",
                            )
                if name == "[Content_Types].xml":
                    check(b"macroenabled" not in xml.lower(), "Macros are unsupported.")
                    check(
                        any(
                            e.get("PartName") == "/" + OFFICE[ext]
                            for e in ET.fromstring(xml)
                        ),
                        "Office content type mismatch.",
                    )
            if "/media/" in lower and lower.endswith(
                (".png", ".jpg", ".jpeg", ".tif", ".tiff")
            ):
                images.append(name)
        check(len(images) <= 12, "Too many embedded images.")
        return [(Path(n).suffix[1:].lower(), archive.read(n)) for n in sorted(images)]


def frames(data, ext, budget):
    from PIL import Image, ImageOps
    from src.ingestion.document_loader import DocumentPage

    expected = {
        "jpg": "JPEG",
        "jpeg": "JPEG",
        "tif": "TIFF",
        "tiff": "TIFF",
        "png": "PNG",
    }[ext]
    Image.MAX_IMAGE_PIXELS = 12000000
    with Image.open(io.BytesIO(data), formats=[expected]) as img:
        for i in range(MAX_PAGES + 1):
            try:
                img.seek(i)
            except EOFError:
                break
            check(
                i < MAX_PAGES and img.width * img.height <= 12000000,
                "Image dimensions or frame count exceed limits.",
            )
            budget[0] -= img.width * img.height
            check(budget[0] >= 0, "Too many image pixels for this demo.")
            frame = ImageOps.exif_transpose(img).convert("RGB")
            frame.thumbnail((2600, 2600))
            output = io.BytesIO()
            frame.save(output, format="PNG")
            yield DocumentPage(
                "document", i, content_type="image", image_bytes=output.getvalue()
            )


def needs_preview(page, text, drawings):
    """Skip blank pages, tiny logos and typographic rules, but include real figures."""
    images = page.get_image_info()
    if not text:
        return bool(images or drawings)
    area = page.rect.get_area()
    import pymupdf

    if any(pymupdf.Rect(image["bbox"]).get_area() >= area * 0.015 for image in images):
        return True
    # Short text over a raster can be a scanned page with a digital header.
    if images and len(text) < 40:
        return True
    if os.getenv("MAKE_PREVIEWS") != "1" and os.getenv("PDF_NATIVE_ONLY") != "1":
        return False
    for drawing in drawings:
        rect = drawing["rect"]
        if rect.width >= 6 and rect.height >= 6 and (
            drawing.get("fill") is not None or len(drawing["items"]) >= 2
            or rect.get_area() >= area * 0.01
        ):
            return True
    return False


def pdf_text(page, drawings):
    """Read clear two-column body text down each column. Leave grids to table detection."""
    original = page.get_text("text", sort=True).strip()
    if not original or len(drawings) >= 3:
        return original
    # Exclude images from the dictionary. Each line has a page-space bounding box.
    import pymupdf
    blocks = page.get_text("dict", flags=pymupdf.TEXTFLAGS_DICT & ~pymupdf.TEXT_PRESERVE_IMAGES)["blocks"]
    lines = []
    for block in blocks:
        for line in block.get("lines", []):
            text = "".join(span["text"] for span in line["spans"]).strip()
            if text:
                lines.append((*line["bbox"], text))
    if len(lines) < 6:
        return original
    width = page.rect.width
    # Look for an uninterrupted gutter with repeated, vertically overlapping text.
    for fraction in (0.5, 0.4, 0.6, 0.33, 0.67):
        split = page.rect.x0 + width * fraction
        left = [r for r in lines if r[2] < split - 3]
        right = [r for r in lines if r[0] > split + 3]
        if min(len(left), len(right)) < 3:
            continue
        top = min(r[1] for r in left + right)
        bottom = max(r[3] for r in left + right)
        header = [r for r in lines if r[3] <= top]
        footer = [r for r in lines if r[1] >= bottom]
        if len(header + left + right + footer) != len(lines):
            continue
        if max(min(r[1] for r in col) for col in (left, right)) >= min(
                max(r[3] for r in col) for col in (left, right)):
            continue
        if any(sum(any(c.isalpha() for c in r[4]) for r in col) < 3 for col in (left, right)):
            continue
        return "\n\n".join(
            "\n".join(r[4] for r in sorted(group, key=lambda r: (r[1], r[0])))
            for group in (header, left, right, footer) if group
        )
    return original


def pdf_tables(page):
    # PyMuPDF 2.3 otherwise loads a second ONNX model in the isolated parser.
    import inspect
    import pymupdf
    detector = getattr(getattr(pymupdf, "table", None), "find_tables", page.find_tables)
    options = {"use_layout": False} if "use_layout" in inspect.signature(detector).parameters else {}
    finder = page.find_tables(**options)
    check(finder is not None, "Table extraction failed. Try exporting this page as a simpler PDF.")
    return finder.tables


def read_pages(path, ext):
    from src.ingestion.document_loader import DocumentLoader, DocumentPage
    from src.ingestion.vlm_handler import VLMHandler

    loader = DocumentLoader()
    budget = [30000000]
    if ext in ("tif", "tiff", "jpg", "jpeg", "png"):
        pages = list(frames(path.read_bytes(), ext, budget))
    elif ext == "pdf":
        import pymupdf

        pages = []
        with pymupdf.open(path) as pdf:
            check(not pdf.needs_pass, "Password-protected PDF. Upload an unlocked copy.")
            check(
                pdf.is_pdf and 0 < len(pdf) <= MAX_PAGES,
                "Choose an unlocked PDF with at most 15 pages.",
            )
            for i, page in enumerate(pdf):
                drawings = page.get_drawings()
                text = pdf_text(page, drawings)
                visual = needs_preview(page, text, drawings)
                skipped = visual and os.getenv("PDF_NATIVE_ONLY") == "1"
                if skipped:
                    check(len(text.split()) >= 8,
                          f"Page {i + 1} has too little embedded text. Enable visual analysis or upload a text PDF.")
                    visual = False
                # Keep each physical table separate from native text, OCR and visual notes.
                spans = []
                if text and len(drawings) >= 3:
                    for table in pdf_tables(page):
                        rows = [
                            " | ".join(" ".join(str(cell or "").split()) for cell in row)
                            for row in table.extract()
                        ]
                        grid = "\n".join(rows).rstrip()
                        if grid:
                            start = len(text) + 2
                            text += "\n\n" + grid
                            spans.append((start, len(text)))
                            check(len(text) <= MAX_CHARS, "Document exceeds 60,000 extracted characters.")
                if visual and os.getenv("MAKE_PREVIEWS") == "1":
                    check(sum(bool(p.image_bytes) for p in pages) < 3,
                          "Split the document into files with at most three visual pages.")
                pages.append(
                    DocumentPage(
                        "document",
                        i,
                        text=text,
                        content_type="table"
                        if spans or loader._looks_like_table(text)
                        else "text",
                        metadata={"table_spans": spans, "visual_skipped": skipped},
                        image_bytes=loader._pdf_page_to_image(page) if visual else None,
                    )
                )
    else:
        media = office_parts(path, ext) if ext in OFFICE else []
        if ext == "xlsx":
            import openpyxl

            book = openpyxl.load_workbook(
                path, read_only=True, data_only=True, keep_links=False
            )
            try:
                check(
                    len(book.sheetnames) <= 10
                    and all(
                        (ws.max_row or 0) <= 1000 and (ws.max_column or 0) <= 60
                        for ws in book
                    ),
                    "Sheet exceeds row or column limits.",
                )
            finally:
                book.close()
        if ext in ("md", "markdown"):
            # Parse as UTF-8 text. Never render embedded HTML or fetch linked assets.
            ext = "txt"
            path = path.rename(path.with_suffix(".txt"))
        if ext in ("txt", "csv"):
            path.write_text(path.read_text(encoding="utf-8-sig"), encoding="utf-8")
        pages = loader.load(str(path))
        if path.suffix == ".txt":
            heading = ""
            for part in pages:
                first = part.text.splitlines()[0]
                if re.match(r"^#{1,6}\s+\S", first):
                    heading = first[:160]
                if heading:
                    part.section_title = heading
        number = max((p.page_number for p in pages), default=-1) + 1
        for index, (kind, data) in enumerate(media, 1):
            for image in frames(data, kind, budget):
                image.page_number = number
                image.section_title = f"Embedded image {index}"
                pages.append(image)
                number += 1
    check(len(pages) <= 200, "Too many sections. Upload a shorter document.")
    ocr = VLMHandler()
    result = []
    previews = 0
    for page in pages:
        native = page.text.strip()
        preview = False
        visual = bool(page.image_bytes)
        if visual:
            if os.getenv("MAKE_PREVIEWS") == "1":
                check(previews < 3, "Split the document into files with at most three visual pages.")
                from PIL import Image

                with Image.open(io.BytesIO(page.image_bytes)) as frame:
                    frame.thumbnail((1600, 1600))
                    frame.convert("RGB").save(
                        path.parent / f"view-{len(result)}.jpg", quality=88
                    )
                previews += 1
                preview = True
            ocr.process(page, allow_vision=False)
            check(
                page.metadata.get("ocr_processed"),
                "Image recognition failed or timed out.",
            )
        if visual and not page.text.strip() and not preview:
            raise InvalidUpload(f"No readable text on visual page {page.page_number + 1}. "
                                "Use a clearer scan or enable visual analysis.")
        if page.text.strip() or preview:
            result.append(
                dict(
                    page_number=page.page_number,
                    content_type=page.content_type,
                    section_title=page.section_title,
                    text=page.text.strip(),
                    metadata={"ocr": visual, "preview": preview,
                              **({"layer": "ocr"} if visual and not native else {}),
                              **({"visual_skipped": True} if page.metadata.get("visual_skipped") else {}),
                              **({"native_end": len(native)} if visual and native else {}),
                              **({"table_spans": page.metadata["table_spans"]}
                                 if page.metadata.get("table_spans") else {})},
                )
            )
    check(result, "No readable text. Try a clearer English scan or text document.")
    check(
        sum(len(p["text"]) + len(p["section_title"]) for p in result) <= MAX_CHARS,
        "Document exceeds 60,000 extracted characters.",
    )
    return result


def parse(name, mime, data, *, previews=False, native_only=False):
    """Run native parsers and Tesseract out of process. Return bounded text and optional re-encoded image previews."""
    ext = validate(name, mime, data)
    check(not native_only or (ext == "pdf" and not previews), "Text-only mode requires a PDF.")
    with tempfile.TemporaryDirectory(prefix="docai-") as tmp:
        path = Path(tmp) / ("input." + ext)
        path.write_bytes(data)
        env = dict(
            PDF_NATIVE_ONLY="1" if native_only else "0",
            MAKE_PREVIEWS="1" if previews else "0",
            PATH=os.defpath + ":/usr/local/bin",
            HOME=tmp,
            TMPDIR=tmp,
            STORE_DIR=tmp,
            LANG="C.UTF-8",
            PYTHON_DOTENV_DISABLED="1",
            OPENBLAS_NUM_THREADS="1",
            OMP_THREAD_LIMIT="1",
            OMP_NUM_THREADS="1",
        )
        proc = subprocess.Popen(
            [sys.executable, "-B", "-m", "src.ingestion.guarded", str(path)],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            cwd=Path(__file__).resolve().parents[2],
            env=env,
            start_new_session=True,
        )
        try:
            proc.wait(timeout=TIMEOUT)
        except subprocess.TimeoutExpired:
            raise InvalidUpload(
                "Processing timed out. Try a shorter document."
            ) from None
        finally:
            if proc.poll() is None or proc.returncode != 0:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                proc.wait()
        output = Path(tmp) / "result.json"
        check(proc.returncode >= 0, "The document reader stopped before extraction completed.")
        check(
            proc.returncode == 0
            and output.is_file()
            and output.stat().st_size <= 2 * MB,
            "Could not process this file within demo limits.",
        )
        result = json.loads(output.read_bytes())
        check("error" not in result, result.get("error"))
        for i, page in enumerate(result["pages"]):
            if page["metadata"].pop("preview", False):
                view = Path(tmp) / f"view-{i}.jpg"
                check(
                    previews
                    and view.is_file()
                    and not view.is_symlink()
                    and view.stat().st_size <= 3 * MB,
                    "Invalid visual preview.",
                )
                page["image_bytes"] = view.read_bytes()
                page["image_format"] = "jpeg"
        return result["pages"]


def worker(path):
    import resource

    resource.setrlimit(resource.RLIMIT_AS, (640 * MB, 640 * MB))
    resource.setrlimit(resource.RLIMIT_CPU, (55, 60))
    resource.setrlimit(resource.RLIMIT_FSIZE, (4 * MB, 4 * MB))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    try:
        result = {"pages": read_pages(path, path.suffix[1:])}
    except InvalidUpload as exc:
        result = {"error": str(exc)}
    except Exception:
        result = {
            "error": "Malformed or unsupported document. Check the format and try again."
        }
    (path.parent / "result.json").write_text(json.dumps(result), encoding="utf-8")


if __name__ == "__main__":
    worker(Path(sys.argv[1]))
