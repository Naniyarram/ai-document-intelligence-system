"""Synthetic fixtures for both the parser tests and the offline image check."""

from io import BytesIO

import pymupdf
from PIL import Image


def examples():
    from docx import Document
    from openpyxl import Workbook
    from pptx import Presentation
    from pptx.util import Inches

    lines = ["Invoice number: INV-314", "Vendor: Acorn", "Total: 84200.00"]
    text = "\n".join(lines)
    yield "txt", text.encode()
    yield "csv", b"Invoice number,Vendor,Total\nINV-314,Acorn,84200.00\n"
    word = Document()
    word.add_heading("Invoice", 1)
    word.add_paragraph(text)
    word.add_table(rows=1, cols=1).cell(0, 0).text = "Order shipped"
    book = Workbook()
    book.active.append(["Invoice number", "Vendor", "Total"])
    book.active.append(["INV-314", "Acorn", "84200.00"])
    ppt = Presentation()
    slide = ppt.slides.add_slide(ppt.slide_layouts[6])
    table = slide.shapes.add_table(
        3, 1, Inches(1), Inches(1), Inches(5), Inches(3)
    ).table
    for index, line in enumerate(lines):
        table.cell(index, 0).text = line
    for ext, obj in (("docx", word), ("xlsx", book), ("pptx", ppt)):
        out = BytesIO()
        obj.save(out)
        yield ext, out.getvalue()
    with pymupdf.open() as pdf:
        first = pdf.new_page(width=440, height=230)
        first.insert_text((25, 50), text, fontsize=22)
        yield "pdf", pdf.tobytes()
        image = first.get_pixmap(matrix=pymupdf.Matrix(2, 2)).tobytes("png")
    with pymupdf.open() as pdf:
        pdf.new_page().insert_text((40, 50), "Dispatch information")
        page = pdf.new_page(width=440, height=230)
        page.insert_image(page.rect, stream=image)
        yield "scan.pdf", pdf.tobytes()
    yield "png", image
    img = Image.open(BytesIO(image))
    for ext, codec in (
        ("jpg", "JPEG"),
        ("jpeg", "JPEG"),
        ("tif", "TIFF"),
        ("tiff", "TIFF"),
    ):
        out = BytesIO()
        img.save(out, codec)
        yield ext, out.getvalue()


def write_samples(folder):
    folder.mkdir(parents=True, exist_ok=True)
    for kind, data in examples():
        target = "scan.pdf" if kind == "scan.pdf" else "invoice." + kind
        (folder / target).write_bytes(data)
    with pymupdf.open() as pdf:
        page = pdf.new_page()
        page.insert_text(
            (30, 80), "Invoice number: ABC-121\nTotal: 53219.00", fontsize=20
        )
        (folder / "second.pdf").write_bytes(pdf.tobytes())


if __name__ == "__main__":
    from pathlib import Path
    import sys

    write_samples(Path(sys.argv[1]))
