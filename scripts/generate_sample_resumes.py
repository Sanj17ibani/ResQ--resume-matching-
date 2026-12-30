"""Generate real synthetic .pdf, .docx, scanned .pdf, and corrupted .pdf
test resumes from Phase 3's anonymized dataset (zero real PII).
"""

from __future__ import annotations

import json
from pathlib import Path

import pymupdf
from docx import Document

from config.settings import PROJECT_ROOT


def create_text_pdf(text: str, output_path: Path) -> None:
    """Create a real text-based PDF using PyMuPDF."""
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)  # Standard A4 size in points
    rect = pymupdf.Rect(50, 50, 545, 792)
    page.insert_textbox(rect, text, fontsize=10, fontname="helv")
    doc.save(output_path)
    doc.close()


def create_docx_resume(text: str, output_path: Path) -> None:
    """Create a real DOCX resume with both paragraphs and a table section."""
    doc = Document()
    for line in text.split("\n"):
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.isupper() and len(stripped) <= 30:
            doc.add_heading(stripped, level=2)
        else:
            doc.add_paragraph(stripped)

    # Also add a small table (e.g., Certifications) to verify table extraction works
    doc.add_heading("CERTIFICATIONS", level=2)
    table = doc.add_table(rows=1, cols=2)
    table.cell(0, 0).text = "Google Data Analytics Professional Certificate"
    table.cell(0, 1).text = "2024"

    doc.save(output_path)


def create_scanned_pdf(output_path: Path) -> None:
    """Create a PDF containing an embedded image and ZERO text (simulates a scanned PDF)."""
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 100, 100), 0)
    pix.set_rect(pix.irect, (235, 235, 235))
    page.insert_image(pymupdf.Rect(72, 72, 520, 700), pixmap=pix)
    doc.save(output_path)
    doc.close()


def main() -> None:
    resumes_jsonl = PROJECT_ROOT / "data" / "processed" / "resumes_clean.jsonl"
    if not resumes_jsonl.exists():
        raise FileNotFoundError(
            "Run `python -m scripts.build_seed_and_eval_data` first to generate resumes_clean.jsonl."
        )

    records = [
        json.loads(line)
        for line in resumes_jsonl.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    out_dir = PROJECT_ROOT / "data" / "raw" / "sample_resumes"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Text-based PDF (Candidate A: AI/ML Engineer)
    pdf_path = out_dir / "candidate_a_ml_engineer.pdf"
    create_text_pdf(records[0]["text"], pdf_path)

    # 2. DOCX with paragraphs + table (Candidate B: Data Analyst)
    docx_path = out_dir / "candidate_b_data_analyst.docx"
    create_docx_resume(records[1]["text"], docx_path)

    # 3. Simulated scanned image-only PDF
    scanned_path = out_dir / "scanned_image_only.pdf"
    create_scanned_pdf(scanned_path)

    # 4. Corrupted / fake PDF
    corrupt_path = out_dir / "corrupted_fake.pdf"
    corrupt_path.write_bytes(b"THIS IS NOT A REAL PDF FILE")

    print(f"✅ Created sample PDF      -> {pdf_path}")
    print(f"✅ Created sample DOCX     -> {docx_path}")
    print(f"✅ Created scanned PDF     -> {scanned_path}")
    print(f"✅ Created corrupted PDF   -> {corrupt_path}")


if __name__ == "__main__":
    main()


