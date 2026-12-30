"""Phase 4 unit tests for the Resume Parsing System."""

from __future__ import annotations

import io
import json

import pymupdf
import pytest
from docx import Document

from modules.resume_parser import parse_resume_bytes
from utils.validator import (
    CorruptedFileError,
    EmptyDocumentError,
    FileTooLargeError,
    ScannedPDFError,
    UnsupportedFileFormatError,
)

SAMPLE_RESUME_TEXT = (
    "CANDIDATE A\n"
    "SUMMARY\n"
    "Machine Learning Engineer focused on NLP and Retrieval-Augmented Generation.\n\n"
    "SKILLS\n"
    "Languages: Python, SQL\n"
    "Frameworks: PyTorch, FastAPI, Docker\n\n"
    "EXPERIENCE\n"
    "ML Engineer — SynthLabs Inc. (2022 - 2025)\n"
    "- Built a text classification pipeline with transformers.\n"
    "- Deployed RAG services using ChromaDB and Docker.\n\n"
    "PROJECTS\n"
    "Hybrid Search Engine: Combined BM25 with sentence embeddings in Python and FastAPI.\n\n"
    "EDUCATION\n"
    "B.S. in Computer Science — State Technical University (2018 - 2022)\n\n"
    "CERTIFICATIONS\n"
    "- AWS Certified Machine Learning Specialty\n"
)


def _make_pdf_bytes(text: str) -> bytes:
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    safe_text = text.replace("—", "-").replace("–", "-")
    page.insert_textbox(pymupdf.Rect(50, 50, 545, 792), safe_text, fontsize=10)
    data = doc.tobytes()
    doc.close()
    return data


def _make_scanned_pdf_bytes() -> bytes:
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 50, 50), 0)
    pix.set_rect(pix.irect, (240, 240, 240))
    page.insert_image(pymupdf.Rect(50, 50, 200, 200), pixmap=pix)
    data = doc.tobytes()
    doc.close()
    return data


def _make_docx_bytes(text: str) -> bytes:
    doc = Document()
    for line in text.split("\n"):
        if line.strip():
            doc.add_paragraph(line.strip())
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


def test_parse_valid_pdf_resume_to_structured_json() -> None:
    pdf_bytes = _make_pdf_bytes(SAMPLE_RESUME_TEXT)
    parsed = parse_resume_bytes(pdf_bytes, filename="candidate_a.pdf")

    assert parsed.file_type == "pdf"
    assert parsed.page_count == 1
    assert "skills" in parsed.sections
    assert "experience" in parsed.sections
    assert "projects" in parsed.sections
    assert "education" in parsed.sections
    assert "certifications" in parsed.sections

    # Verify extracted skills (both explicit Skills section & taxonomy scan)
    skills_lower = {s.lower() for s in parsed.skills}
    assert {"python", "sql", "pytorch", "fastapi", "docker"}.issubset(skills_lower)
    assert "rag" in skills_lower

    # Verify experience & years calculation
    assert len(parsed.experience) == 1
    assert parsed.experience[0].role == "ML Engineer"
    assert parsed.experience[0].organization == "SynthLabs Inc."
    assert parsed.total_experience_years == 3.0
    assert len(parsed.experience[0].bullets) == 2

    # Verify project + technology tagging
    assert len(parsed.projects) == 1
    assert parsed.projects[0].name == "Hybrid Search Engine"
    assert "Python" in parsed.projects[0].technologies

    # Verify education & certifications
    assert len(parsed.education) == 1
    assert "Computer Science" in parsed.education[0].degree
    assert parsed.certifications == ["AWS Certified Machine Learning Specialty"]

    # Verify clean JSON serialization round-trip
    as_json = json.loads(parsed.model_dump_json())
    assert as_json["resume_id"].startswith("res_")


def test_parse_valid_docx_resume() -> None:
    docx_bytes = _make_docx_bytes(SAMPLE_RESUME_TEXT)
    parsed = parse_resume_bytes(docx_bytes, filename="candidate_a.docx")

    assert parsed.file_type == "docx"
    assert parsed.total_experience_years == 3.0
    assert "Python" in parsed.skills


def test_scanned_pdf_raises_clear_error() -> None:
    scanned_bytes = _make_scanned_pdf_bytes()
    with pytest.raises(ScannedPDFError, match="scanned image"):
        parse_resume_bytes(scanned_bytes, filename="scanned.pdf")


def test_empty_file_raises_error() -> None:
    with pytest.raises(EmptyDocumentError):
        parse_resume_bytes(b"", filename="empty.pdf")


def test_unsupported_extension_raises_error() -> None:
    with pytest.raises(UnsupportedFileFormatError):
        parse_resume_bytes(b"hello world", filename="resume.exe")


def test_corrupted_pdf_magic_bytes_raises_error() -> None:
    with pytest.raises(CorruptedFileError):
        parse_resume_bytes(b"not really a pdf", filename="fake.pdf")


def test_file_too_large_raises_error() -> None:
    oversized = b"%PDF-1.4\n" + (b"x" * (2 * 1024 * 1024))  # ~2 MB
    with pytest.raises(FileTooLargeError):
        parse_resume_bytes(oversized, filename="huge.pdf", max_size_mb=1)

