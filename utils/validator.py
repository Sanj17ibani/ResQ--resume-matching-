"""File validation utilities and custom parsing exceptions for ResQ."""

from __future__ import annotations

from pathlib import Path

ALLOWED_RESUME_EXTENSIONS = {".pdf", ".docx", ".txt"}


class ResumeParseError(Exception):
    """Base exception for all resume upload and parsing failures."""


class UnsupportedFileFormatError(ResumeParseError):
    """Raised when the uploaded file extension is not supported."""


class FileTooLargeError(ResumeParseError):
    """Raised when the uploaded file exceeds the configured size limit."""


class EmptyDocumentError(ResumeParseError):
    """Raised when a file has 0 bytes or contains no extractable text."""


class ScannedPDFError(ResumeParseError):
    """Raised when a PDF contains images but almost no selectable text (needs OCR)."""


class CorruptedFileError(ResumeParseError):
    """Raised when a PDF/DOCX file is malformed, encrypted, or has mismatched headers."""


def validate_resume_file(
    filename: str,
    file_bytes: bytes,
    max_size_mb: int = 5,
) -> str:
    """Validate resume filename, size, non-emptiness, and magic bytes.

    Returns the normalized file type without leading dot: 'pdf', 'docx', or 'txt'.
    """
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_RESUME_EXTENSIONS:
        allowed = ", ".join(sorted(ALLOWED_RESUME_EXTENSIONS))
        raise UnsupportedFileFormatError(
            f"Unsupported file format '{ext or 'unknown'}'. Please upload one of: {allowed}."
        )

    if not file_bytes or len(file_bytes) == 0:
        raise EmptyDocumentError(f"The uploaded file '{filename}' is empty (0 bytes).")

    max_bytes = max_size_mb * 1024 * 1024
    if len(file_bytes) > max_bytes:
        actual_mb = len(file_bytes) / (1024 * 1024)
        raise FileTooLargeError(
            f"File '{filename}' is {actual_mb:.2f} MB, exceeding the {max_size_mb} MB limit."
        )

    # Magic-byte header checks prevent renamed/malformed files from slipping through
    if ext == ".pdf" and not file_bytes.lstrip().startswith(b"%PDF"):
        raise CorruptedFileError(
            f"'{filename}' does not have a valid PDF header (%PDF). The file may be corrupted or renamed."
        )

    if ext == ".docx" and not file_bytes.startswith(b"PK"):
        raise CorruptedFileError(
            f"'{filename}' does not have a valid DOCX/ZIP header. The file may be corrupted or an older .doc file."
        )

    return ext.lstrip(".")

