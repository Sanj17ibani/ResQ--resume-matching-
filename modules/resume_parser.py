"""Resume parsing module supporting PDF, DOCX, and TXT files.

Extracts clean text, identifies standard resume sections, and converts
unstructured resume text into a validated Pydantic `ParsedResume` JSON object.
"""

from __future__ import annotations

import hashlib
import io
import json
import re
import unicodedata
import zipfile
from datetime import datetime
from pathlib import Path

import pymupdf  # Modern PyMuPDF import (replaces deprecated `import fitz`)
from docx import Document
from docx.opc.exceptions import PackageNotFoundError

from config.settings import PROJECT_ROOT, get_settings
from schemas.resume import (
    EducationEntry,
    ExperienceEntry,
    ParsedResume,
    ProjectEntry,
)
from utils.validator import (
    CorruptedFileError,
    EmptyDocumentError,
    ScannedPDFError,
    validate_resume_file,
)

# Minimum non-whitespace characters required for a document to be considered readable
MIN_READABLE_CHARS = 30

# Canonical section names mapped to common heading variations seen in real resumes
SECTION_HEADING_MAP: dict[str, list[str]] = {
    "summary": [
        "summary",
        "professional summary",
        "executive summary",
        "profile",
        "career objective",
        "objective",
        "about me",
    ],
    "skills": [
        "skills",
        "technical skills",
        "core competencies",
        "key skills",
        "skills & technologies",
        "skills and technologies",
        "technologies",
        "tech stack",
        "tools & technologies",
    ],
    "experience": [
        "experience",
        "work experience",
        "professional experience",
        "employment history",
        "work history",
        "career history",
        "internships",
    ],
    "projects": [
        "projects",
        "personal projects",
        "academic projects",
        "key projects",
        "selected projects",
        "technical projects",
    ],
    "education": [
        "education",
        "academic background",
        "qualifications",
        "academic qualifications",
        "education & training",
    ],
    "certifications": [
        "certifications",
        "certificates",
        "licenses & certifications",
        "licenses and certifications",
        "professional certifications",
        "courses & certifications",
    ],
}

# Build fast reverse lookup: normalized heading text -> canonical section name
_HEADING_LOOKUP: dict[str, str] = {
    alias: canonical
    for canonical, aliases in SECTION_HEADING_MAP.items()
    for alias in aliases
}

# Matches date ranges such as "2022 - 2025", "Jan 2021 - Present", "2020–2023"
YEAR_RANGE_RE = re.compile(
    r"(?:(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)[a-z]*\.?\s+)?"
    r"(?P<start>(?:19|20)\d{2})\s*[-–—to]+\s*"
    r"(?:(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)[a-z]*\.?\s+)?"
    r"(?P<end>(?:19|20)\d{2}|Present|Current|Now)",
    re.IGNORECASE,
)

DEGREE_HINT_RE = re.compile(
    r"\b(?:B\.?S\.?c?|B\.?Tech|B\.?E\.?|B\.?A\.?|M\.?S\.?c?|M\.?Tech|M\.?E\.?|M\.?A\.?|"
    r"MBA|Ph\.?D\.?|Bachelor(?:'s)?|Master(?:'s)?|Associate(?:'s)?|Diploma)\b",
    re.IGNORECASE,
)


def extract_text_from_pdf(file_bytes: bytes) -> tuple[str, int]:
    """Extract text and page count from a PDF, raising ScannedPDFError if image-only."""
    try:
        doc = pymupdf.open(stream=file_bytes, filetype="pdf")
    except Exception as exc:
        raise CorruptedFileError(f"Unable to open PDF document: {exc}") from exc

    try:
        if doc.is_encrypted:
            raise CorruptedFileError(
                "This PDF is password-protected/encrypted. Please upload an unlocked PDF."
            )

        page_count = len(doc)
        if page_count == 0:
            raise EmptyDocumentError("PDF contains 0 pages.")

        page_texts: list[str] = []
        total_images = 0

        for page in doc:
            page_texts.append(page.get_text("text") or "")
            total_images += len(page.get_images())

        full_text = "\n\n".join(page_texts).strip()
        non_ws_chars = len(re.sub(r"\s+", "", full_text))

        if non_ws_chars < MIN_READABLE_CHARS:
            if total_images > 0:
                raise ScannedPDFError(
                    "This PDF appears to be a scanned image without selectable text. "
                    "Please upload a text-based PDF/DOCX or run OCR first."
                )
            raise EmptyDocumentError(
                "PDF contains too little readable text to parse as a resume."
            )

        return full_text, page_count
    finally:
        doc.close()


def extract_text_from_docx(file_bytes: bytes) -> tuple[str, int]:
    """Extract text from both paragraphs AND tables in a DOCX resume."""
    try:
        doc = Document(io.BytesIO(file_bytes))
    except (zipfile.BadZipFile, PackageNotFoundError, Exception) as exc:
        raise CorruptedFileError(f"Unable to open DOCX document: {exc}") from exc

    blocks: list[str] = []

    # 1. Standard body paragraphs
    for para in doc.paragraphs:
        text = para.text.strip()
        if text:
            blocks.append(text)

    # 2. Table cells (many modern DOCX resume templates use layout tables!)
    for table in doc.tables:
        for row in table.rows:
            seen_cells: list[str] = []
            for cell in row.cells:
                cell_text = cell.text.strip()
                # Avoid duplicate consecutive text caused by horizontally merged cells
                if cell_text and (not seen_cells or seen_cells[-1] != cell_text):
                    seen_cells.append(cell_text)
            if seen_cells:
                blocks.append(" | ".join(seen_cells))

    full_text = "\n".join(blocks).strip()
    non_ws_chars = len(re.sub(r"\s+", "", full_text))
    if non_ws_chars < MIN_READABLE_CHARS:
        raise EmptyDocumentError("DOCX contains too little readable text to parse as a resume.")

    # DOCX doesn't store fixed rendered pages; estimate ~3000 chars per page
    estimated_pages = max(1, (len(full_text) // 3000) + 1)
    return full_text, estimated_pages


def extract_text_from_txt(file_bytes: bytes) -> tuple[str, int]:
    """Decode plain-text resume bytes safely (UTF-8 with Latin-1 fallback)."""
    try:
        text = file_bytes.decode("utf-8")
    except UnicodeDecodeError:
        text = file_bytes.decode("latin-1", errors="replace")

    text = text.strip()
    if len(re.sub(r"\s+", "", text)) < MIN_READABLE_CHARS:
        raise EmptyDocumentError("Text file contains too little readable content.")
    return text, 1


def clean_resume_text(raw_text: str) -> str:
    """Normalize unicode, bullet glyphs, hyphenated line-wraps, and whitespace
    while preserving line breaks needed for section detection.
    """
    text = unicodedata.normalize("NFKC", raw_text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    # Rejoin words broken across lines with a hyphen (e.g., "classifi-\ncation" -> "classification")
    text = re.sub(r"([A-Za-z])-\n([A-Za-z])", r"\1\2", text)

    # Standardize varied bullet symbols to "- "
    text = re.sub(r"^[ \t]*[•●▪◦‣\*][ \t]+", "- ", text, flags=re.MULTILINE)

    # Tidy spaces on each line without collapsing line breaks
    cleaned_lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n")]
    text = "\n".join(cleaned_lines)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def identify_sections(cleaned_text: str) -> dict[str, str]:
    """Split cleaned resume text into canonical sections using heading heuristics."""
    sections: dict[str, list[str]] = {"header": []}
    current_section = "header"

    for line in cleaned_text.split("\n"):
        stripped = line.strip()
        # Normalize potential heading: lowercase, strip trailing colons/punctuation
        candidate_heading = re.sub(r"[:\-–—|_]+$", "", stripped).strip().lower()

        if candidate_heading in _HEADING_LOOKUP and len(stripped) <= 45:
            current_section = _HEADING_LOOKUP[candidate_heading]
            sections.setdefault(current_section, [])
        else:
            sections.setdefault(current_section, []).append(line)

    # Join non-empty sections cleanly
    return {
        name: "\n".join(lines).strip()
        for name, lines in sections.items()
        if "\n".join(lines).strip()
    }


def _load_taxonomy_entries(taxonomy_path: Path | None = None) -> list[dict]:
    """Load canonical skills and aliases from Phase 3's skill_taxonomy.json if available."""
    path = taxonomy_path or (PROJECT_ROOT / "data" / "processed" / "skill_taxonomy.json")
    if not path.exists():
        return []
    data = json.loads(path.read_text(encoding="utf-8"))
    return data.get("skills", [])


def extract_skills(
    skills_section_text: str,
    full_text: str,
    taxonomy_path: Path | None = None,
) -> list[str]:
    """Extract skills from the Skills section AND scan full text against our skill taxonomy."""
    found: list[str] = []
    seen_lower: set[str] = set()

    def _add_skill(skill_name: str) -> None:
        cleaned = skill_name.strip(" -•|;:,.")
        if not cleaned or len(cleaned) > 50:
            return
        key = cleaned.lower()
        if key not in seen_lower:
            seen_lower.add(key)
            found.append(cleaned)

    # 1. Parse explicit Skills section (handles "Languages: Python, SQL" and bullet/comma lists)
    if skills_section_text:
        for line in skills_section_text.split("\n"):
            line = line.lstrip("- ").strip()
            if not line:
                continue
            # Remove optional category prefix like "Frameworks: PyTorch, FastAPI"
            if ":" in line:
                prefix, rest = line.split(":", 1)
                if len(prefix.split()) <= 3:
                    line = rest
            parts = re.split(r"[,|;/•]", line)
            for part in parts:
                _add_skill(part)

    # 2. Scan the entire resume against our curated taxonomy so skills in Experience/Projects aren't missed
    taxonomy = _load_taxonomy_entries(taxonomy_path)
    for entry in taxonomy:
        canonical = entry["canonical"]
        terms = [canonical, *entry.get("aliases", [])]
        for term in terms:
            # (?<!\w) and (?!\w) work safely even for special-char skills like C++ or Node.js
            pattern = re.compile(rf"(?<!\w){re.escape(term)}(?!\w)", re.IGNORECASE)
            if pattern.search(full_text):
                _add_skill(canonical)
                break

    return found


def _merge_year_intervals(intervals: list[tuple[int, int]]) -> float:
    """Merge overlapping (start_year, end_year) spans so parallel jobs aren't double-counted."""
    if not intervals:
        return 0.0
    sorted_spans = sorted(intervals, key=lambda x: x[0])
    merged: list[list[int]] = [[sorted_spans[0][0], sorted_spans[0][1]]]
    for start, end in sorted_spans[1:]:
        if start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return float(sum(max(0, end - start) for start, end in merged))


def _extract_year_span(text: str) -> tuple[str, tuple[int, int] | None]:
    """Find a date range in a line and return (raw_match, (start_year, end_year))."""
    match = YEAR_RANGE_RE.search(text)
    if not match:
        return "", None
    start_year = int(match.group("start"))
    end_raw = match.group("end")
    end_year = datetime.now().year if not end_raw.isdigit() else int(end_raw)
    if end_year < start_year:
        end_year = start_year
    return match.group(0), (start_year, end_year)


def extract_experience(experience_text: str) -> tuple[list[ExperienceEntry], float]:
    """Parse work experience entries and estimate non-overlapping total years."""
    if not experience_text:
        return [], 0.0

    entries: list[ExperienceEntry] = []
    intervals: list[tuple[int, int]] = []
    current_lines: list[str] = []

    def _flush_block(lines: list[str]) -> None:
        if not lines:
            return
        header = lines[0]
        bullets = [ln.lstrip("- ").strip() for ln in lines[1:] if ln.strip()]

        duration, span = _extract_year_span(header)
        years_est = 0.0
        if span:
            intervals.append(span)
            years_est = float(max(0, span[1] - span[0]))

        # Strip parenthesized date range to isolate "Role — Company"
        header_clean = re.sub(r"\([^)]*\)", "", header)
        if duration:
            header_clean = header_clean.replace(duration, "")
        header_clean = header_clean.strip(" -–—|,")

        # Split role and organization on common separators
        parts = re.split(r"\s+(?:—|–|-|\||at|@)\s+", header_clean, maxsplit=1)
        role = parts[0].strip() if parts else header_clean
        organization = parts[1].strip() if len(parts) > 1 else ""

        entries.append(
            ExperienceEntry(
                role=role,
                organization=organization,
                duration=duration,
                years_estimate=years_est,
                bullets=bullets,
                raw_text="\n".join(lines),
            )
        )

    for line in experience_text.split("\n"):
        stripped = line.strip()
        if not stripped:
            _flush_block(current_lines)
            current_lines = []
            continue

        # A non-bullet line with a date range starts a new experience block even without a blank line
        if current_lines and not stripped.startswith("- ") and YEAR_RANGE_RE.search(stripped):
            _flush_block(current_lines)
            current_lines = [stripped]
        else:
            current_lines.append(stripped)

    _flush_block(current_lines)
    total_years = _merge_year_intervals(intervals)
    return entries, total_years


def extract_projects(projects_text: str, known_skills: list[str]) -> list[ProjectEntry]:
    """Parse project entries and tag which known skills appear in each project."""
    if not projects_text:
        return []

    projects: list[ProjectEntry] = []
    blocks: list[list[str]] = []
    current: list[str] = []

    for line in projects_text.split("\n"):
        stripped = line.strip()
        if not stripped:
            if current:
                blocks.append(current)
                current = []
            continue
        # Single-line "Project Name: Description" starts a new block
        if current and not stripped.startswith("- ") and ":" in stripped:
            blocks.append(current)
            current = [stripped]
        else:
            current.append(stripped)
    if current:
        blocks.append(current)

    for block in blocks:
        raw_block = "\n".join(block)
        first_line = block[0].lstrip("- ").strip()

        if ":" in first_line and len(first_line.split(":", 1)[0]) <= 80:
            name, first_desc = first_line.split(":", 1)
            desc_parts = [first_desc.strip()] + [ln.lstrip("- ").strip() for ln in block[1:]]
        else:
            name = first_line
            desc_parts = [ln.lstrip("- ").strip() for ln in block[1:]]

        description = " ".join(p for p in desc_parts if p).strip()

        # Detect which known skills are evidenced inside this project
        detected_tech = [
            skill
            for skill in known_skills
            if re.search(rf"(?<!\w){re.escape(skill)}(?!\w)", raw_block, re.IGNORECASE)
        ]

        projects.append(
            ProjectEntry(
                name=name.strip(),
                description=description,
                technologies=detected_tech,
                raw_text=raw_block,
            )
        )

    return projects


def extract_education(education_text: str) -> list[EducationEntry]:
    """Parse education entries (degree, institution, and graduation date range)."""
    if not education_text:
        return []

    entries: list[EducationEntry] = []
    for line in education_text.split("\n"):
        stripped = line.lstrip("- ").strip()
        if not stripped:
            continue

        duration, _ = _extract_year_span(stripped)
        clean_line = re.sub(r"\([^)]*\)", "", stripped)
        if duration:
            clean_line = clean_line.replace(duration, "")
        clean_line = clean_line.strip(" -–—|,")

        parts = re.split(r"\s+(?:—|–|-|\|)\s+", clean_line, maxsplit=1)
        degree = parts[0].strip() if parts else clean_line
        institution = parts[1].strip() if len(parts) > 1 else ""

        # If a standalone line follows the degree line (e.g., university on line 2), attach it
        if entries and not DEGREE_HINT_RE.search(stripped) and not entries[-1].institution:
            entries[-1].institution = clean_line
            entries[-1].raw_text += f"\n{stripped}"
            if duration and not entries[-1].duration:
                entries[-1].duration = duration
            continue

        entries.append(
            EducationEntry(
                degree=degree,
                institution=institution,
                duration=duration,
                raw_text=stripped,
            )
        )

    return entries


def extract_certifications(cert_text: str) -> list[str]:
    """Extract individual certification names from the Certifications section."""
    if not cert_text:
        return []
    certs: list[str] = []
    for line in cert_text.split("\n"):
        item = line.lstrip("- ").strip()
        if item and item not in certs:
            certs.append(item)
    return certs


def parse_resume_bytes(
    file_bytes: bytes,
    filename: str,
    max_size_mb: int | None = None,
    taxonomy_path: Path | None = None,
) -> ParsedResume:
    """Main entry point for parsing uploaded resume bytes (ideal for Streamlit)."""
    limit_mb = max_size_mb if max_size_mb is not None else get_settings().max_upload_size_mb
    file_type = validate_resume_file(filename=filename, file_bytes=file_bytes, max_size_mb=limit_mb)

    if file_type == "pdf":
        raw_text, page_count = extract_text_from_pdf(file_bytes)
    elif file_type == "docx":
        raw_text, page_count = extract_text_from_docx(file_bytes)
    else:
        raw_text, page_count = extract_text_from_txt(file_bytes)

    cleaned_text = clean_resume_text(raw_text)
    sections = identify_sections(cleaned_text)

    warnings: list[str] = []
    if "skills" not in sections:
        warnings.append("No explicit 'Skills' section heading detected; relied on taxonomy scan.")
    if "experience" not in sections:
        warnings.append("No explicit 'Experience' section heading detected.")
    if "education" not in sections:
        warnings.append("No explicit 'Education' section heading detected.")

    skills = extract_skills(sections.get("skills", ""), cleaned_text, taxonomy_path=taxonomy_path)
    experience, total_years = extract_experience(sections.get("experience", ""))
    projects = extract_projects(sections.get("projects", ""), known_skills=skills)
    education = extract_education(sections.get("education", ""))
    certifications = extract_certifications(sections.get("certifications", ""))

    resume_hash = hashlib.sha256(cleaned_text.encode("utf-8")).hexdigest()[:12]

    return ParsedResume(
        resume_id=f"res_{resume_hash}",
        source_filename=Path(filename).name,
        file_type=file_type,
        page_count=page_count,
        raw_text=raw_text,
        cleaned_text=cleaned_text,
        sections=sections,
        skills=skills,
        experience=experience,
        total_experience_years=total_years,
        projects=projects,
        education=education,
        certifications=certifications,
        warnings=warnings,
    )


def parse_resume_file(
    file_path: Path | str,
    max_size_mb: int | None = None,
    taxonomy_path: Path | None = None,
) -> ParsedResume:
    """Convenience wrapper to parse a resume stored on disk."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Resume file not found: {path}")
    return parse_resume_bytes(
        file_bytes=path.read_bytes(),
        filename=path.name,
        max_size_mb=max_size_mb,
        taxonomy_path=taxonomy_path,
    )