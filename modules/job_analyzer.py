#for processing Job Descriptor, rule based stuctured extraction

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from config.settings import PROJECT_ROOT, get_settings
from schemas.job import(ExperienceRequirement,JobExtractionPayload,ParsedJobDescription)

MIN_JD_CHARS = 30
JD_SECTION_MAP: dict[str, list[str]] = {
    "required": [
        "required skills",
        "requirements",
        "minimum qualifications",
        "must-have skills",
        "must have",
        "what you bring",
        "basic qualifications",
        "qualifications",
        "technical requirements",
    ],
    "preferred": [
        "preferred skills",
        "preferred qualifications",
        "nice to have",
        "nice-to-have",
        "bonus skills",
        "plus",
        "good to have",
    ],
    "responsibilities": [
        "responsibilities",
        "key responsibilities",
        "what you'll do",
        "what you will do",
        "role responsibilities",
        "duties",
        "job duties",
    ],
    "education": [
        "education",
        "educational qualifications",
        "academic requirements",
    ],
    "experience": [
        "experience",
        "experience required",
        "work experience",
    ],
    "soft_skills": [
        "soft skills",
        "interpersonal skills",
        "core competencies",
    ],
}

_JD_HEADING_LOOKUP: dict[str, str] = {
    alias: canonical
    for canonical, aliases in JD_SECTION_MAP.items()
    for alias in aliases
}

SOFT_SKILLS_LEXICON: dict[str, list[str]] = {
    "Communication": ["communication", "communicate", "presenting", "present findings"],
    "Collaboration": ["collaborate", "collaboration", "teamwork", "cross-functional", "team player"],
    "Stakeholder Management": ["stakeholder", "stakeholders", "client-facing"],
    "Problem Solving": ["problem solving", "problem-solving", "analytical thinking", "critical thinking"],
    "Leadership": ["leadership", "lead teams", "mentoring", "mentor"],
    "Adaptability": ["adaptability", "fast-paced", "self-starter", "ownership"],
    "Time Management": ["time management", "prioritization", "deadlines"],
}

EXTRA_TECH_SKILLS: list[str] = [
    "Pandas",
    "NumPy",
    "Transformers",
    "REST APIs",
    "Git",
    "CI/CD",
    "Linux",
    "Data Visualization",
    "Machine Learning",
    "Deep Learning",
    "Plotly",
    "Tableau",
    "Power BI",
    "Spark",
    "Airflow",
    "MLOps",
]

EXP_RANGE_RE = re.compile(
    r"(?:(?:minimum|at\s+least|min\.?)\s+)?(?P<min>\d+(?:\.\d+)?)\s*"
    r"(?:(?:-|–|—|to)\s*(?P<max>\d+(?:\.\d+)?)|(?P<plus>\+))?\s*"
    r"years?(?:\s+of)?(?:\s+[^\n.;]{0,60})?",
    re.IGNORECASE,
)

DEGREE_LINE_RE = re.compile(
    r"\b(?:Bachelor(?:'s)?|Master(?:'s)?|Ph\.?D\.?|B\.?S\.?c?|B\.?Tech|M\.?S\.?c?|MBA|degree)\b",
    re.IGNORECASE,
)

def clean_jd_text(raw_text: str) -> str:
    """Normalize unicode, bullet symbols, and whitespace while keeping line structure."""
    text = unicodedata.normalize("NFKC", raw_text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"^[ \t]*[•●▪◦‣\*][ \t]+", "- ", text, flags=re.MULTILINE)
    lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in text.split("\n")]
    text = "\n".join(lines)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()

def _load_taxonomy_entries(taxonomy_path: Path | None = None) -> list[dict[str, Any]]:
    path = taxonomy_path or (PROJECT_ROOT / "data" / "processed" / "skill_taxonomy.json")
    if not path.exists():
        return []
    return json.loads(path.read_text(encoding="utf-8")).get("skills", [])

def _extract_skills_from_text(text: str, taxonomy: list[dict[str, Any]]) -> list[str]:
    """Scan a JD section for canonical skills using taxonomy aliases + supplemental tech terms."""
    if not text:
        return []

    found: list[str] = []
    seen_lower: set[str] = set()

    def _add(name: str) -> None:
        key = name.lower()
        if key not in seen_lower:
            seen_lower.add(key)
            found.append(name)

    for entry in taxonomy:
        canonical = entry["canonical"]
        terms = [canonical, *entry.get("aliases", [])]
        for term in terms:
            if re.search(rf"(?<!\w){re.escape(term)}(?!\w)", text, re.IGNORECASE):
                _add(canonical)
                break

    for extra in EXTRA_TECH_SKILLS:
        if re.search(rf"(?<!\w){re.escape(extra)}(?!\w)", text, re.IGNORECASE):
            _add(extra)

    return found

def _split_jd_sections(cleaned_text: str) -> dict[str, list[str]]:
    """Split a job description into canonical sections based on heading lines."""
    sections: dict[str, list[str]] = {"header": []}
    current = "header"

    for line in cleaned_text.split("\n"):
        stripped = line.strip()
        if not stripped:
            continue

        # Handle inline labeled lines like "Education: Bachelor's in CS"
        if ":" in stripped and not stripped.startswith("- "):
            label, rest = stripped.split(":", 1)
            norm_label = label.strip().lower()
            if norm_label in _JD_HEADING_LOOKUP:
                section_name = _JD_HEADING_LOOKUP[norm_label]
                if rest.strip():
                    sections.setdefault(section_name, []).append(rest.strip())
                else:
                    current = section_name
                    sections.setdefault(current, [])
                continue

        candidate = re.sub(r"[:\-–—|_]+$", "", stripped).strip().lower()
        if candidate in _JD_HEADING_LOOKUP and len(stripped) <= 50:
            current = _JD_HEADING_LOOKUP[candidate]
            sections.setdefault(current, [])
        else:
            sections.setdefault(current, []).append(stripped)

    return sections

def _extract_job_title(cleaned_text: str) -> str:
    """Extract job title from an explicit label or the first concise header line."""
    for line in cleaned_text.split("\n")[:8]:
        stripped = line.strip()
        if not stripped:
            continue
        match = re.match(
            r"^(?:job\s+title|position|role|title)\s*[:\-–—]\s*(.+)$",
            stripped,
            re.IGNORECASE,
        )
        if match:
            return match.group(1).strip()

    # Fallback: use the first short non-bullet line
    for line in cleaned_text.split("\n")[:4]:
        stripped = line.strip()
        if stripped and not stripped.startswith("- ") and len(stripped) <= 80:
            return stripped
    return "Untitled Role"

def _extract_experience_req(cleaned_text: str, exp_lines: list[str]) -> ExperienceRequirement:
    """Parse min/max years of experience from the Experience section or full JD."""
    search_pool = "\n".join(exp_lines) if exp_lines else cleaned_text
    match = EXP_RANGE_RE.search(search_pool)
    if not match and exp_lines:
        match = EXP_RANGE_RE.search(cleaned_text)

    if not match:
        return ExperienceRequirement(
            min_years=None,
            max_years=None,
            raw_text=" ".join(exp_lines).strip(),
        )

    min_y = float(match.group("min"))
    max_y = float(match.group("max")) if match.group("max") else None
    raw_phrase = match.group(0).strip(" .,:;")
    return ExperienceRequirement(min_years=min_y, max_years=max_y, raw_text=raw_phrase)


def _extract_soft_skills(cleaned_text: str) -> list[str]:
    """Identify soft skills mentioned anywhere in the job description."""
    found: list[str] = []
    for canonical, cues in SOFT_SKILLS_LEXICON.items():
        for cue in cues:
            if re.search(rf"(?<!\w){re.escape(cue)}(?!\w)", cleaned_text, re.IGNORECASE):
                found.append(canonical)
                break
    return found


def extract_job_rule_based(
    cleaned_text: str,
    taxonomy_path: Path | None = None,
) -> JobExtractionPayload:
    """Deterministic offline Job Description extractor."""
    taxonomy = _load_taxonomy_entries(taxonomy_path)
    sections = _split_jd_sections(cleaned_text)

    job_title = _extract_job_title(cleaned_text)
    required_block = "\n".join(sections.get("required", []))
    preferred_block = "\n".join(sections.get("preferred", []))

    # Extract skills per section; if no explicit required section exists, scan the whole JD
    required_skills = _extract_skills_from_text(
        required_block if required_block else cleaned_text, taxonomy
    )
    preferred_skills = _extract_skills_from_text(preferred_block, taxonomy)

    # Technical requirement bullets from the Required section
    tech_requirements = [
        ln.lstrip("- ").strip()
        for ln in sections.get("required", [])
        if ln.lstrip("- ").strip()
    ]

    # Responsibilities
    responsibilities = [
        ln.lstrip("- ").strip()
        for ln in sections.get("responsibilities", [])
        if ln.lstrip("- ").strip()
    ]

    # Educational qualifications (from explicit Education lines + degree hints elsewhere)
    edu_lines = [ln.lstrip("- ").strip() for ln in sections.get("education", []) if ln.strip()]
    if not edu_lines:
        for line in cleaned_text.split("\n"):
            if DEGREE_LINE_RE.search(line):
                edu_lines.append(line.lstrip("- ").strip())

    exp_req = _extract_experience_req(cleaned_text, sections.get("experience", []))
    soft_skills = _extract_soft_skills(cleaned_text)

    return JobExtractionPayload(
        job_title=job_title,
        required_skills=required_skills,
        preferred_skills=preferred_skills,
        educational_qualifications=edu_lines,
        experience_requirement=exp_req,
        responsibilities=responsibilities,
        technical_requirements=tech_requirements,
        soft_skills=soft_skills,
    )


def validate_llm_job_json(raw_json_text: str) -> JobExtractionPayload:
    """Strictly validate raw JSON text returned by an LLM against JobExtractionPayload.

    Handles accidental markdown code fences (```json ... ```), enforces Pydantic types,
    and runs all semantic validators (deduplication, overlap removal, year bounds).
    """
    cleaned = raw_json_text.strip()
    # Strip optional markdown code fences if a model wraps JSON in ```json ... ```
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned).strip()

    try:
        return JobExtractionPayload.model_validate_json(cleaned)
    except ValidationError as exc:
        raise ValueError(f"LLM output failed Pydantic schema validation: {exc}") from exc


def _extract_job_with_gemini(cleaned_text: str) -> JobExtractionPayload:
    """Call Google Gemini Interactions API with strict JSON Schema structured output."""
    from google import genai  # Lazy import keeps offline rule-based usage fast

    settings = get_settings()
    if not settings.has_valid_gemini_key:
        raise RuntimeError("No valid GEMINI_API_KEY configured in .env.")

    prompt_path = PROJECT_ROOT / "prompts" / "job_analysis.txt"
    template = prompt_path.read_text(encoding="utf-8")
    prompt = template.format(job_text=cleaned_text)

    client = genai.Client(api_key=settings.gemini_api_key)
    interaction = client.interactions.create(
        model=settings.gemini_extraction_model,
        input=prompt,
        response_format={
            "type": "text",
            "mime_type": "application/json",
            "schema": JobExtractionPayload.model_json_schema(),
        },
    )

    output_text = getattr(interaction, "output_text", "") or ""
    if not output_text.strip():
        raise ValueError("Gemini returned an empty response for job analysis.")

    return validate_llm_job_json(output_text)


def analyze_job_description(
    raw_text: str,
    use_llm: bool = False,
    taxonomy_path: Path | None = None,
) -> ParsedJobDescription:
    """Analyze a raw job description string into a validated ParsedJobDescription.

    Args:
        raw_text: Pasted or loaded job description text.
        use_llm: If True, attempts Gemini structured extraction first, falling back
                 gracefully to deterministic rule-based extraction on any error.
        taxonomy_path: Optional custom path to skill_taxonomy.json.
    """
    if not isinstance(raw_text, str) or len(re.sub(r"\s+", "", raw_text)) < MIN_JD_CHARS:
        raise ValueError(
            f"Job description is too short (minimum {MIN_JD_CHARS} non-whitespace characters)."
        )

    cleaned_text = clean_jd_text(raw_text)
    warnings: list[str] = []
    extraction_method = "rule_based"

    if use_llm:
        try:
            payload = _extract_job_with_gemini(cleaned_text)
            extraction_method = "llm_gemini"
        except Exception as exc:
            warnings.append(
                f"Gemini extraction unavailable ({exc.__class__.__name__}: {exc}); "
                "used deterministic rule-based fallback."
            )
            payload = extract_job_rule_based(cleaned_text, taxonomy_path=taxonomy_path)
            extraction_method = "hybrid_fallback"
    else:
        payload = extract_job_rule_based(cleaned_text, taxonomy_path=taxonomy_path)

    if not payload.required_skills:
        warnings.append("No explicit required skills detected; verify the job description text.")

    job_hash = hashlib.sha256(cleaned_text.encode("utf-8")).hexdigest()[:12]

    return ParsedJobDescription(
        job_id=f"job_{job_hash}",
        raw_text=raw_text,
        cleaned_text=cleaned_text,
        extraction_method=extraction_method,
        warnings=warnings,
        **payload.model_dump(),
    )

