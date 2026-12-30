"""Pydantic v2 schemas and semantic validators for structured Job Descriptions."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, model_validator


def _dedupe_clean_list(items: list[str]) -> list[str]:
    """Strip whitespace, drop blanks, and deduplicate strings case-insensitively."""
    cleaned: list[str] = []
    seen: set[str] = set()
    for item in items:
        val = item.strip(" -•|;:,")
        if not val:
            continue
        key = val.lower()
        if key not in seen:
            seen.add(key)
            cleaned.append(val)
    return cleaned


class ExperienceRequirement(BaseModel):
    """Structured years-of-experience requirement from a job description."""

    min_years: float | None = Field(default=None, ge=0.0, le=40.0)
    max_years: float | None = Field(default=None, ge=0.0, le=40.0)
    raw_text: str = Field(default="", description="Original phrasing, e.g. '2+ years in ML'")

    @model_validator(mode="after")
    def validate_year_bounds(self) -> ExperienceRequirement:
        """Ensure max_years is never less than min_years (guards against LLM typos)."""
        if (
            self.min_years is not None
            and self.max_years is not None
            and self.max_years < self.min_years
        ):
            self.min_years, self.max_years = self.max_years, self.min_years
        return self


class JobExtractionPayload(BaseModel):
    """Core structured fields extracted from a job description (used as LLM schema too)."""

    job_title: str = Field(default="Untitled Role", description="Primary job title")
    required_skills: list[str] = Field(
        default_factory=list,
        description="Must-have technical/domain skills explicitly required",
    )
    preferred_skills: list[str] = Field(
        default_factory=list,
        description="Nice-to-have, bonus, or preferred skills",
    )
    educational_qualifications: list[str] = Field(
        default_factory=list,
        description="Required or preferred degrees, fields of study, or certifications",
    )
    experience_requirement: ExperienceRequirement = Field(
        default_factory=ExperienceRequirement,
        description="Required years and domain of work experience",
    )
    responsibilities: list[str] = Field(
        default_factory=list,
        description="Core day-to-day duties and deliverables",
    )
    technical_requirements: list[str] = Field(
        default_factory=list,
        description="Detailed technical requirement statements from the JD",
    )
    soft_skills: list[str] = Field(
        default_factory=list,
        description="Interpersonal and workplace skills (e.g., Communication, Collaboration)",
    )

    @model_validator(mode="after")
    def sanitize_and_resolve_overlaps(self) -> JobExtractionPayload:
        """Clean lists and guarantee no skill appears in BOTH required and preferred."""
        self.job_title = self.job_title.strip() or "Untitled Role"
        self.required_skills = _dedupe_clean_list(self.required_skills)
        self.preferred_skills = _dedupe_clean_list(self.preferred_skills)
        self.educational_qualifications = _dedupe_clean_list(self.educational_qualifications)
        self.responsibilities = _dedupe_clean_list(self.responsibilities)
        self.technical_requirements = _dedupe_clean_list(self.technical_requirements)
        self.soft_skills = _dedupe_clean_list(self.soft_skills)

        # Business rule: if a skill is required, remove it from preferred_skills
        req_lower = {s.lower() for s in self.required_skills}
        self.preferred_skills = [
            s for s in self.preferred_skills if s.lower() not in req_lower
        ]
        return self


class ParsedJobDescription(JobExtractionPayload):
    """Full analyzed job description with provenance, raw text, and extraction metadata."""

    job_id: str = Field(..., description="Deterministic content hash ID")
    raw_text: str = Field(..., description="Original unmodified job description text")
    cleaned_text: str = Field(..., description="Normalized text used for NLP & retrieval")
    extraction_method: Literal["rule_based", "llm_gemini", "hybrid_fallback"] = Field(
        default="rule_based"
    )
    warnings: list[str] = Field(default_factory=list)