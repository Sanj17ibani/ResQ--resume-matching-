"""Pydantic data models representing a structured, parsed candidate resume."""

from __future__ import annotations

from pydantic import BaseModel, Field


class ExperienceEntry(BaseModel):
    """A single work experience position extracted from a resume."""

    role: str = Field(default="", description="Job title or role name")
    organization: str = Field(default="", description="Company or organization name")
    duration: str = Field(default="", description="Raw date string, e.g., '2022 - 2025'")
    years_estimate: float = Field(default=0.0, ge=0.0, description="Estimated years in this role")
    bullets: list[str] = Field(default_factory=list, description="Responsibility / achievement bullets")
    raw_text: str = Field(default="", description="Original text block for traceability")


class ProjectEntry(BaseModel):
    """A single academic, personal, or professional project."""

    name: str = Field(default="", description="Project title")
    description: str = Field(default="", description="Project summary and details")
    technologies: list[str] = Field(default_factory=list, description="Skills/tools detected in project")
    raw_text: str = Field(default="", description="Original text block for traceability")


class EducationEntry(BaseModel):
    """A single educational qualification."""

    degree: str = Field(default="", description="Degree or credential title")
    institution: str = Field(default="", description="University, college, or school name")
    duration: str = Field(default="", description="Graduation year or date range")
    raw_text: str = Field(default="", description="Original line for traceability")


class ParsedResume(BaseModel):
    """Complete structured representation of a parsed resume."""

    resume_id: str = Field(..., description="Deterministic content hash ID")
    source_filename: str = Field(..., description="Original uploaded filename")
    file_type: str = Field(..., description="Normalized file extension: pdf | docx | txt")
    page_count: int = Field(default=1, ge=1)

    raw_text: str = Field(..., description="Unmodified extracted text")
    cleaned_text: str = Field(..., description="Normalized, cleaned text preserving line breaks")
    sections: dict[str, str] = Field(
        default_factory=dict,
        description="Text grouped by canonical section name (summary, skills, experience, etc.)",
    )

    skills: list[str] = Field(default_factory=list)
    experience: list[ExperienceEntry] = Field(default_factory=list)
    total_experience_years: float = Field(default=0.0, ge=0.0)
    projects: list[ProjectEntry] = Field(default_factory=list)
    education: list[EducationEntry] = Field(default_factory=list)
    certifications: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(
        default_factory=list,
        description="Non-fatal parsing notes (e.g., missing explicit section headers)",
    )
