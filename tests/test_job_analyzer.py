"""Phase 5 unit tests for Job Description Analyzer and LLM output validation."""

from __future__ import annotations

import json

import pytest

from config.settings import PROJECT_ROOT
from modules.job_analyzer import analyze_job_description, validate_llm_job_json

SAMPLE_NLP_JD = """
Job Title: Applied NLP & RAG Engineer
Experience Required: 2+ years in machine learning or applied AI.
Education: Bachelor's degree in Computer Science, Data Science, or related quantitative field.

Required Skills:
- Strong proficiency in Python and SQL
- Experience in Natural Language Processing and transformer models
- Hands-on experience with RAG pipelines and Vector Databases
- Containerization with Docker and REST API development (FastAPI preferred)

Preferred Skills:
- Kubernetes orchestration
- AWS cloud deployment experience

Responsibilities:
- Design, evaluate, and deploy explainable document retrieval and LLM workflows.
- Collaborate with product teams to measure retrieval accuracy and reduce hallucinations.
"""

SAMPLE_DS_JD = """
Job Title: Junior Data Scientist
Experience Required: 1-3 years in analytics or data science.
Education: Bachelor's degree in Statistics, Computer Science, Mathematics, or equivalent.

Required Skills:
- Python (Pandas, scikit-learn)
- PostgreSQL and SQL analytics
- Data visualization and stakeholder communication

Preferred Skills:
- Natural Language Processing
- Docker and cloud deployment (AWS)

Responsibilities:
- Build predictive churn and forecasting models and present findings via dashboards.
"""


def test_rule_based_nlp_job_extraction() -> None:
    parsed = analyze_job_description(SAMPLE_NLP_JD, use_llm=False)

    assert parsed.job_id.startswith("job_")
    assert parsed.extraction_method == "rule_based"
    assert parsed.job_title == "Applied NLP & RAG Engineer"

    # Required vs. Preferred separation
    req_lower = {s.lower() for s in parsed.required_skills}
    pref_lower = {s.lower() for s in parsed.preferred_skills}
    assert {"python", "sql", "natural language processing", "rag", "vector databases", "docker", "fastapi"}.issubset(req_lower)
    assert {"kubernetes", "aws"}.issubset(pref_lower)
    assert req_lower.isdisjoint(pref_lower)

    # Experience, Education, Responsibilities, Soft Skills
    assert parsed.experience_requirement.min_years == 2.0
    assert parsed.experience_requirement.max_years is None
    assert len(parsed.educational_qualifications) >= 1
    assert "Computer Science" in parsed.educational_qualifications[0]
    assert len(parsed.responsibilities) == 2
    assert "Collaboration" in parsed.soft_skills
    assert len(parsed.technical_requirements) == 4


def test_rule_based_data_scientist_experience_range() -> None:
    parsed = analyze_job_description(SAMPLE_DS_JD, use_llm=False)

    assert parsed.job_title == "Junior Data Scientist"
    assert parsed.experience_requirement.min_years == 1.0
    assert parsed.experience_requirement.max_years == 3.0
    assert "PostgreSQL" in parsed.required_skills
    assert "Communication" in parsed.soft_skills
    assert "Stakeholder Management" in parsed.soft_skills


def test_validate_llm_job_json_cleans_fences_overlaps_and_bounds() -> None:
    """Simulated messy LLM JSON output must be sanitized and validated cleanly."""
    messy_llm_output = """```json
    {
      "job_title": "  ML Engineer  ",
      "required_skills": ["Python", "python", "Docker", ""],
      "preferred_skills": ["Docker", "AWS", "Kubernetes"],
      "educational_qualifications": ["B.S. in Computer Science"],
      "experience_requirement": {"min_years": 5, "max_years": 3, "raw_text": "3-5 years"},
      "responsibilities": ["Build RAG pipelines"],
      "technical_requirements": ["Production Python"],
      "soft_skills": ["Collaboration"]
    }
    ```"""
    validated = validate_llm_job_json(messy_llm_output)

    assert validated.job_title == "ML Engineer"
    # Duplicates & empty strings removed
    assert validated.required_skills == ["Python", "Docker"]
    # Overlap fixed: Docker removed from preferred because it's already required!
    assert validated.preferred_skills == ["AWS", "Kubernetes"]
    # Inverted years swapped automatically (5, 3 -> 3, 5)
    assert validated.experience_requirement.min_years == 3.0
    assert validated.experience_requirement.max_years == 5.0


def test_validate_llm_job_json_rejects_malformed_or_invalid_types() -> None:
    with pytest.raises(ValueError, match="Pydantic schema validation"):
        validate_llm_job_json("{not valid json")

    with pytest.raises(ValueError, match="Pydantic schema validation"):
        validate_llm_job_json('{"job_title": "Dev", "experience_requirement": {"min_years": -5}}')


def test_use_llm_falls_back_gracefully_without_real_key(monkeypatch: pytest.MonkeyPatch) -> None:
    """When Gemini fails or no key is configured, analyzer falls back instead of crashing."""
    monkeypatch.setattr(
        "modules.job_analyzer._extract_job_with_gemini",
        lambda _text: (_ for _ in ()).throw(RuntimeError("Simulated API unavailable")),
    )
    parsed = analyze_job_description(SAMPLE_NLP_JD, use_llm=True)

    assert parsed.extraction_method == "hybrid_fallback"
    assert len(parsed.warnings) >= 1
    assert "Python" in parsed.required_skills


def test_short_job_description_rejected() -> None:
    with pytest.raises(ValueError, match="too short"):
        analyze_job_description("Hiring dev")


def test_analyze_phase3_synthetic_jobs_file() -> None:
    """Smoke test against Phase 3's generated data/processed/jobs_clean.jsonl."""
    jobs_path = PROJECT_ROOT / "data" / "processed" / "jobs_clean.jsonl"
    assert jobs_path.exists()
    jobs = [json.loads(ln) for ln in jobs_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(jobs) >= 2
    for job in jobs:
        parsed = analyze_job_description(job["text"], use_llm=False)
        assert parsed.job_title != "Untitled Role"
        assert len(parsed.required_skills) >= 3