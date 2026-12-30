"""Phase 11 unit tests for explainable Skill Gap Analysis."""

from __future__ import annotations

from modules.job_analyzer import analyze_job_description
from modules.resume_parser import parse_resume_bytes
from modules.skill_gap_analyzer import analyze_skill_gaps, link_project_evidence
from schemas.matching import MatchScoreBreakdown, ScoringWeights, SkillMatchResult

ANALYST_RESUME = """
CANDIDATE B
SUMMARY
Data Analyst with MySQL, Python, and Streamlit experience.

SKILLS
Python, MySQL, SQL, scikit-learn, Streamlit

PROJECTS
Churn Prediction Dashboard: Built a Python and scikit-learn churn classifier visualized in Streamlit.

EDUCATION
B.Sc. in Statistics - Metro University (2020 - 2023)
""".encode("utf-8")

DS_JD = """
Job Title: Junior Data Scientist
Required Skills:
- Python
- PostgreSQL
- Machine Learning
- Docker

Preferred Skills:
- AWS
"""


def test_gap_buckets_priorities_and_project_evidence() -> None:
    resume = parse_resume_bytes(ANALYST_RESUME, filename="analyst.txt")
    job = analyze_job_description(DS_JD, use_llm=False)

    # Synthetic SkillMatchResults covering ALL 4 categories cleanly without loading an embedding model!
    synthetic_matches = [
        SkillMatchResult(
            required_skill="Python",
            canonical_skill="Python",
            importance="required",
            status="exact",
            match_score=1.0,
            matched_candidate_skill="Python",
            evidence_quote="Listed in skills: Python",
            explanation="Exact match.",
        ),
        SkillMatchResult(
            required_skill="PostgreSQL",
            canonical_skill="PostgreSQL",
            importance="required",
            status="transferable",
            match_score=0.60,
            matched_candidate_skill="MySQL",
            evidence_quote="Used MySQL queries.",
            explanation="Transferable sibling.",
        ),
        SkillMatchResult(
            required_skill="Machine Learning",
            canonical_skill="Machine Learning",
            importance="required",
            status="semantic",
            match_score=0.67,
            semantic_similarity=0.67,
            evidence_quote="Built a churn classifier in scikit-learn.",
            explanation="Moderate semantic evidence.",
        ),
        SkillMatchResult(
            required_skill="Docker",
            canonical_skill="Docker",
            importance="required",
            status="missing",
            match_score=0.0,
            explanation="No Docker evidence.",
        ),
        SkillMatchResult(
            required_skill="AWS",
            canonical_skill="AWS",
            importance="preferred",
            status="missing",
            match_score=0.0,
            explanation="No AWS evidence.",
        ),
    ]

    breakdown = MatchScoreBreakdown(
        resume_id=resume.resume_id,
        job_id=job.job_id,
        overall_score=55.0,
        alignment_band="Moderate Documented Alignment",
        weights_used=ScoringWeights(),
        components={},
        skill_matches=synthetic_matches,
    )

    report = analyze_skill_gaps(resume, job, breakdown)

    assert [g.skill for g in report.matched_skills] == ["Python"]
    assert [g.skill for g in report.transferable_skills] == ["PostgreSQL"]
    assert [g.skill for g in report.partial_skills] == ["Machine Learning"]
    assert {g.skill for g in report.missing_skills} == {"Docker", "AWS"}

    # Priority ordering: high (Docker) BEFORE medium (ML, PostgreSQL) BEFORE low (AWS)
    ordered_skills = [g.skill for g in report.recommended_skills_to_learn]
    assert ordered_skills[0] == "Docker"
    assert set(ordered_skills[1:3]) == {"Machine Learning", "PostgreSQL"}
    assert ordered_skills[-1] == "AWS"

    # Project evidence links Python to Churn Prediction Dashboard
    assert len(report.project_evidence) == 1
    assert report.project_evidence[0].project_name == "Churn Prediction Dashboard"
    assert "Python" in report.project_evidence[0].evidenced_job_skills

    # Ethical wording & disclaimer present
    assert "not evidenced" in report.disclaimer.lower()
    assert "before adding" in report.missing_skills[0].recommended_action.lower()


def test_link_project_evidence_empty_when_no_projects() -> None:
    no_proj_resume = parse_resume_bytes(
        b"SKILLS\nPython, SQL\nEDUCATION\nB.S. Computer Science - State U (2019 - 2023)",
        filename="noproj.txt",
    )
    job = analyze_job_description(DS_JD, use_llm=False)
    from modules.skill_extractor import SkillTaxonomy

    assert link_project_evidence(no_proj_resume, job, SkillTaxonomy()) == []