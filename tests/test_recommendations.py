"""Phase 12 offline unit tests for the Ethical AI Recommendation Engine."""

from __future__ import annotations

from types import SimpleNamespace

from modules.llm_client import GeminiClient
from modules.recommendation_engine import (
    generate_recommendations,
    get_learning_resources,
    recommend_job_roles,
)
from modules.resume_parser import parse_resume_bytes
from schemas.matching import (
    RecommendationLLMPayload,
    SkillGapItem,
    SkillGapReport,
)

ANALYST_RESUME = """
CANDIDATE B
SKILLS
Python, Pandas, MySQL, SQL, Plotly, Streamlit, scikit-learn

EXPERIENCE
Junior Data Analyst - RetailMetrics Co. (2023 - 2025)
- Wrote complex MySQL joins to track weekly customer retention across 120 stores.
- Created an internal Streamlit KPI dashboard for regional managers.

PROJECTS
E-Commerce Cohort Tracker: Automated CSV cleaning and Plotly visualizations in Python.

EDUCATION
B.Sc. in Statistics - Metro University (2020 - 2023)
""".encode("utf-8")


def _sample_gap_report(resume_id: str) -> SkillGapReport:
    gaps = [
        SkillGapItem(
            skill="Docker",
            importance="required",
            category="missing",
            priority="high",
            explanation="No Docker evidence.",
            recommended_action="Learn Docker basics.",
        ),
        SkillGapItem(
            skill="PostgreSQL",
            importance="required",
            category="transferable",
            priority="medium",
            matched_candidate_skill="MySQL",
            explanation="Transferable from MySQL.",
            recommended_action="Bridge MySQL to PostgreSQL.",
        ),
    ]
    return SkillGapReport(
        resume_id=resume_id,
        job_id="job_test",
        job_title="Python Backend Engineer",
        matched_skills=[],
        transferable_skills=[gaps[1]],
        missing_skills=[gaps[0]],
        recommended_skills_to_learn=gaps,
        coverage_summary="1 missing, 1 transferable.",
    )


def test_deterministic_recommendations_separate_rewrites_and_future_steps() -> None:
    resume = parse_resume_bytes(ANALYST_RESUME, filename="analyst.txt")
    gap_report = _sample_gap_report(resume.resume_id)
    report = generate_recommendations(resume, gap_report, use_llm=False)

    assert report.generation_method == "deterministic_fallback"
    assert len(report.existing_experience_rewrites) >= 2
    assert len(report.new_skills_or_projects_to_learn) == 2

    # Every rewrite must keep the exact original text for auditing
    assert any("MySQL joins" in rw.original_text for rw in report.existing_experience_rewrites)
    # Every future project must warn not to list before completing
    assert all("not yet on resume" in s.resume_note.lower() for s in report.new_skills_or_projects_to_learn)
    assert "never fabricates" in report.integrity_notice.lower()


def test_curated_learning_resources_and_role_recommendations() -> None:
    resume = parse_resume_bytes(ANALYST_RESUME, filename="analyst.txt")
    gap_report = _sample_gap_report(resume.resume_id)

    resources = get_learning_resources(gap_report.recommended_skills_to_learn)
    assert {r.skill for r in resources} == {"Docker", "PostgreSQL"}
    assert all(r.url.startswith("https://") for r in resources)

    roles = recommend_job_roles(resume, top_k=3)
    assert len(roles) == 3
    # Data Analyst / BI Engineer should outrank Frontend or MLOps for this candidate!
    assert roles[0].role_title == "Data Analyst / BI Engineer"
    assert roles[0].alignment_score >= roles[1].alignment_score >= roles[2].alignment_score


def test_gemini_structured_recommendations_via_mock_client() -> None:
    resume = parse_resume_bytes(ANALYST_RESUME, filename="analyst.txt")
    gap_report = _sample_gap_report(resume.resume_id)

    payload_json = RecommendationLLMPayload(
        existing_experience_rewrites=[],
        new_skills_or_projects_to_learn=[],
        overall_coaching_note="Mock Gemini coaching note.",
    ).model_dump_json()

    fake_ix = SimpleNamespace(
        output_text=payload_json,
        usage=SimpleNamespace(
            total_input_tokens=100,
            total_output_tokens=40,
            total_thought_tokens=0,
            total_cached_tokens=0,
            total_tokens=140,
        ),
    )
    mock_sdk = SimpleNamespace(interactions=SimpleNamespace(create=lambda **_kw: fake_ix))
    client = GeminiClient(client_override=mock_sdk, sleep_fn=lambda _: None)

    report = generate_recommendations(resume, gap_report, use_llm=True, llm_client=client)
    assert report.generation_method == "llm_gemini"
    assert report.overall_coaching_note == "Mock Gemini coaching note."
    assert len(report.learning_resources) >= 2
    assert len(report.recommended_roles) >= 1


def test_llm_failure_falls_back_gracefully() -> None:
    resume = parse_resume_bytes(ANALYST_RESUME, filename="analyst.txt")
    gap_report = _sample_gap_report(resume.resume_id)

    def _fail(**_kw: object) -> object:
        raise RuntimeError("401 API key not valid")

    mock_sdk = SimpleNamespace(interactions=SimpleNamespace(create=_fail))
    client = GeminiClient(client_override=mock_sdk, sleep_fn=lambda _: None)

    report = generate_recommendations(resume, gap_report, use_llm=True, llm_client=client)
    assert report.generation_method == "deterministic_fallback"
    assert len(report.warnings) >= 1
    assert len(report.new_skills_or_projects_to_learn) == 2