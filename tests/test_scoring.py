"""Phase 10 unit tests for the deterministic explainable scoring engine."""

from __future__ import annotations

import pytest

from modules.embeddings import EmbeddingService
from modules.job_analyzer import analyze_job_description
from modules.resume_parser import parse_resume_bytes
from modules.scoring_engine import (
    compute_match_score,
    rescale_similarity,
    score_qualification_component,
)
from schemas.matching import ScoringWeights

ML_RESUME = """
CANDIDATE A
SUMMARY
Machine Learning Engineer building NLP and RAG systems with Python, PyTorch, and transformers.

SKILLS
Python, PyTorch, scikit-learn, ChromaDB, SQL, PostgreSQL, FastAPI, Docker

EXPERIENCE
ML Engineer - SynthLabs Inc. (2022 - 2025)
- Developed a multi-class text classification application using BERT transformers achieving 0.91 F1.
- Built a Retrieval-Augmented Generation (RAG) prototype indexing 40,000 policy documents in ChromaDB.
- Deployed inference APIs using FastAPI and Docker containers.

PROJECTS
Explainable Document Search Engine: Combined BM25 lexical search with dense sentence embeddings in ChromaDB and Python.

EDUCATION
B.S. in Computer Science - State Technical University (2018 - 2022)
""".encode("utf-8")

FE_RESUME = """
CANDIDATE C
SUMMARY
Frontend Engineer building responsive React SPAs.

SKILLS
React, TypeScript, JavaScript, HTML, CSS, Jest, Git

EXPERIENCE
Frontend Engineer - WebCraft Studio (2021 - 2025)
- Built a React component library serving 50,000 monthly active users.
- Improved Core Web Vitals LCP via code splitting and lazy loading.

EDUCATION
B.A. in Interactive Media - City College (2017 - 2021)
""".encode("utf-8")

NLP_JD = """
Job Title: Applied NLP & RAG Engineer
Experience Required: 2+ years in machine learning or applied AI.
Education: Bachelor's degree in Computer Science, Data Science, or related quantitative field.

Required Skills:
- Python and SQL
- Natural Language Processing
- RAG pipelines and Vector Databases
- Docker and FastAPI

Preferred Skills:
- Kubernetes
- AWS

Responsibilities:
- Design, evaluate, and deploy explainable document retrieval and LLM workflows.
"""


def test_scoring_weights_must_sum_to_one() -> None:
    w = ScoringWeights()
    assert w.skill + w.experience + w.project + w.qualification == pytest.approx(1.0)

    with pytest.raises(ValueError, match="sum to 1.0"):
        ScoringWeights(skill=0.50, experience=0.30, project=0.20, qualification=0.20)


def test_rescale_similarity_clips_properly() -> None:
    assert rescale_similarity(0.30, low_floor=0.48, high_ceil=0.80) == 0.0
    assert rescale_similarity(0.64, low_floor=0.48, high_ceil=0.80) == pytest.approx(0.5)
    assert rescale_similarity(0.95, low_floor=0.48, high_ceil=0.80) == 1.0


def test_scoring_is_reproducible_and_separates_strong_vs_weak_match() -> None:
    embedder = EmbeddingService()
    job = analyze_job_description(NLP_JD, use_llm=False)
    res_ml = parse_resume_bytes(ML_RESUME, filename="ml.txt")
    res_fe = parse_resume_bytes(FE_RESUME, filename="fe.txt")

    report_ml_1 = compute_match_score(res_ml, job, embedder=embedder)
    report_ml_2 = compute_match_score(res_ml, job, embedder=embedder)
    report_fe = compute_match_score(res_fe, job, embedder=embedder)

    # 100% deterministic & reproducible
    assert report_ml_1.overall_score == report_ml_2.overall_score
    assert report_ml_1.model_dump() == report_ml_2.model_dump()

    # Strong match scores much higher than unrelated frontend profile
    assert report_ml_1.overall_score >= 70.0
    assert report_fe.overall_score <= 25.0
    assert report_ml_1.overall_score > report_fe.overall_score + 45.0

    # Preferred missing skills separated from required missing skills
    assert report_ml_1.missing_required_skills == []
    assert "AWS" in report_ml_1.missing_preferred_skills
    assert "Docker -> Kubernetes" in report_ml_1.transferable_skills

    # Evidence & disclaimer always attached
    assert len(report_ml_1.components["skill"].evidence_quotes) >= 1
    assert "not a hiring probability" in report_ml_1.score_disclaimer.lower()


def test_missing_jd_education_renormalizes_weights_cleanly() -> None:
    embedder = EmbeddingService()
    jd_no_edu = """
    Job Title: Python Backend Developer
    Experience Required: 1+ years in backend development.

    Required Skills:
    - Python
    - FastAPI
    - Docker

    Responsibilities:
    - Build and deploy REST APIs in Docker.
    """
    job = analyze_job_description(jd_no_edu, use_llm=False)
    res_ml = parse_resume_bytes(ML_RESUME, filename="ml.txt")

    qual = score_qualification_component(res_ml, job)
    assert qual.applicable is False

    report = compute_match_score(res_ml, job, embedder=embedder)
    eff_sum = sum(c.effective_weight for c in report.components.values())
    assert eff_sum == pytest.approx(1.0, abs=1e-3)
    assert report.components["qualification"].effective_weight == 0.0
    assert report.components["skill"].effective_weight > 0.40  # redistributed!

