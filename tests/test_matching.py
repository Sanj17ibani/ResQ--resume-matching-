"""Phase 14 end-to-end integration tests for ResQ's MatchingEngine."""

from __future__ import annotations

import json
from pathlib import Path

from modules.embeddings import EmbeddingService
from modules.matching_engine import MatchingEngine
from modules.vector_store import ResumeVectorStore
from utils.helpers import build_json_report, build_markdown_report

ML_RESUME = """
CANDIDATE A
SUMMARY
ML Engineer with 3 years building NLP and RAG pipelines in Python.

SKILLS
Python, PyTorch, scikit-learn, ChromaDB, SQL, PostgreSQL, FastAPI, Docker

EXPERIENCE
ML Engineer - SynthLabs Inc. (2022 - 2025)
- Developed a text classification application using BERT transformers achieving 0.91 F1.
- Built a Retrieval-Augmented Generation (RAG) prototype in ChromaDB.
- Deployed inference APIs using FastAPI and Docker.

PROJECTS
Hybrid Search Engine: Combined BM25 with sentence embeddings in ChromaDB and Python.

EDUCATION
B.S. in Computer Science - State Technical University (2018 - 2022)
""".encode("utf-8")

NLP_JD = """
Job Title: Applied NLP & RAG Engineer
Experience Required: 2+ years in machine learning or applied AI.
Education: Bachelor's degree in Computer Science, Data Science, or related quantitative field.

Required Skills:
- Python and SQL
- Natural Language Processing
- RAG and Vector Databases
- Docker and FastAPI

Preferred Skills:
- Kubernetes
- AWS

Responsibilities:
- Build and evaluate explainable retrieval and LLM systems.
"""


def test_end_to_end_matching_engine_and_exports(tmp_path: Path) -> None:
    embedder = EmbeddingService()
    store = ResumeVectorStore(
        persist_dir=tmp_path / "integration_db",
        collection_name="integration_test",
        embedder=embedder,
    )
    engine = MatchingEngine(vector_store=store, embedder=embedder)

    # Full workflow: bytes -> parse -> analyze JD -> index -> hybrid RAG -> score -> gap -> recs
    resume = engine.parse_resume(ML_RESUME, filename="candidate_a.txt")
    job = engine.analyze_job(NLP_JD, use_llm=False)

    stages: list[tuple[str, float]] = []
    bundle = engine.run_full_analysis(
        resume=resume,
        job=job,
        retrieval_mode="hybrid",
        use_llm=False,
        progress_cb=lambda msg, pct: stages.append((msg, pct)),
    )

    assert bundle.score_breakdown.overall_score >= 70.0
    assert bundle.explanation_rag.sufficient_evidence is True
    assert bundle.explanation_rag.unverified_citation_ids == []
    assert len(bundle.gap_report.matched_skills) >= 5
    assert len(bundle.recommendations.recommended_roles) >= 1
    assert bundle.timings_ms["total_ms"] >= 0.0
    assert stages[-1][1] == 1.0  # progress reached 100%

    # Export validation (JSON + Markdown)
    json_out = build_json_report(bundle)
    parsed_back = json.loads(json_out)
    assert parsed_back["score_breakdown"]["overall_score"] == bundle.score_breakdown.overall_score

    md_out = build_markdown_report(bundle)
    assert "# ResQ — Explainable Resume Match Report" in md_out
    assert "Match Smarter. Grow Further." in md_out
    assert "NOT a hiring probability" in md_out

    # Privacy deletion removes stored chunks cleanly
    deleted = engine.delete_resume_data(resume.resume_id)
    assert deleted >= 1
    assert store.count() == 0