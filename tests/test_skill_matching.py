"""Phase 6 unit tests for NLP preprocessing, taxonomy normalization, and semantic skill matching."""

from __future__ import annotations

import numpy as np
import pytest

from modules.embeddings import EmbeddingService, cosine_similarity
from modules.skill_extractor import (
    SkillTaxonomy,
    match_skills,
    preprocess_text_spacy,
    split_into_sentences,
)


def test_spacy_preprocessing_and_sentence_splitting() -> None:
    text = (
        "- Developed text classification applications using transformer models.\n"
        "- Built REST APIs with FastAPI and Docker."
    )
    lemmas = preprocess_text_spacy(text)
    assert "develop" in lemmas
    assert "transformer" in lemmas
    assert "model" in lemmas

    sentences = split_into_sentences(text)
    assert len(sentences) == 2
    assert "transformer models" in sentences[0]


def test_cosine_similarity_math() -> None:
    a = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    b = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    c = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    z = np.array([0.0, 0.0, 0.0], dtype=np.float32)

    assert cosine_similarity(a, b) == pytest.approx(1.0)
    assert cosine_similarity(a, c) == pytest.approx(0.0)
    assert cosine_similarity(a, -a) == pytest.approx(-1.0)
    assert cosine_similarity(a, z) == 0.0


def test_skill_taxonomy_normalization_synonyms_and_siblings() -> None:
    tax = SkillTaxonomy()

    assert tax.normalize("python3") == "Python"
    assert tax.normalize("NLP") == "Natural Language Processing"
    assert tax.normalize("postgres") == "PostgreSQL"
    assert tax.normalize("k8s") == "Kubernetes"
    assert tax.normalize("ChromaDB") == "Vector Databases"

    assert tax.are_synonyms("NLP", "Natural Language Processing") is True
    assert tax.are_synonyms("PostgreSQL", "MySQL") is False

    assert tax.is_transferable_sibling("PostgreSQL", "MySQL") is True
    assert tax.is_transferable_sibling("Kubernetes", "Docker") is True
    assert tax.is_transferable_sibling("Python", "Docker") is False


def test_transferable_guardrail_prevents_mysql_postgresql_false_match() -> None:
    """MySQL must be classified as transferable (never exact/semantic) for a PostgreSQL requirement."""
    results = match_skills(
        job_skills=["PostgreSQL", "Kubernetes", "Python"],
        candidate_skills=["python3", "MySQL", "Docker"],
        resume_text="Built Python ETL jobs writing MySQL queries and running inside Docker.",
        embedder=EmbeddingService(),
    )
    by_skill = {r.required_skill: r for r in results}

    assert by_skill["Python"].status == "synonym"
    assert by_skill["Python"].match_score == 1.0

    assert by_skill["PostgreSQL"].status == "transferable"
    assert by_skill["PostgreSQL"].matched_candidate_skill == "MySQL"
    assert 0.0 < by_skill["PostgreSQL"].match_score < 1.0

    assert by_skill["Kubernetes"].status == "transferable"
    assert by_skill["Kubernetes"].matched_candidate_skill == "Docker"


def test_semantic_matching_detects_nlp_from_transformer_project() -> None:
    """Prompt's core semantic demo: NLP requirement matched via transformer text-classification sentence."""
    embedder = EmbeddingService()
    resume_text = (
        "Developed a text classification application using transformer models.\n"
        "Managed basic spreadsheet reports."
    )
    results = match_skills(
        job_skills=["Natural Language Processing", "AWS"],
        candidate_skills=["Python"],
        resume_text=resume_text,
        embedder=embedder,
        semantic_threshold=0.58,
    )
    by_skill = {r.required_skill: r for r in results}

    nlp_res = by_skill["Natural Language Processing"]
    assert nlp_res.status == "semantic"
    assert "text classification" in nlp_res.evidence_quote.lower()
    assert nlp_res.semantic_similarity is not None and nlp_res.semantic_similarity >= 0.58

    # Tool-only skill with no evidence must remain missing
    assert by_skill["AWS"].status == "missing"
    assert by_skill["AWS"].match_score == 0.0