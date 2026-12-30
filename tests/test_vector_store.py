
"""Phase 7 unit tests for section-aware chunking and ChromaDB ResumeVectorStore."""

from __future__ import annotations

from pathlib import Path

from modules.embeddings import EmbeddingService
from modules.resume_parser import parse_resume_bytes
from modules.vector_store import ResumeVectorStore, chunk_parsed_resume

RESUME_ML_V1 = """
CANDIDATE A
SUMMARY
ML Engineer building NLP and RAG pipelines in Python.

SKILLS
Python, PyTorch, ChromaDB, Docker, FastAPI

EXPERIENCE
ML Engineer — SynthLabs (2022 - 2025)
- Built a text classification pipeline using BERT transformers achieving 0.91 F1.
- Deployed FastAPI microservices inside Docker containers.

PROJECTS
Hybrid Document Search: Combined BM25 with sentence embeddings in ChromaDB to cut latency by 35%.

EDUCATION
B.S. in Computer Science — State Tech (2018 - 2022)
""".encode("utf-8")

RESUME_ANALYST = """
CANDIDATE B
SUMMARY
Data Analyst focused on MySQL analytics and Streamlit KPI dashboards.

SKILLS
Python, Pandas, MySQL, Plotly, Streamlit

EXPERIENCE
Data Analyst — RetailMetrics (2023 - 2025)
- Wrote MySQL window functions tracking weekly store retention.
- Built executive dashboards in Streamlit and Plotly.

EDUCATION
B.Sc. in Statistics — Metro University (2020 - 2023)
""".encode("utf-8")


def test_section_aware_chunking_assigns_deterministic_ids() -> None:
    parsed = parse_resume_bytes(RESUME_ML_V1, filename="ml_v1.txt")
    chunks = chunk_parsed_resume(parsed, max_chunk_chars=300)

    assert len(chunks) >= 4
    sections = {c.section for c in chunks}
    assert {"summary", "skills", "experience", "projects", "education"}.issubset(sections)
    for c in chunks:
        assert c.chunk_id.startswith(f"{parsed.resume_id}__{c.section}__")
        assert c.metadata["section"] == c.section


def test_index_persist_search_and_metadata_filtering(tmp_path: Path) -> None:
    db_dir = tmp_path / "chroma_test"
    embedder = EmbeddingService()

    res_a = parse_resume_bytes(RESUME_ML_V1, filename="ml.txt")
    res_b = parse_resume_bytes(RESUME_ANALYST, filename="analyst.txt")

    store = ResumeVectorStore(persist_dir=db_dir, collection_name="test_resumes", embedder=embedder)
    info_a = store.index_resume(res_a)
    info_b = store.index_resume(res_b)

    assert info_a["status"] == "indexed"
    assert info_b["status"] == "indexed"
    total_chunks = store.count()
    assert total_chunks == info_a["chunks_indexed"] + info_b["chunks_indexed"]

    # Re-open a brand-new client pointing to the SAME directory to prove real disk persistence!
    reloaded = ResumeVectorStore(persist_dir=db_dir, collection_name="test_resumes", embedder=embedder)
    assert reloaded.count() == total_chunks
    assert set(reloaded.list_indexed_resumes()) == {res_a.resume_id, res_b.resume_id}

    # Semantic search should rank ML candidate's NLP/BERT chunk first
    hits = reloaded.search("Natural Language Processing with transformer models", top_k=2)
    assert len(hits) == 2
    assert hits[0].resume_id == res_a.resume_id
    assert hits[0].score > 0.5

    # Compound metadata filter ($and): ONLY Candidate A's `projects` section
    proj_hits = reloaded.search(
        query="hybrid document search BM25",
        top_k=5,
        resume_id=res_a.resume_id,
        section="projects",
    )
    assert len(proj_hits) >= 1
    assert all(h.resume_id == res_a.resume_id and h.section == "projects" for h in proj_hits)
    assert "BM25" in proj_hits[0].text


def test_duplicate_skip_update_no_orphans_and_delete(tmp_path: Path) -> None:
    db_dir = tmp_path / "chroma_dedup"
    embedder = EmbeddingService()
    store = ResumeVectorStore(persist_dir=db_dir, collection_name="test_dedup", embedder=embedder)

    res_v1 = parse_resume_bytes(RESUME_ML_V1, filename="ml.txt")

    first = store.index_resume(res_v1)
    second = store.index_resume(res_v1)
    assert first["status"] == "indexed"
    assert second["status"] == "unchanged"
    assert store.count() == first["chunks_indexed"]

    # Simulate an UPDATE to the same resume_id with fewer sections -> old orphan chunks must be removed!
    res_v2 = res_v1.model_copy(
        update={
            "cleaned_text": "SKILLS\nPython, Docker",
            "sections": {"skills": "Python, Docker"},
        }
    )
    updated = store.index_resume(res_v2, replace_existing=True)
    assert updated["status"] == "updated"
    assert updated["chunks_indexed"] == 1
    assert updated["old_chunks_removed"] == first["chunks_indexed"]
    assert store.count() == 1

    # Verify clean deletion (Phase 16 privacy requirement)
    removed = store.delete_resume(res_v1.resume_id)
    assert removed == 1
    assert store.count() == 0