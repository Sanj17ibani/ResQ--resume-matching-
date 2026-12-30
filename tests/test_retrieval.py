"""Phase 8 unit & integration tests for BM25, RRF Hybrid Retrieval, Reranking, and RAG pipeline."""

from __future__ import annotations

from pathlib import Path

from modules.embeddings import EmbeddingService
from modules.rag_pipeline import (
    HybridRAGPipeline,
    build_citations,
    build_context_prompt,
    verify_citations,
)
from modules.resume_parser import parse_resume_bytes
from modules.retriever import (
    BM25Retriever,
    CrossEncoderReranker,
    HybridRetriever,
    reciprocal_rank_fusion,
    tokenize_for_bm25,
)
from modules.vector_store import ResumeVectorStore, chunk_parsed_resume
from schemas.matching import RetrievedChunk

ML_RESUME = """
CANDIDATE A
SUMMARY
ML Engineer experienced with Python, PyTorch, and transformer NLP systems.

SKILLS
Python, PyTorch, ChromaDB, FastAPI, Docker, SQL

EXPERIENCE
ML Engineer — SynthLabs (2022 - 2025)
- Built a text classification pipeline using BERT transformers achieving 0.91 F1.
- Deployed production REST APIs with FastAPI and Docker containers.

PROJECTS
Explainable Hybrid Search: Combined BM25 lexical search with dense embeddings in ChromaDB.
""".encode("utf-8")

ANALYST_RESUME = """
CANDIDATE B
SUMMARY
Data Analyst focused on MySQL reporting and Streamlit dashboards.

SKILLS
Python, Pandas, MySQL, Plotly, Streamlit

EXPERIENCE
Data Analyst — RetailMetrics (2023 - 2025)
- Built weekly sales dashboards using Plotly and Streamlit.
- Wrote MySQL queries and window functions for cohort retention.
""".encode("utf-8")


def test_bm25_tokenizer_preserves_technical_tokens() -> None:
    tokens = tokenize_for_bm25("Experience with C++, Node.js, scikit-learn, and BM25 in production!")
    assert "c++" in tokens
    assert "node.js" in tokens
    assert "scikit-learn" in tokens
    assert "bm25" in tokens
    assert "with" not in tokens  # stopword removed
    assert "experience" not in tokens  # stopword removed


def test_bm25_retriever_excludes_zero_overlap_and_filters_section() -> None:
    parsed = parse_resume_bytes(ML_RESUME, filename="ml.txt")
    chunks = chunk_parsed_resume(parsed)
    bm25 = BM25Retriever(chunks)

    # Exact tool query finds the right chunk
    hits = bm25.search("ChromaDB BM25", top_k=2, section="projects")
    assert len(hits) == 1
    assert hits[0].section == "projects"
    assert hits[0].retrieval_method == "bm25"

    # Completely absent keyword must return ZERO chunks (guards BM25Plus baseline delta!)
    assert bm25.search("Kubernetes Terraform", top_k=5) == []


def test_reciprocal_rank_fusion_boosts_dual_ranked_chunk() -> None:
    c1 = RetrievedChunk(chunk_id="c1", resume_id="r1", section="exp", text="a", score=5.0, retrieval_method="bm25")
    c2 = RetrievedChunk(chunk_id="c2", resume_id="r1", section="proj", text="b", score=4.0, retrieval_method="bm25")
    c3 = RetrievedChunk(chunk_id="c3", resume_id="r1", section="skills", text="c", score=0.9, retrieval_method="vector")

    # c2 appears in BOTH BM25 (#2) and Vector (#1) -> RRF must rank c2 FIRST!
    bm25_list = [c1, c2]
    vector_list = [c2.model_copy(update={"retrieval_method": "vector", "score": 0.95}), c3]

    fused = reciprocal_rank_fusion(bm25_list, vector_list, top_k=3, rrf_k=60, bm25_weight=0.5, vector_weight=0.5)
    assert fused[0].chunk_id == "c2"
    assert fused[0].retrieval_method == "hybrid"
    assert fused[0].score > fused[1].score


def test_cross_encoder_reranker_uses_joint_scores() -> None:
    class MockCrossEncoder:
        def predict(self, pairs: list[tuple[str, str]]) -> list[float]:
            # Deliberately favor the second candidate chunk
            return [-2.0, 4.5]

    candidates = [
        RetrievedChunk(chunk_id="c1", resume_id="r1", section="summary", text="general text", score=0.02, retrieval_method="hybrid"),
        RetrievedChunk(chunk_id="c2", resume_id="r1", section="projects", text="hybrid RAG search", score=0.01, retrieval_method="hybrid"),
    ]
    reranker = CrossEncoderReranker(model=MockCrossEncoder())
    reranked = reranker.rerank("hybrid RAG project", candidates, top_k=2)

    assert reranked[0].chunk_id == "c2"
    assert reranked[0].retrieval_method == "reranked"
    assert 0.9 < reranked[0].score <= 1.0
    assert reranked[1].score < 0.2


def test_citation_verification_catches_hallucinated_ids() -> None:
    chunks = [
        RetrievedChunk(chunk_id="r1__exp__00", resume_id="r1", section="experience", text="Built BERT classifier.", score=0.8, retrieval_method="hybrid"),
        RetrievedChunk(chunk_id="r1__proj__00", resume_id="r1", section="projects", text="Built BM25 + vector search.", score=0.75, retrieval_method="hybrid"),
    ]
    citations = build_citations(chunks)
    prompt = build_context_prompt("NLP experience", citations)
    assert "<evidence_context>" in prompt
    assert "UNTRUSTED DATA" in prompt

    answer = "Candidate built a BERT classifier [E1] and hybrid search [E2], plus Kubernetes [E9]."
    verified, unverified = verify_citations(answer, citations)
    assert verified == ["E1", "E2"]
    assert unverified == ["E9"]


def test_end_to_end_hybrid_rag_pipeline_offline(tmp_path: Path) -> None:
    embedder = EmbeddingService()
    store = ResumeVectorStore(persist_dir=tmp_path / "rag_db", collection_name="test_rag", embedder=embedder)
    pipeline = HybridRAGPipeline(vector_store=store)

    res_a = parse_resume_bytes(ML_RESUME, filename="ml.txt")
    res_b = parse_resume_bytes(ANALYST_RESUME, filename="analyst.txt")
    pipeline.ingest_resume(res_a)
    pipeline.ingest_resume(res_b)

    # Compare bm25, vector, and hybrid without downloading reranker model
    comp = pipeline.retriever.compare_methods(
        query="Natural Language Processing with FastAPI",
        top_k=2,
        include_reranker=False,
    )
    assert len(comp.bm25) >= 1
    assert len(comp.vector) == 2
    assert len(comp.hybrid) >= 1
    assert comp.hybrid[0].resume_id == res_a.resume_id

    # Query Candidate A for evidence
    rag_res = pipeline.query_evidence(
        query="BM25 hybrid search project",
        resume_id=res_a.resume_id,
        mode="hybrid",
        top_k=2,
        use_llm=False,
    )
    assert rag_res.sufficient_evidence is True
    assert rag_res.generation_method == "extractive_fallback"
    assert len(rag_res.verified_citation_ids) >= 1
    assert rag_res.unverified_citation_ids == []

    # Query for absent skill via BM25 -> must explicitly state insufficient evidence!
    missing_res = pipeline.query_evidence(
        query="Kubernetes cluster administration",
        resume_id=res_a.resume_id,
        mode="bm25",
        top_k=2,
        use_llm=False,
    )
    assert missing_res.sufficient_evidence is False
    assert "insufficient evidence" in missing_res.answer.lower()