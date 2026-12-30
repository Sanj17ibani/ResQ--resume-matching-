#for comparison of BM25 and vector  vs Hybrid vs Hybrid + Rerank

"""Interactive Phase 8 demo: compare all 4 retrieval strategies and run Hybrid RAG with citations."""

from __future__ import annotations

from config.settings import PROJECT_ROOT
from modules.rag_pipeline import HybridRAGPipeline
from modules.resume_parser import parse_resume_file
from modules.vector_store import ResumeVectorStore


def _print_hits(label: str, hits: list) -> None:
    print(f"\n  [{label}]")
    if not hits:
        print("    (no matching chunks)")
        return
    for rank, h in enumerate(hits, start=1):
        snippet = h.text.replace("\n", " ").strip()[:85]
        print(f"    #{rank} score={h.score:.4f} | {h.chunk_id} | {snippet}...")


def main() -> None:
    store = ResumeVectorStore(collection_name="resq_demo_collection")
    pipeline = HybridRAGPipeline(vector_store=store)

    pdf_path = PROJECT_ROOT / "data" / "raw" / "sample_resumes" / "candidate_a_ml_engineer.pdf"
    docx_path = PROJECT_ROOT / "data" / "raw" / "sample_resumes" / "candidate_b_data_analyst.docx"

    res_a = parse_resume_file(pdf_path)
    res_b = parse_resume_file(docx_path)
    pipeline.ingest_resume(res_a)
    pipeline.ingest_resume(res_b)

    query = "Experience in Natural Language Processing using FastAPI and Docker"

    print("=" * 78)
    print(f"RETRIEVAL COMPARISON QUERY: '{query}'")
    print("=" * 78)
    print("Note: Passing --no-rerank? Edit include_reranker below if you want instant offline run.")

    comparison = pipeline.retriever.compare_methods(
        query=query,
        top_k=3,
        include_reranker=True,  # First run downloads ~90 MB ms-marco-MiniLM-L-6-v2 once
    )
    _print_hits("1. Keyword Search (BM25)", comparison.bm25)
    _print_hits("2. Semantic Search (Vector / ChromaDB)", comparison.vector)
    _print_hits("3. Hybrid Search (BM25 + Vector via RRF)", comparison.hybrid)
    _print_hits("4. Hybrid + Cross-Encoder Reranking", comparison.reranked)

    print("\n" + "=" * 78)
    print("END-TO-END HYBRID RAG RESPONSE (WITH SOURCE CITATIONS)")
    print("=" * 78)
    rag_res = pipeline.query_evidence(
        query="Does the candidate have RAG or hybrid search project experience?",
        resume_id=res_a.resume_id,
        mode="hybrid",
        top_k=3,
        use_llm=False,  # Change to True once your GEMINI_API_KEY is set in .env!
    )
    print(rag_res.answer)
    print("\nVerified Citations  :", rag_res.verified_citation_ids)
    print("Unverified Citations:", rag_res.unverified_citation_ids)
    print("Disclaimer          :", rag_res.score_disclaimer)


if __name__ == "__main__":
    main()