
"""Interactive Phase 7 demo: ChromaDB indexing, deduplication, and metadata-filtered search."""

from __future__ import annotations

from config.settings import PROJECT_ROOT
from modules.resume_parser import parse_resume_file
from modules.vector_store import ResumeVectorStore


def main() -> None:
    store = ResumeVectorStore(collection_name="resq_demo_collection")

    pdf_path = PROJECT_ROOT / "data" / "raw" / "sample_resumes" / "candidate_a_ml_engineer.pdf"
    docx_path = PROJECT_ROOT / "data" / "raw" / "sample_resumes" / "candidate_b_data_analyst.docx"

    res_a = parse_resume_file(pdf_path)
    res_b = parse_resume_file(docx_path)

    print("=" * 72)
    print("1. INDEXING RESUMES INTO CHROMADB")
    print("=" * 72)
    print("Candidate A (1st run):", store.index_resume(res_a))
    print("Candidate A (2nd run):", store.index_resume(res_a), " <-- Duplicate safely skipped!")
    print("Candidate B (1st run):", store.index_resume(res_b))
    print(f"Total stored chunks : {store.count()}")
    print(f"Indexed resume IDs  : {store.list_indexed_resumes()}")

    print("\n" + "=" * 72)
    print("2. UNFILTERED SEMANTIC SEARCH: 'Natural Language Processing and transformers'")
    print("=" * 72)
    hits = store.search("Experience in Natural Language Processing and transformers", top_k=3)
    for h in hits:
        preview = h.text.replace("\n", " ")[:95]
        print(f"  score={h.score:.4f} | {h.chunk_id} | {preview}...")

    print("\n" + "=" * 72)
    print("3. METADATA-FILTERED SEARCH: Candidate A + section='projects'")
    print("=" * 72)
    proj_hits = store.search(
        query="hybrid search embeddings latency",
        top_k=3,
        resume_id=res_a.resume_id,
        section="projects",
    )
    for h in proj_hits:
        print(f"  score={h.score:.4f} | section={h.section} | {h.text}")


if __name__ == "__main__":
    main()