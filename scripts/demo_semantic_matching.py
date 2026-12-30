"""Interactive Phase 6 demonstration of NLP semantic matching and sibling guardrails."""

from __future__ import annotations

from modules.embeddings import EmbeddingService
from modules.skill_extractor import SkillTaxonomy, match_skills, preprocess_text_spacy


def main() -> None:
    embedder = EmbeddingService()
    taxonomy = SkillTaxonomy()

    print("=" * 75)
    print("DEMO 1: Semantic Recognition Without Exact Keywords")
    print("=" * 75)
    jd_req = "Experience in Natural Language Processing."
    resume_ev = "Developed a text classification application using transformer models."
    unrelated = "Managed weekly store inventory and retail floor scheduling."

    sim_related = embedder.similarity(jd_req, resume_ev)
    sim_unrelated = embedder.similarity(jd_req, unrelated)

    print(f"Job Requirement : {jd_req}")
    print(f"Resume Evidence : {resume_ev}")
    print(f"spaCy Lemmas    : {preprocess_text_spacy(resume_ev)}")
    print(f"Cosine Sim (NLP vs Transformer Text Clf) : {sim_related:.4f}  <-- High semantic alignment!")
    print(f"Cosine Sim (NLP vs Retail Scheduling)    : {sim_unrelated:.4f}  <-- Low alignment")

    print("\n" + "=" * 75)
    print("DEMO 2: Guarding Against False Equivalence (MySQL vs PostgreSQL)")
    print("=" * 75)
    sim_db = embedder.similarity("PostgreSQL", "MySQL")
    print(f"Raw Embedding Cosine Sim ('PostgreSQL' vs 'MySQL') : {sim_db:.4f}  <-- Dangerously high!")
    db_matches = match_skills(
        job_skills=["PostgreSQL"],
        candidate_skills=["MySQL", "SQL"],
        resume_text="Wrote complex MySQL joins and window functions across 120 stores.",
        taxonomy=taxonomy,
        embedder=embedder,
    )
    m = db_matches[0]
    print(f"ResQ Classification : status={m.status.upper()} | credit={m.match_score}")
    print(f"ResQ Explanation    : {m.explanation}")

    print("\n" + "=" * 75)
    print("DEMO 3: End-to-End 4-Stage Skill Matching (Candidate A vs NLP Role)")
    print("=" * 75)
    candidate_resume = (
        "Developed a multi-class text classification application using transformer models (BERT).\n"
        "Built a retrieval-augmented generation prototype indexing 40,000 documents in ChromaDB.\n"
        "Deployed inference APIs using FastAPI and Docker containers."
    )
    results = match_skills(
        job_skills=["Python", "Natural Language Processing", "Vector Databases", "Kubernetes", "AWS"],
        candidate_skills=["python3", "ChromaDB", "Docker", "FastAPI"],
        resume_text=candidate_resume,
        taxonomy=taxonomy,
        embedder=embedder,
    )
    for r in results:
        print(f"- {r.required_skill:<28} | {r.status:<12} | score={r.match_score:.2f} | {r.explanation}")


if __name__ == "__main__":
    main()