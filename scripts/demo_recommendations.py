"""Interactive Phase 12 demo: ethical rewrites vs. future projects, resources & role matches."""

from __future__ import annotations

import json

from config.settings import PROJECT_ROOT
from modules.embeddings import EmbeddingService
from modules.job_analyzer import analyze_job_description
from modules.recommendation_engine import generate_recommendations
from modules.resume_parser import parse_resume_bytes
from modules.scoring_engine import compute_match_score
from modules.skill_extractor import SkillTaxonomy
from modules.skill_gap_analyzer import analyze_skill_gaps


def main() -> None:
    eval_path = PROJECT_ROOT / "data" / "evaluation" / "eval_pairs.json"
    eval_pairs = json.loads(eval_path.read_text(encoding="utf-8"))

    # Use eval_005: Data Analyst -> Applied NLP & RAG Engineer (great upskilling showcase!)
    pair = eval_pairs[4]
    embedder = EmbeddingService()
    taxonomy = SkillTaxonomy()

    resume = parse_resume_bytes(pair["resume_text"].encode("utf-8"), filename="candidate_b.txt")
    job = analyze_job_description(pair["job_text"], use_llm=False)
    breakdown = compute_match_score(resume, job, taxonomy=taxonomy, embedder=embedder)
    gap_report = analyze_skill_gaps(resume, job, breakdown, taxonomy=taxonomy)
    recs = generate_recommendations(resume, gap_report, use_llm=False, taxonomy=taxonomy)

    print("=" * 80)
    print(f"ResQ RECOMMENDATIONS | Target Role: {recs.target_role} | Mode: {recs.generation_method}")
    print("=" * 80)
    print(f"Coaching Note: {recs.overall_coaching_note}")

    print("\n--- 1. EXISTING EXPERIENCE & PROJECT REWRITES (Facts Already on Resume) ---")
    for rw in recs.existing_experience_rewrites:
        print(f"  [{rw.source_type.upper()}] Original : {rw.original_text}")
        print(f"         Rewrite  : {rw.suggested_rewrite}")
        print(f"         Why      : {rw.why_better}\n")

    print("--- 2. NEW SKILLS & PORTFOLIO PROJECTS TO BUILD (Future Steps) ---")
    for s in recs.new_skills_or_projects_to_learn:
        print(f"  [{s.priority.upper():<6}] {s.title} (gap: {s.target_gap_skill} | {s.suggestion_type})")
        print(f"           {s.description}")
        print(f"           Note: {s.resume_note}\n")

    print("--- 3. VERIFIED FREE LEARNING RESOURCES ---")
    for lr in recs.learning_resources:
        print(f"  - {lr.skill}: {lr.resource_title} ({lr.provider}) -> {lr.url}")

    print("\n--- 4. SUITABLE JOB-ROLE RECOMMENDATIONS (From Your Current Profile) ---")
    for r in recs.recommended_roles:
        print(f"  {r.alignment_score:5.1f}/100 | {r.role_title} ({r.level})")
        print(f"             {r.rationale}")


if __name__ == "__main__":
    main()