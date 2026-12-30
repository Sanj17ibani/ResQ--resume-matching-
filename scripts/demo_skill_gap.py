"""Interactive Phase 11 demo: inspect prioritized skill gap reports on eval_pairs.json."""

from __future__ import annotations

import json

from config.settings import PROJECT_ROOT
from modules.embeddings import EmbeddingService
from modules.job_analyzer import analyze_job_description
from modules.resume_parser import parse_resume_bytes
from modules.scoring_engine import compute_match_score
from modules.skill_extractor import SkillTaxonomy
from modules.skill_gap_analyzer import analyze_skill_gaps


def main() -> None:
    eval_path = PROJECT_ROOT / "data" / "evaluation" / "eval_pairs.json"
    eval_pairs = json.loads(eval_path.read_text(encoding="utf-8"))

    embedder = EmbeddingService()
    taxonomy = SkillTaxonomy()

    # Showcase pair 1 (Strong Match + Semantic NLP) and pair 2 (MySQL -> PostgreSQL Transferable Gap)
    for pair in eval_pairs[:2]:
        resume = parse_resume_bytes(
            pair["resume_text"].encode("utf-8"),
            filename=f"{pair['pair_id']}.txt",
        )
        job = analyze_job_description(pair["job_text"], use_llm=False)
        breakdown = compute_match_score(resume, job, taxonomy=taxonomy, embedder=embedder)
        report = analyze_skill_gaps(resume, job, breakdown, taxonomy=taxonomy)

        print("=" * 80)
        print(f"[{pair['pair_id']}] Target Role: {report.job_title}")
        print(f"Summary: {report.coverage_summary}")
        print("=" * 80)

        print(f"\n  Matched ({len(report.matched_skills)}):")
        for g in report.matched_skills:
            print(f"    ✅ {g.skill} ({g.importance})")

        print(f"\n  Partial ({len(report.partial_skills)}):")
        for g in report.partial_skills:
            print(f"    🟡 {g.skill} ({g.importance}) — {g.explanation}")

        print(f"\n  Transferable ({len(report.transferable_skills)}):")
        for g in report.transferable_skills:
            print(f"    🔄 {g.matched_candidate_skill} -> {g.skill} ({g.importance}) | priority={g.priority}")
            print(f"       Action: {g.recommended_action}")

        print(f"\n  Missing ({len(report.missing_skills)}):")
        for g in report.missing_skills:
            print(f"    ❌ {g.skill} ({g.importance}) | priority={g.priority}")

        print(f"\n  Relevant Project Evidence ({len(report.project_evidence)}):")
        for pe in report.project_evidence:
            print(f"    📂 {pe.project_name} -> evidences {pe.evidenced_job_skills}")

        print("\n  Top Recommended Skills to Learn (Ordered):")
        for idx, g in enumerate(report.recommended_skills_to_learn[:5], start=1):
            print(f"    {idx}. [{g.priority.upper():<6}] {g.skill} ({g.category}, {g.importance})")
        print()


if __name__ == "__main__":
    main()