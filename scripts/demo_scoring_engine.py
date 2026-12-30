"""Interactive Phase 10 demo: evaluate the deterministic scoring engine on eval_pairs.json."""
#for scoring every gold pair in eval_pairs and check if the 40/30/20/10 formula lands inside each manually reviewd band
from __future__ import annotations

import json

from config.settings import PROJECT_ROOT
from modules.embeddings import EmbeddingService
from modules.job_analyzer import analyze_job_description
from modules.resume_parser import parse_resume_bytes
from modules.scoring_engine import compute_match_score
from modules.skill_extractor import SkillTaxonomy


def main() -> None:
    eval_path = PROJECT_ROOT / "data" / "evaluation" / "eval_pairs.json"
    eval_pairs = json.loads(eval_path.read_text(encoding="utf-8"))

    embedder = EmbeddingService()
    taxonomy = SkillTaxonomy()

    print("=" * 82)
    print("ResQ PHASE 10 — EXPLAINABLE SCORING ENGINE EVALUATION (40/30/20/10)")
    print("=" * 82)

    for pair in eval_pairs:
        resume = parse_resume_bytes(
            pair["resume_text"].encode("utf-8"),
            filename=f"{pair['pair_id']}_resume.txt",
        )
        job = analyze_job_description(pair["job_text"], use_llm=False)
        report = compute_match_score(resume, job, taxonomy=taxonomy, embedder=embedder)

        low, high = pair["expected_score_band"]
        in_band = "✅ IN BAND" if low <= report.overall_score <= high else f"⚠️ OUTSIDE [{low}-{high}]"

        print(f"\n[{pair['pair_id']}] {pair['label_quality']}")
        print(f"  Overall Score : {report.overall_score:5.1f} / 100  |  {report.alignment_band}  |  {in_band}")
        for key in ("skill", "experience", "project", "qualification"):
            c = report.components[key]
            print(
                f"    - {c.name:<20}: raw={c.raw_score:.2f} | wt={c.effective_weight:.0%} | "
                f"pts={c.weighted_points:5.2f} | {c.summary}"
            )
        if report.transferable_skills:
            print(f"  Transferable  : {report.transferable_skills}")
        if report.missing_required_skills:
            print(f"  Missing Req   : {report.missing_required_skills}")
        print(f"  Disclaimer    : {report.score_disclaimer}")


if __name__ == "__main__":
    main()