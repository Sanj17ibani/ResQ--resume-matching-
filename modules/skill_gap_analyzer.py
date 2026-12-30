"""Explainable, evidence-linked Skill Gap Analysis module for ResQ.

Classifies every job skill into:
- matched      (exact, synonym, or strong semantic match >= 0.75)
- partial      (moderate semantic match 0.60..0.74 worth strengthening)
- transferable (related-but-distinct sibling tool, e.g., MySQL -> PostgreSQL)
- missing      (no sufficient evidence found in the resume)

Links actual resume projects to target JD skills and ranks recommended skills
to learn strictly from the real job description and candidate profile.
"""

from __future__ import annotations

import re
from typing import Literal

from modules.skill_extractor import SkillTaxonomy
from schemas.job import ParsedJobDescription
from schemas.matching import (
    MatchScoreBreakdown,
    ProjectSkillEvidence,
    SkillGapItem,
    SkillGapReport,
    SkillMatchResult,
)
from schemas.resume import ParsedResume

# Threshold above which a semantic sentence match counts as strongly matched vs. partial
STRONG_SEMANTIC_THRESHOLD = 0.75

# Priority ordering used when ranking recommended skills to learn
_PRIORITY_RANK: dict[str, int] = {"high": 0, "medium": 1, "low": 2, "none": 3}


def _skill_aliases_map(taxonomy: SkillTaxonomy) -> dict[str, list[str]]:
    """Build canonical skill (lowercase) -> list of exact + alias search terms."""
    alias_map: dict[str, list[str]] = {}
    for entry in taxonomy.entries:
        canonical = entry["canonical"].strip()
        terms = [canonical, *entry.get("aliases", [])]
        alias_map[canonical.lower()] = terms
    return alias_map


def link_project_evidence(
    resume: ParsedResume,
    job: ParsedJobDescription,
    taxonomy: SkillTaxonomy,
) -> list[ProjectSkillEvidence]:
    """Identify which actual resume projects provide concrete evidence for JD skills."""
    if not resume.projects:
        return []

    target_skills: list[str] = []
    seen: set[str] = set()
    for raw_s in [*job.required_skills, *job.preferred_skills]:
        canonical = taxonomy.normalize(raw_s)
        if canonical.lower() not in seen:
            seen.add(canonical.lower())
            target_skills.append(canonical)

    alias_map = _skill_aliases_map(taxonomy)
    evidences: list[ProjectSkillEvidence] = []

    for proj in resume.projects:
        search_text = f"{proj.name} {proj.description} {' '.join(proj.technologies)} {proj.raw_text}"
        hits: list[str] = []
        for canonical in target_skills:
            terms = alias_map.get(canonical.lower(), [canonical])
            if any(re.search(rf"(?<!\w){re.escape(t)}(?!\w)", search_text, re.IGNORECASE) for t in terms):
                hits.append(canonical)

        if hits:
            snippet = (proj.description or proj.raw_text).replace("\n", " ").strip()
            if len(snippet) > 200:
                snippet = snippet[:200] + "..."
            evidences.append(
                ProjectSkillEvidence(
                    project_name=proj.name or "Unnamed Project",
                    evidenced_job_skills=hits,
                    snippet=snippet,
                )
            )

    # Sort projects demonstrating the MOST target skills first
    evidences.sort(key=lambda e: len(e.evidenced_job_skills), reverse=True)
    return evidences


def _classify_gap_item(
    match: SkillMatchResult,
    job_title: str,
    strong_semantic_threshold: float,
) -> SkillGapItem:
    """Convert one SkillMatchResult into a categorized, prioritized SkillGapItem."""
    importance = match.importance
    canonical = match.canonical_skill

    # 1. Matched: exact, synonym, or strong semantic match
    if match.status in ("exact", "synonym") or (
        match.status == "semantic"
        and (match.semantic_similarity or match.match_score) >= strong_semantic_threshold
    ):
        return SkillGapItem(
            skill=canonical,
            importance=importance,
            category="matched",
            priority="none",
            matched_candidate_skill=match.matched_candidate_skill,
            evidence_quote=match.evidence_quote,
            explanation=match.explanation,
            recommended_action="Keep clearly highlighted in your Skills and Experience bullets.",
        )

    # 2. Partial: moderate semantic evidence (related experience, not yet explicit mastery)
    if match.status == "semantic":
        priority: Literal["high", "medium", "low"] = "medium" if importance == "required" else "low"
        return SkillGapItem(
            skill=canonical,
            importance=importance,
            category="partial",
            priority=priority,
            matched_candidate_skill=match.matched_candidate_skill,
            evidence_quote=match.evidence_quote,
            explanation=(
                f"Partially matched ({match.semantic_similarity:.2f} semantic similarity): "
                f"your resume implies exposure to '{canonical}', but does not name or verify it directly."
            ),
            recommended_action=(
                f"If you genuinely used {canonical} in that work, state it explicitly and describe "
                f"your specific task/outcome — otherwise strengthen hands-on practice in {canonical}."
            ),
        )

    # 3. Transferable: related-but-distinct sibling tool (e.g., MySQL -> PostgreSQL)
    if match.status == "transferable":
        priority = "medium" if importance == "required" else "low"
        source = match.matched_candidate_skill or "a related tool"
        return SkillGapItem(
            skill=canonical,
            importance=importance,
            category="transferable",
            priority=priority,
            matched_candidate_skill=source,
            evidence_quote=match.evidence_quote,
            explanation=(
                f"Transferable foundation: your resume shows '{source}', which transfers well "
                f"toward '{canonical}' for the '{job_title}' role, but '{canonical}' itself is not evidenced."
            ),
            recommended_action=(
                f"Bridge '{source}' to '{canonical}' with a focused hands-on exercise or mini-project "
                f"highlighting key differences specific to {canonical}."
            ),
        )

    # 4. Missing: no sufficient evidence in resume
    priority = "high" if importance == "required" else "low"
    role_note = "core requirement" if importance == "required" else "preferred bonus skill"
    return SkillGapItem(
        skill=canonical,
        importance=importance,
        category="missing",
        priority=priority,
        matched_candidate_skill=None,
        evidence_quote="",
        explanation=(
            f"Missing ({role_note}): insufficient evidence found in the resume for '{canonical}' "
            f"required by '{job_title}'."
        ),
        recommended_action=(
            f"Prioritize learning '{canonical}' fundamentals and build a small, verifiable portfolio "
            f"artifact demonstrating it before adding '{canonical}' to your resume."
        ),
    )


def analyze_skill_gaps(
    resume: ParsedResume,
    job: ParsedJobDescription,
    score_breakdown: MatchScoreBreakdown,
    taxonomy: SkillTaxonomy | None = None,
    strong_semantic_threshold: float = STRONG_SEMANTIC_THRESHOLD,
) -> SkillGapReport:
    """Produce a prioritized, evidence-linked SkillGapReport from a MatchScoreBreakdown."""
    tax = taxonomy or SkillTaxonomy()

    matched: list[SkillGapItem] = []
    partial: list[SkillGapItem] = []
    transferable: list[SkillGapItem] = []
    missing: list[SkillGapItem] = []

    for sm in score_breakdown.skill_matches:
        item = _classify_gap_item(
            match=sm,
            job_title=job.job_title,
            strong_semantic_threshold=strong_semantic_threshold,
        )
        if item.category == "matched":
            matched.append(item)
        elif item.category == "partial":
            partial.append(item)
        elif item.category == "transferable":
            transferable.append(item)
        else:
            missing.append(item)

    # Rank recommended skills to learn: high (missing req) -> medium (bridge req) -> low (pref)
    to_learn = sorted(
        [*missing, *transferable, *partial],
        key=lambda g: (_PRIORITY_RANK[g.priority], 0 if g.importance == "required" else 1, g.skill.lower()),
    )

    # Link real resume projects to actual JD skills
    project_evidence = link_project_evidence(resume, job, tax)

    req_total = sum(1 for m in score_breakdown.skill_matches if m.importance == "required")
    req_matched = sum(1 for g in matched if g.importance == "required")
    coverage_summary = (
        f"Directly evidenced {req_matched}/{req_total} required skill(s) | "
        f"{len(partial)} partial | {len(transferable)} transferable | {len(missing)} missing "
        f"({len(project_evidence)} relevant project(s) linked)."
    )

    return SkillGapReport(
        resume_id=resume.resume_id,
        job_id=job.job_id,
        job_title=job.job_title,
        matched_skills=matched,
        partial_skills=partial,
        transferable_skills=transferable,
        missing_skills=missing,
        project_evidence=project_evidence,
        recommended_skills_to_learn=to_learn,
        coverage_summary=coverage_summary,
    )