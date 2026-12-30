"""Deterministic, explainable 4-component scoring engine for ResQ.

Experimental default formula:
    Overall Match Score = 100 * (
        0.40 * Skill Match +
        0.30 * Experience Match +
        0.20 * Project Relevance +
        0.10 * Qualification Match
    )

Important:
- Scores represent DOCUMENTED TEXTUAL ALIGNMENT, never a hiring probability.
- Missing JD criteria trigger transparent weight renormalization instead of unfair penalties.
- Missing candidate evidence for a required criterion scores 0.0 (never fabricated).
"""

from __future__ import annotations

import re
from typing import Literal, Protocol

import numpy as np

from modules.embeddings import EmbeddingService, cosine_similarity
from modules.skill_extractor import SkillTaxonomy, match_skills
from schemas.job import ParsedJobDescription
from schemas.matching import (
    ComponentScore,
    MatchScoreBreakdown,
    ScoringWeights,
    SkillMatchResult,
)
from schemas.resume import ParsedResume

# Degree hierarchy for fair qualification level comparison
DEGREE_LEVELS: list[tuple[int, str, re.Pattern[str]]] = [
    (4, "PhD/Doctorate", re.compile(r"\b(?:ph\.?d\.?|doctorate|doctoral)\b", re.IGNORECASE)),
    (3, "Master's", re.compile(r"\b(?:m\.?s\.?c?|m\.?tech|m\.?e\.?|m\.?a\.?|mba|master(?:'s)?)\b", re.IGNORECASE)),
    (2, "Bachelor's", re.compile(r"\b(?:b\.?s\.?c?|b\.?tech|b\.?e\.?|b\.?a\.?|bachelor(?:'s)?)\b", re.IGNORECASE)),
    (1, "Associate/Diploma", re.compile(r"\b(?:associate(?:'s)?|diploma)\b", re.IGNORECASE)),
]

# Quantitative/STEM field clusters for recognizing related degrees (e.g., CS <-> Data Science <-> Statistics)
FIELD_KEYWORDS: dict[str, list[str]] = {
    "cs_ai": ["computer science", "software engineering", "artificial intelligence", "information technology", "it", "computing", "computer engineering"],
    "data_math": ["data science", "statistics", "mathematics", "math", "analytics", "quantitative", "physics", "econometrics"],
    "engineering": ["electrical engineering", "electronics", "mechanical engineering", "engineering"],
    "business": ["business", "finance", "economics", "management"],
    "media_arts": ["interactive media", "fine arts", "graphic design", "literature", "history", "communications"],
}


class EmbedderProtocol(Protocol):
    def embed_texts(self, texts: list[str], normalize: bool = True) -> np.ndarray: ...


def rescale_similarity(raw_sim: float, low_floor: float = 0.48, high_ceil: float = 0.80) -> float:
    """Rescale embedding cosine similarity from realistic domain range to [0.0, 1.0].

    General English sentences often score ~0.40-0.50 even when unrelated.
    Rescaling prevents domain mismatches from receiving inflated baseline points.
    """
    if high_ceil <= low_floor:
        return max(0.0, min(1.0, raw_sim))
    scaled = (raw_sim - low_floor) / (high_ceil - low_floor)
    return round(max(0.0, min(1.0, scaled)), 4)


def _classify_alignment_band(
    score_0_100: float,
) -> Literal[
    "Strong Documented Alignment",
    "Moderate Documented Alignment",
    "Partial Documented Alignment",
    "Low Documented Alignment",
]:
    if score_0_100 >= 75.0:
        return "Strong Documented Alignment"
    if score_0_100 >= 55.0:
        return "Moderate Documented Alignment"
    if score_0_100 >= 30.0:
        return "Partial Documented Alignment"
    return "Low Documented Alignment"


def _detect_degree_level(text: str) -> tuple[int, str]:
    for level, label, pattern in DEGREE_LEVELS:
        if pattern.search(text):
            return level, label
    return 0, "Unspecified"


def _detect_field_groups(text: str) -> set[str]:
    lowered = text.lower()
    groups: set[str] = set()
    for group_name, phrases in FIELD_KEYWORDS.items():
        if any(re.search(rf"(?<!\w){re.escape(p)}(?!\w)", lowered) for p in phrases):
            groups.add(group_name)
    return groups


def _pair_similarity(text_a: str, text_b: str, embedder: EmbedderProtocol) -> float:
    vecs = embedder.embed_texts([text_a, text_b], normalize=True)
    return cosine_similarity(vecs[0], vecs[1])


def score_skills_component(
    resume: ParsedResume,
    job: ParsedJobDescription,
    taxonomy: SkillTaxonomy,
    embedder: EmbedderProtocol,
    required_share: float = 0.85,
    preferred_share: float = 0.15,
) -> tuple[ComponentScore, list[SkillMatchResult]]:
    """Score Skill Match (40% default) distinguishing required vs. preferred skills."""
    req_matches = match_skills(
        job_skills=job.required_skills,
        candidate_skills=resume.skills,
        resume_text=resume.cleaned_text,
        importance="required",
        taxonomy=taxonomy,
        embedder=embedder,
    )
    pref_matches = match_skills(
        job_skills=job.preferred_skills,
        candidate_skills=resume.skills,
        resume_text=resume.cleaned_text,
        importance="preferred",
        taxonomy=taxonomy,
        embedder=embedder,
    )
    all_matches = req_matches + pref_matches

    if not req_matches and not pref_matches:
        comp = ComponentScore(
            name="Skill Match",
            raw_score=0.0,
            configured_weight=0.40,
            effective_weight=0.0,
            weighted_points=0.0,
            applicable=False,
            summary="No required or preferred skills listed in the job description.",
        )
        return comp, []

    req_avg = float(np.mean([m.match_score for m in req_matches])) if req_matches else 0.0
    pref_avg = float(np.mean([m.match_score for m in pref_matches])) if pref_matches else 0.0

    if req_matches and pref_matches:
        raw_score = required_share * req_avg + preferred_share * pref_avg
        summary = (
            f"Required skills avg: {req_avg:.0%} ({len(req_matches)} items, {required_share:.0%} share) | "
            f"Preferred skills avg: {pref_avg:.0%} ({len(pref_matches)} items, {preferred_share:.0%} share)."
        )
    elif req_matches:
        raw_score = req_avg
        summary = f"Required skills avg: {req_avg:.0%} ({len(req_matches)} items; no preferred skills listed)."
    else:
        raw_score = pref_avg
        summary = f"Preferred skills avg: {pref_avg:.0%} ({len(pref_matches)} items; no required skills listed)."

    evidence = [m.evidence_quote for m in all_matches if m.evidence_quote][:6]
    comp = ComponentScore(
        name="Skill Match",
        raw_score=round(max(0.0, min(1.0, raw_score)), 4),
        configured_weight=0.40,
        effective_weight=0.0,
        weighted_points=0.0,
        applicable=True,
        summary=summary,
        evidence_quotes=evidence,
    )
    return comp, all_matches


def score_experience_component(
    resume: ParsedResume,
    job: ParsedJobDescription,
    embedder: EmbedderProtocol,
) -> ComponentScore:
    """Score Experience Match (30% default) combining years fit AND domain relevance."""
    jd_context = " ".join(
        [job.job_title, *job.responsibilities, *job.technical_requirements]
    ).strip() or job.cleaned_text[:600]

    exp_text = resume.sections.get("experience", "").strip()
    if not exp_text and resume.experience:
        exp_text = "\n".join(e.raw_text for e in resume.experience)

    if not exp_text:
        return ComponentScore(
            name="Experience Match",
            raw_score=0.0,
            configured_weight=0.30,
            effective_weight=0.0,
            weighted_points=0.0,
            applicable=True,
            summary="No work experience section detected in the resume (0.00).",
        )

    # Semantic relevance of candidate's actual experience bullets to the JD's duties/title
    raw_rel_sim = _pair_similarity(exp_text[:1500], jd_context[:1500], embedder)
    domain_relevance = rescale_similarity(raw_rel_sim, low_floor=0.52, high_ceil=0.80)

    min_years = job.experience_requirement.min_years
    cand_years = resume.total_experience_years

    if min_years is None or min_years == 0:
        raw_score = domain_relevance
        summary = (
            f"Candidate shows ~{cand_years:.1f} yrs; JD specifies no minimum years. "
            f"Scored purely on domain relevance ({domain_relevance:.0%}, raw cosine={raw_rel_sim:.2f})."
        )
    else:
        years_fit = min(1.0, cand_years / min_years)
        # Gate years_fit by relevance floor so unrelated roles don't earn full points on years alone!
        raw_score = 0.40 * (years_fit * max(0.15, domain_relevance)) + 0.60 * domain_relevance
        summary = (
            f"Years: {cand_years:.1f} vs {min_years:.1f}+ required (fit={years_fit:.0%}) | "
            f"Domain relevance: {domain_relevance:.0%} (raw cosine={raw_rel_sim:.2f})."
        )

    evidence = [
        bullet
        for entry in resume.experience
        for bullet in entry.bullets
    ][:3] or [exp_text.split("\n")[0]]

    return ComponentScore(
        name="Experience Match",
        raw_score=round(max(0.0, min(1.0, raw_score)), 4),
        configured_weight=0.30,
        effective_weight=0.0,
        weighted_points=0.0,
        applicable=True,
        summary=summary,
        evidence_quotes=evidence,
    )


def score_project_component(
    resume: ParsedResume,
    job: ParsedJobDescription,
    taxonomy: SkillTaxonomy,
    embedder: EmbedderProtocol,
) -> ComponentScore:
    """Score Project Relevance (20% default) via skill overlap in projects + semantic alignment."""
    jd_context = " ".join(
        [job.job_title, *job.required_skills, *job.responsibilities]
    ).strip() or job.cleaned_text[:600]

    proj_text = resume.sections.get("projects", "").strip()
    if not proj_text and resume.projects:
        proj_text = "\n".join(p.raw_text for p in resume.projects)

    # Conservative fallback: if no separate Projects section exists, look at Experience bullets at 0.50 cap
    used_experience_fallback = False
    if not proj_text:
        exp_text = resume.sections.get("experience", "").strip()
        if not exp_text:
            return ComponentScore(
                name="Project Relevance",
                raw_score=0.0,
                configured_weight=0.20,
                effective_weight=0.0,
                weighted_points=0.0,
                applicable=True,
                summary="Insufficient evidence: no Projects or Experience section found.",
            )
        proj_text = exp_text
        used_experience_fallback = True

    raw_sim = _pair_similarity(proj_text[:1500], jd_context[:1500], embedder)
    sem_relevance = rescale_similarity(raw_sim, low_floor=0.48, high_ceil=0.78)

    # Check how many required skills are directly evidenced inside project text
    req_normalized = {taxonomy.normalize(s) for s in job.required_skills}
    hit_skills: list[str] = []
    if req_normalized:
        for req in sorted(req_normalized):
            terms = [req]
            for entry in taxonomy.entries:
                if entry["canonical"].lower() == req.lower():
                    terms.extend(entry.get("aliases", []))
                    break
            if any(re.search(rf"(?<!\w){re.escape(t)}(?!\w)", proj_text, re.IGNORECASE) for t in terms):
                hit_skills.append(req)
        skill_cov = len(hit_skills) / len(req_normalized)
        raw_score = 0.35 * skill_cov + 0.65 * sem_relevance
    else:
        skill_cov = sem_relevance
        raw_score = sem_relevance

    if used_experience_fallback:
        raw_score *= 0.60
        summary = (
            f"No dedicated Projects section; conservatively evaluated Experience work "
            f"(capped 60% factor | semantic={sem_relevance:.0%}, skill coverage={skill_cov:.0%})."
        )
    else:
        summary = (
            f"Project semantic relevance: {sem_relevance:.0%} (raw cosine={raw_sim:.2f}) | "
            f"Required skills shown in projects: {len(hit_skills)}/{len(req_normalized) or 0}."
        )

    evidence = [p.raw_text.replace("\n", " ").strip()[:200] for p in resume.projects][:3]
    if not evidence:
        evidence = [proj_text.replace("\n", " ").strip()[:200]]

    return ComponentScore(
        name="Project Relevance",
        raw_score=round(max(0.0, min(1.0, raw_score)), 4),
        configured_weight=0.20,
        effective_weight=0.0,
        weighted_points=0.0,
        applicable=True,
        summary=summary,
        evidence_quotes=evidence,
    )


def score_qualification_component(
    resume: ParsedResume,
    job: ParsedJobDescription,
) -> ComponentScore:
    """Score Qualification Match (10% default) comparing degree level and field alignment."""
    jd_edu_text = " ".join(job.educational_qualifications).strip()
    if not jd_edu_text:
        return ComponentScore(
            name="Qualification Match",
            raw_score=0.0,
            configured_weight=0.10,
            effective_weight=0.0,
            weighted_points=0.0,
            applicable=False,
            summary="No formal education requirement specified in the JD (weight redistributed).",
        )

    res_edu_text = " ".join(e.raw_text for e in resume.education).strip() or resume.sections.get("education", "").strip()
    if not res_edu_text:
        return ComponentScore(
            name="Qualification Match",
            raw_score=0.0,
            configured_weight=0.10,
            effective_weight=0.0,
            weighted_points=0.0,
            applicable=True,
            summary="JD specifies education requirements, but no education section was found on the resume.",
        )

    req_level, req_label = _detect_degree_level(jd_edu_text)
    cand_level, cand_label = _detect_degree_level(res_edu_text)

    if req_level == 0:
        level_score = 1.0 if cand_level >= 2 else 0.7
    elif cand_level >= req_level:
        level_score = 1.0
    elif cand_level == req_level - 1 and cand_level > 0:
        level_score = 0.65
    elif cand_level > 0:
        level_score = 0.35
    else:
        level_score = 0.25

    req_fields = _detect_field_groups(jd_edu_text)
    cand_fields = _detect_field_groups(res_edu_text)

    # Quantitative equivalence: treat cs_ai & data_math as closely aligned when JD says "quantitative/related"
    quant_pair = {"cs_ai", "data_math"}
    if not req_fields:
        field_score = 1.0
    elif req_fields & cand_fields:
        field_score = 1.0
    elif (req_fields & quant_pair) and (cand_fields & quant_pair):
        field_score = 0.90
    elif ("quantitative" in jd_edu_text.lower() or "equivalent" in jd_edu_text.lower()) and (cand_fields & {"cs_ai", "data_math", "engineering"}):
        field_score = 0.85
    else:
        field_score = 0.30

    raw_score = 0.60 * level_score + 0.40 * field_score
    summary = (
        f"Degree level: {cand_label} vs {req_label} required (level={level_score:.0%}) | "
        f"Field alignment: {field_score:.0%}."
    )

    return ComponentScore(
        name="Qualification Match",
        raw_score=round(max(0.0, min(1.0, raw_score)), 4),
        configured_weight=0.10,
        effective_weight=0.0,
        weighted_points=0.0,
        applicable=True,
        summary=summary,
        evidence_quotes=[res_edu_text[:220]],
    )


def compute_match_score(
    resume: ParsedResume,
    job: ParsedJobDescription,
    weights: ScoringWeights | None = None,
    taxonomy: SkillTaxonomy | None = None,
    embedder: EmbedderProtocol | None = None,
) -> MatchScoreBreakdown:
    """Compute a complete, deterministic, reproducible MatchScoreBreakdown."""
    w = weights or ScoringWeights()
    tax = taxonomy or SkillTaxonomy()
    emb = embedder or EmbeddingService()

    skill_comp, all_skill_matches = score_skills_component(resume, job, tax, emb)
    exp_comp = score_experience_component(resume, job, emb)
    proj_comp = score_project_component(resume, job, tax, emb)
    qual_comp = score_qualification_component(resume, job)

    skill_comp.configured_weight = w.skill
    exp_comp.configured_weight = w.experience
    proj_comp.configured_weight = w.project
    qual_comp.configured_weight = w.qualification

    components = {
        "skill": skill_comp,
        "experience": exp_comp,
        "project": proj_comp,
        "qualification": qual_comp,
    }

    # Transparently renormalize weights across applicable components
    applicable_weight_sum = sum(
        c.configured_weight for c in components.values() if c.applicable
    )
    notes: list[str] = []
    if applicable_weight_sum <= 0:
        notes.append("No scorable JD criteria found; overall score defaults to 0.0.")
        overall_score = 0.0
    else:
        total_points = 0.0
        for comp in components.values():
            if comp.applicable:
                eff = comp.configured_weight / applicable_weight_sum
                pts = round(100.0 * eff * comp.raw_score, 2)
                comp.effective_weight = round(eff, 4)
                comp.weighted_points = pts
                total_points += pts
            else:
                comp.effective_weight = 0.0
                comp.weighted_points = 0.0
                notes.append(f"'{comp.name}' omitted by JD; its weight was redistributed.")
        overall_score = round(max(0.0, min(100.0, total_points)), 2)

    missing_req = [
        m.canonical_skill for m in all_skill_matches
        if m.importance == "required" and m.status == "missing"
    ]
    missing_pref = [
        m.canonical_skill for m in all_skill_matches
        if m.importance == "preferred" and m.status == "missing"
    ]
    transferable = [
        f"{m.matched_candidate_skill} -> {m.canonical_skill}"
        for m in all_skill_matches
        if m.status == "transferable" and m.matched_candidate_skill
    ]

    if missing_req:
        notes.append(
            f"Missing {len(missing_req)} required skill(s): {', '.join(missing_req)}."
        )

    return MatchScoreBreakdown(
        resume_id=resume.resume_id,
        job_id=job.job_id,
        overall_score=overall_score,
        alignment_band=_classify_alignment_band(overall_score),
        weights_used=w,
        components=components,
        skill_matches=all_skill_matches,
        missing_required_skills=missing_req,
        missing_preferred_skills=missing_pref,
        transferable_skills=transferable,
        notes=notes,
    )