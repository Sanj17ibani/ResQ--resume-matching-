"""Ethical AI Recommendation Engine for ResQ.

Strictly separates:
1. `existing_experience_rewrites`: sharper wording of EXISTING resume facts only.
2. `new_skills_or_projects_to_learn`: FUTURE skills/projects to complete to close real gaps.

Also attaches verified free/official learning resources and deterministic job-role matches.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

from config.settings import PROJECT_ROOT
from modules.llm_client import GeminiClient, load_prompt
from modules.skill_extractor import SkillTaxonomy
from schemas.matching import (
    ExperienceRewrite,
    JobRoleRecommendation,
    LearningResource,
    NewSkillProjectSuggestion,
    RecommendationLLMPayload,
    RecommendationReport,
    SkillGapItem,
    SkillGapReport,
)
from schemas.resume import ParsedResume

# Verified official docs and free educational resources (never hallucinated URLs!)
CURATED_LEARNING_RESOURCES: dict[str, list[dict[str, str]]] = {
    "Python": [
        {"title": "Official Python Tutorial", "provider": "Python Software Foundation", "url": "https://docs.python.org/3/tutorial/"},
    ],
    "Natural Language Processing": [
        {"title": "Hugging Face NLP Course", "provider": "Hugging Face", "url": "https://huggingface.co/learn/nlp-course"},
    ],
    "Large Language Models": [
        {"title": "Google Gemini API Documentation", "provider": "Google AI", "url": "https://ai.google.dev/gemini-api/docs"},
    ],
    "RAG": [
        {"title": "ChromaDB Getting Started Guide", "provider": "Chroma", "url": "https://docs.trychroma.com/docs/overview/getting-started"},
    ],
    "Vector Databases": [
        {"title": "ChromaDB Documentation", "provider": "Chroma", "url": "https://docs.trychroma.com/docs/overview/getting-started"},
    ],
    "PyTorch": [
        {"title": "Learn the Basics — PyTorch Tutorials", "provider": "PyTorch", "url": "https://pytorch.org/tutorials/beginner/basics/intro.html"},
    ],
    "TensorFlow": [
        {"title": "TensorFlow 2 Quickstart", "provider": "Google / TensorFlow", "url": "https://www.tensorflow.org/tutorials/quickstart/beginner"},
    ],
    "scikit-learn": [
        {"title": "scikit-learn User Guide", "provider": "scikit-learn", "url": "https://scikit-learn.org/stable/user_guide.html"},
    ],
    "SQL": [
        {"title": "SQLBolt Interactive Lessons", "provider": "SQLBolt", "url": "https://sqlbolt.com/"},
    ],
    "PostgreSQL": [
        {"title": "PostgreSQL Official Tutorial", "provider": "PostgreSQL Global Development Group", "url": "https://www.postgresql.org/docs/current/tutorial.html"},
    ],
    "MySQL": [
        {"title": "MySQL Official Tutorial", "provider": "Oracle MySQL", "url": "https://dev.mysql.com/doc/refman/8.0/en/tutorial.html"},
    ],
    "Docker": [
        {"title": "Docker Get Started Guide", "provider": "Docker", "url": "https://docs.docker.com/get-started/"},
    ],
    "Kubernetes": [
        {"title": "Kubernetes Basics Tutorial", "provider": "CNCF / Kubernetes", "url": "https://kubernetes.io/docs/tutorials/kubernetes-basics/"},
    ],
    "FastAPI": [
        {"title": "FastAPI Official Tutorial", "provider": "Tiangolo / FastAPI", "url": "https://fastapi.tiangolo.com/tutorial/"},
    ],
    "Streamlit": [
        {"title": "Streamlit Get Started", "provider": "Snowflake / Streamlit", "url": "https://docs.streamlit.io/get-started"},
    ],
    "AWS": [
        {"title": "AWS Skill Builder (Free Tier Courses)", "provider": "Amazon Web Services", "url": "https://skillbuilder.aws/"},
    ],
    "React": [
        {"title": "React Official Quick Start", "provider": "Meta / React", "url": "https://react.dev/learn"},
    ],
}

# Action-oriented starter templates for deterministic project/bridge suggestions
_PROJECT_TEMPLATES: dict[str, tuple[str, str]] = {
    "PostgreSQL": (
        "Migrate a SQL Analytics Dataset to PostgreSQL",
        "Load a sample CSV into local PostgreSQL, rewrite joins/window queries using Postgres-specific features (CTEs, JSONB, EXPLAIN ANALYZE), and document differences from your current SQL tool.",
    ),
    "Docker": (
        "Containerize an Existing Python App",
        "Write a clean Dockerfile and docker-compose.yml for one of your existing Python scripts/APIs with health checks and pinned requirements.",
    ),
    "Kubernetes": (
        "Deploy a Demo API on Local Kubernetes (minikube/kind)",
        "Take a containerized FastAPI app and deploy it with a Deployment manifest, Service, and readiness probe inside a local cluster.",
    ),
    "AWS": (
        "Deploy a Lightweight Serverless or Container Demo on AWS",
        "Package a small Python API or static dashboard and document architecture/IAM least-privilege setup in a GitHub README.",
    ),
    "Natural Language Processing": (
        "Build a Reproducible Text Classification Pipeline",
        "Train and evaluate a baseline TF-IDF + Transformer text classifier on a public dataset, reporting Precision/Recall/F1 and error analysis.",
    ),
    "RAG": (
        "Build a Small Citation-Grounded Document Q&A App",
        "Index 20–50 public documents with BM25 + vector retrieval and require every generated answer to cite source chunk IDs.",
    ),
    "Vector Databases": (
        "Compare Exact vs. Vector Search with ChromaDB",
        "Store chunked public documents with metadata filters in ChromaDB and benchmark recall@3 against keyword search.",
    ),
    "FastAPI": (
        "Wrap a Data/ML Script in a Tested FastAPI Service",
        "Expose one prediction or analytics function via FastAPI with Pydantic request/response validation and Pytest endpoint tests.",
    ),
}


def get_learning_resources(gap_items: list[SkillGapItem], max_total: int = 8) -> list[LearningResource]:
    """Attach verified free/official learning resources for prioritized gap skills."""
    resources: list[LearningResource] = []
    seen_skills: set[str] = set()

    for gap in gap_items:
        key = gap.skill.strip()
        if key.lower() in seen_skills:
            continue
        seen_skills.add(key.lower())

        for entry in CURATED_LEARNING_RESOURCES.get(key, []):
            resources.append(
                LearningResource(
                    skill=key,
                    resource_title=entry["title"],
                    provider=entry["provider"],
                    url=entry["url"],
                    cost_tier="free_tier" if key == "AWS" else "free",
                )
            )
            if len(resources) >= max_total:
                return resources
    return resources


def recommend_job_roles(
    resume: ParsedResume,
    catalog_path: Path | None = None,
    taxonomy: SkillTaxonomy | None = None,
    top_k: int = 4,
) -> list[JobRoleRecommendation]:
    """Recommend suitable roles from the curated catalog based strictly on candidate skills."""
    path = catalog_path or (PROJECT_ROOT / "data" / "processed" / "job_roles_catalog.json")
    if not path.exists():
        return []

    tax = taxonomy or SkillTaxonomy()
    catalog = json.loads(path.read_text(encoding="utf-8")).get("roles", [])

    cand_raw = [s.strip() for s in resume.skills if s.strip()]
    cand_norm_set = {tax.normalize(s).lower() for s in cand_raw}

    recommendations: list[JobRoleRecommendation] = []
    for role in catalog:
        req_skills = role.get("required_skills", [])
        pref_skills = role.get("preferred_skills", [])

        matched: list[str] = []
        transferable: list[str] = []
        missing: list[str] = []

        def _score_skill(raw_skill: str) -> float:
            canon = tax.normalize(raw_skill)
            if canon.lower() in cand_norm_set:
                matched.append(canon)
                return 1.0
            for c_skill in cand_raw:
                if tax.is_transferable_sibling(canon, c_skill):
                    transferable.append(f"{tax.normalize(c_skill)} -> {canon}")
                    return 0.60
            missing.append(canon)
            return 0.0

        req_scores = [_score_skill(s) for s in req_skills]
        pref_scores = [_score_skill(s) for s in pref_skills]

        req_avg = (sum(req_scores) / len(req_scores)) if req_scores else 0.0
        pref_avg = (sum(pref_scores) / len(pref_scores)) if pref_scores else 0.0

        if req_skills and pref_skills:
            score_100 = round(100.0 * (0.85 * req_avg + 0.15 * pref_avg), 1)
        elif req_skills:
            score_100 = round(100.0 * req_avg, 1)
        else:
            score_100 = round(100.0 * pref_avg, 1)

        if matched:
            rationale = (
                f"Aligns on {len(matched)} skill(s) ({', '.join(matched[:4])})"
                + (f", with {len(transferable)} transferable bridge(s)" if transferable else "")
                + f". Main gaps to close: {', '.join(missing[:3]) if missing else 'none listed'}."
            )
        else:
            rationale = "Limited direct skill overlap with this role currently documented."

        recommendations.append(
            JobRoleRecommendation(
                role_title=role["role_title"],
                level=role.get("level", "Unspecified"),
                alignment_score=score_100,
                matched_skills=matched,
                transferable_skills=transferable,
                missing_skills=missing,
                rationale=rationale,
            )
        )

    recommendations.sort(key=lambda r: r.alignment_score, reverse=True)
    return recommendations[:top_k]


def _build_deterministic_rewrites(
    resume: ParsedResume,
    gap_report: SkillGapReport,
) -> list[ExperienceRewrite]:
    """Create honest, fact-preserving rewrite suggestions for existing bullets/projects."""
    rewrites: list[ExperienceRewrite] = []
    matched_names = [g.skill for g in gap_report.matched_skills[:3]]
    focus_hint = f" (relevant to {', '.join(matched_names)})" if matched_names else ""

    # 1. Suggest sharpening up to 2 existing experience bullets (without inventing numbers!)
    for exp in resume.experience:
        for bullet in exp.bullets:
            if len(rewrites) >= 2:
                break
            trimmed = bullet.strip().rstrip(".")
            has_number = any(ch.isdigit() for ch in trimmed)
            metric_prompt = "" if has_number else ", resulting in [insert verified outcome/metric]"
            rewrites.append(
                ExperienceRewrite(
                    source_type="experience",
                    original_text=bullet,
                    suggested_rewrite=f"{trimmed} — clarify scope, tool choice, and team/user context{metric_prompt}.",
                    why_better=(
                        f"Keeps your exact documented work while prompting you to highlight real scope "
                        f"and measurable impact{focus_hint} without fabricating numbers."
                    ),
                )
            )
        if len(rewrites) >= 2:
            break

    # 2. Suggest sharpening up to 1 existing project description
    if resume.projects:
        proj = resume.projects[0]
        orig = proj.raw_text.replace("\n", " ").strip()
        tech_str = ", ".join(proj.technologies) if proj.technologies else "the exact stack used"
        rewrites.append(
            ExperienceRewrite(
                source_type="project",
                original_text=orig,
                suggested_rewrite=(
                    f"{proj.name}: {proj.description.rstrip('.')} | Stack: {tech_str}. "
                    "Add [insert verified benchmark, dataset size, or user metric] and link a reproducible repo."
                ),
                why_better="Makes existing project evidence immediately scannable with explicit tech stack and space for verified results.",
            )
        )

    return rewrites


def _build_deterministic_future_suggestions(
    gap_report: SkillGapReport,
    max_items: int = 5,
) -> list[NewSkillProjectSuggestion]:
    """Map prioritized real gaps to honest FUTURE learning/project steps."""
    suggestions: list[NewSkillProjectSuggestion] = []

    for gap in gap_report.recommended_skills_to_learn[:max_items]:
        if gap.category == "transferable":
            src = gap.matched_candidate_skill or "your related skill"
            default_title = f"Bridge '{src}' to '{gap.skill}'"
            default_desc = (
                f"Complete a short hands-on comparison exercise porting one small workflow from "
                f"{src} to {gap.skill}, noting key conceptual and operational differences."
            )
            s_type: Literal["skill_to_learn", "portfolio_project", "bridge_exercise"] = "bridge_exercise"
        elif gap.category == "partial":
            default_title = f"Strengthen & Explicitly Document '{gap.skill}'"
            default_desc = gap.recommended_action
            s_type = "skill_to_learn"
        else:
            default_title, default_desc = _PROJECT_TEMPLATES.get(
                gap.skill,
                (
                    f"Learn Fundamentals & Build a Mini-Project in {gap.skill}",
                    f"Study core {gap.skill} concepts and ship a small verifiable demo targeting {gap_report.job_title}.",
                ),
            )
            s_type = "portfolio_project"

        # Use tailored template description when available for missing items
        if gap.category == "missing" and gap.skill in _PROJECT_TEMPLATES:
            title, desc = _PROJECT_TEMPLATES[gap.skill]
        else:
            title, desc = default_title, default_desc

        suggestions.append(
            NewSkillProjectSuggestion(
                target_gap_skill=gap.skill,
                priority="medium" if gap.priority == "none" else gap.priority,
                suggestion_type=s_type,
                title=title,
                description=desc,
            )
        )
    return suggestions


def _format_candidate_profile(resume: ParsedResume) -> str:
    parts = [f"Skills: {', '.join(resume.skills) or 'None listed'}"]
    if resume.experience:
        parts.append("Experience Bullets:")
        for e in resume.experience[:3]:
            parts.append(f"  - {e.role} ({e.duration}): " + " | ".join(e.bullets[:3]))
    if resume.projects:
        parts.append("Projects:")
        for p in resume.projects[:3]:
            parts.append(f"  - {p.name}: {p.description}")
    return "\n".join(parts)


def _format_gap_summary(gap_report: SkillGapReport) -> str:
    lines = [gap_report.coverage_summary]
    for g in gap_report.recommended_skills_to_learn[:6]:
        lines.append(f"- [{g.priority.upper()}] {g.skill} ({g.category}, {g.importance}): {g.explanation}")
    return "\n".join(lines)


def generate_recommendations(
    resume: ParsedResume,
    gap_report: SkillGapReport,
    use_llm: bool = False,
    llm_client: GeminiClient | None = None,
    catalog_path: Path | None = None,
    taxonomy: SkillTaxonomy | None = None,
) -> RecommendationReport:
    """Generate complete ethical recommendations with optional Gemini synthesis & safe fallback."""
    learning_resources = get_learning_resources(gap_report.recommended_skills_to_learn)
    role_recs = recommend_job_roles(resume, catalog_path=catalog_path, taxonomy=taxonomy)
    warnings: list[str] = []

    if use_llm:
        client = llm_client or GeminiClient()
        try:
            prompt = load_prompt(
                "recommendations",
                target_role=gap_report.job_title,
                candidate_profile=_format_candidate_profile(resume),
                gap_summary=_format_gap_summary(gap_report),
            )
            payload, _meta = client.generate_structured(
                prompt=prompt,
                schema=RecommendationLLMPayload,
                task="reasoning",
            )
            return RecommendationReport(
                resume_id=resume.resume_id,
                job_id=gap_report.job_id,
                target_role=gap_report.job_title,
                generation_method="llm_gemini",
                existing_experience_rewrites=payload.existing_experience_rewrites,
                new_skills_or_projects_to_learn=payload.new_skills_or_projects_to_learn,
                learning_resources=learning_resources,
                recommended_roles=role_recs,
                overall_coaching_note=payload.overall_coaching_note,
                warnings=warnings,
            )
        except Exception as exc:
            warnings.append(
                f"Gemini recommendations unavailable ({exc.__class__.__name__}: {exc}); "
                "used deterministic offline recommendations."
            )

    rewrites = _build_deterministic_rewrites(resume, gap_report)
    future_items = _build_deterministic_future_suggestions(gap_report)

    if not rewrites:
        warnings.append("Insufficient experience/project bullets in resume to suggest rewrites.")

    high_count = sum(1 for g in gap_report.recommended_skills_to_learn if g.priority == "high")
    coaching_note = (
        f"Focus first on the {high_count} high-priority missing required skill(s) for "
        f"'{gap_report.job_title}' while refining your existing bullets with verified metrics."
        if high_count > 0
        else f"Strong required-skill alignment for '{gap_report.job_title}'. Focus on bridging "
             "transferable/preferred gaps and sharpening your existing project bullets."
    )

    return RecommendationReport(
        resume_id=resume.resume_id,
        job_id=gap_report.job_id,
        target_role=gap_report.job_title,
        generation_method="deterministic_fallback",
        existing_experience_rewrites=rewrites,
        new_skills_or_projects_to_learn=future_items,
        learning_resources=learning_resources,
        recommended_roles=role_recs,
        overall_coaching_note=coaching_note,
        warnings=warnings,
    )

