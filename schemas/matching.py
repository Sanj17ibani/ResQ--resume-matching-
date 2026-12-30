from __future__ import annotations
from typing import Literal

from pydantic import BaseModel, Field
from pydantic import model_validator  # Ensure this import is at the top of schemas/matching.py!
SkillMatchStatus = Literal["exact","synonym","semantic","transferable","missing"]

class SemanticEvidenceMatch(BaseModel):
    #finds the best semanticaly matching resume sentence fro a given req

   requirement: str = Field(..., description="Job skill or requirement query")
   evidence_sentence: str = Field(..., description="Exact sentence quoted from the resume")
   similarity_score: float = Field(..., ge=-1.0, le=1.0, description="Cosine similarity score")

class SkillMatchResult(BaseModel):
    """Explainable matching result for a single required or preferred job skill."""

    required_skill: str = Field(..., description="Original skill requested by the job description")
    canonical_skill: str = Field(..., description="Normalized canonical skill name")
    importance: Literal["required", "preferred"] = Field(default="required")
    status: SkillMatchStatus = Field(..., description="exact | synonym | semantic | transferable | missing")
    match_score: float = Field(..., ge=0.0, le=1.0, description="Normalized credit (0.0 to 1.0)")
    matched_candidate_skill: str | None = Field(
        default=None,
        description="Exact, alias, or sibling skill found on the candidate's resume",
    )
    evidence_quote: str = Field(
        default="",
        description="Exact sentence or skill snippet from the resume supporting this decision",
    )
    semantic_similarity: float | None = Field(
        default=None,
        description="Cosine similarity score when semantic comparison was computed",
    )
    explanation: str = Field(..., description="Plain-English explanation for the user")

class DocumentChunk(BaseModel):
    """A section-aware chunk of a resume prepared for BM25 and ChromaDB indexing."""

    chunk_id: str = Field(..., description="Deterministic ID: <resume_id>__<section>__<idx>")
    resume_id: str = Field(..., description="Parent resume identifier")
    section: str = Field(..., description="Canonical resume section (experience, projects, skills, etc.)")
    chunk_index: int = Field(..., ge=0, description="Zero-based index within the section")
    text: str = Field(..., description="Clean chunk text stored for retrieval and evidence quoting")
    metadata: dict[str, str | int | float] = Field(
        default_factory=dict,
        description="Flat scalar metadata compatible with ChromaDB filtering",
    )


class RetrievedChunk(BaseModel):
    """A single chunk returned by Vector, BM25, Hybrid, or Reranked retrieval."""

    chunk_id: str
    resume_id: str
    section: str
    text: str
    score: float = Field(..., description="Retrieval relevance score (NOT factual confidence)")
    retrieval_method: Literal["vector", "bm25", "hybrid", "reranked"] = Field(default="vector")
    metadata: dict[str, str | int | float] = Field(default_factory=dict)


class CitedEvidence(BaseModel):
    """A verified source citation linking an AI claim back to an exact resume chunk."""

    citation_id: str = Field(..., description="Short prompt label, e.g. 'E1', 'E2'")
    chunk_id: str = Field(..., description="Exact deterministic chunk ID from vector/BM25 store")
    section: str = Field(..., description="Canonical resume section where the evidence came from")
    quote: str = Field(..., description="Exact chunk text returned to the LLM")
    retrieval_score: float = Field(
        ...,
        description="Retrieval relevance score (NOT factual confidence)",
    )
    retrieval_method: Literal["vector", "bm25", "hybrid", "reranked"] = Field(default="hybrid")


class RAGResponse(BaseModel):
    """Complete evidence-grounded output from ResQ's Hybrid RAG pipeline."""

    query: str
    answer: str
    retrieval_method: Literal["vector", "bm25", "hybrid", "reranked"]
    generation_method: Literal["llm_gemini", "extractive_fallback"]
    retrieved_chunks: list[RetrievedChunk] = Field(default_factory=list)
    citations: list[CitedEvidence] = Field(default_factory=list)
    verified_citation_ids: list[str] = Field(
        default_factory=list,
        description="Citation IDs referenced in the answer that were verified in retrieved context",
    )
    unverified_citation_ids: list[str] = Field(
        default_factory=list,
        description="Any hallucinated citation IDs referenced by the LLM that did NOT exist",
    )
    sufficient_evidence: bool = Field(
        default=False,
        description="True only if relevant evidence chunks were retrieved for the query",
    )
    score_disclaimer: str = Field(
        default=(
            "Retrieval scores measure textual relevance to the query only — "
            "they are NOT factual confidence or hiring probabilities."
        )
    )


class RetrievalComparisonResult(BaseModel):
    """Side-by-side comparison of all 4 retrieval strategies for the same query."""

    query: str
    bm25: list[RetrievedChunk] = Field(default_factory=list)
    vector: list[RetrievedChunk] = Field(default_factory=list)
    hybrid: list[RetrievedChunk] = Field(default_factory=list)
    reranked: list[RetrievedChunk] = Field(default_factory=list)


class ScoringWeights(BaseModel):
    """Configurable, normalized component weights summing to 1.0."""

    skill: float = Field(default=0.40, ge=0.0, le=1.0)
    experience: float = Field(default=0.30, ge=0.0, le=1.0)
    project: float = Field(default=0.20, ge=0.0, le=1.0)
    qualification: float = Field(default=0.10, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def validate_sum_to_one(self) -> ScoringWeights:
        total = self.skill + self.experience + self.project + self.qualification
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"Scoring weights must sum to 1.0 (got {total:.4f}).")
        return self


class ComponentScore(BaseModel):
    """Normalized score, effective weight, and supporting evidence for one scoring pillar."""

    name: str
    raw_score: float = Field(..., ge=0.0, le=1.0, description="Normalized component score (0..1)")
    configured_weight: float = Field(..., ge=0.0, le=1.0)
    effective_weight: float = Field(..., ge=0.0, le=1.0, description="Weight after renormalization")
    weighted_points: float = Field(..., ge=0.0, le=100.0, description="Contribution to 0..100 total")
    applicable: bool = Field(default=True, description="False if JD did not specify this requirement")
    summary: str = Field(..., description="Plain-English explanation of how this score was computed")
    evidence_quotes: list[str] = Field(default_factory=list)


class MatchScoreBreakdown(BaseModel):
    """Complete reproducible, explainable compatibility score report (NOT hiring probability)."""

    resume_id: str
    job_id: str
    overall_score: float = Field(..., ge=0.0, le=100.0, description="Documented alignment score (0..100)")
    alignment_band: Literal[
        "Strong Documented Alignment",
        "Moderate Documented Alignment",
        "Partial Documented Alignment",
        "Low Documented Alignment",
    ]
    weights_used: ScoringWeights
    components: dict[str, ComponentScore]
    skill_matches: list[SkillMatchResult] = Field(default_factory=list)
    missing_required_skills: list[str] = Field(default_factory=list)
    missing_preferred_skills: list[str] = Field(default_factory=list)
    transferable_skills: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)
    score_disclaimer: str = Field(
        default=(
            "This score reflects documented textual alignment between the resume and "
            "job description under fixed experimental weights. It is NOT a hiring probability."
        )
    )

class SkillGapItem(BaseModel):
    """A single assessed skill gap with category, priority, evidence, and actionable explanation."""

    skill: str = Field(..., description="Canonical job skill name")
    importance: Literal["required", "preferred"]
    category: Literal["matched", "partial", "transferable", "missing"]
    priority: Literal["none", "high", "medium", "low"] = Field(
        default="none",
        description="Learning/closing priority: high (missing req), medium (bridge req), low (pref)",
    )
    matched_candidate_skill: str | None = Field(default=None)
    evidence_quote: str = Field(default="")
    explanation: str = Field(..., description="Why this is a strength, bridge, or gap")
    recommended_action: str = Field(
        default="",
        description="Concrete next step grounded in the actual JD requirement and candidate profile",
    )


class ProjectSkillEvidence(BaseModel):
    """Maps an actual resume project to the target job skills it demonstrates."""

    project_name: str
    evidenced_job_skills: list[str] = Field(default_factory=list)
    snippet: str = Field(default="")


class SkillGapReport(BaseModel):
    """Complete, prioritized skill-gap analysis report for one Resume-JD pair."""

    resume_id: str
    job_id: str
    job_title: str
    matched_skills: list[SkillGapItem] = Field(default_factory=list)
    partial_skills: list[SkillGapItem] = Field(default_factory=list)
    transferable_skills: list[SkillGapItem] = Field(default_factory=list)
    missing_skills: list[SkillGapItem] = Field(default_factory=list)
    project_evidence: list[ProjectSkillEvidence] = Field(default_factory=list)
    recommended_skills_to_learn: list[SkillGapItem] = Field(
        default_factory=list,
        description="Ordered list of gaps to address first (high -> medium -> low)",
    )
    coverage_summary: str = Field(..., description="One-line human-readable coverage summary")
    disclaimer: str = Field(
        default=(
            "Gap analysis is strictly based on documented resume evidence and the provided "
            "job description. Missing items reflect 'not evidenced in resume', not assumed inability."
        )
    )

class ExperienceRewrite(BaseModel):
    """Stronger phrasing for an EXISTING resume bullet or project (zero fabricated facts)."""

    source_type: Literal["experience", "project"] = Field(default="experience")
    original_text: str = Field(..., description="Exact original bullet or project line from resume")
    suggested_rewrite: str = Field(
        ...,
        description="Improved phrasing preserving original facts only (placeholders allowed for real metrics)",
    )
    why_better: str = Field(..., description="Brief explanation of how clarity/impact improved")


class NewSkillProjectSuggestion(BaseModel):
    """A NEW skill or portfolio project to undertake in the FUTURE (never claim it's already done)."""

    target_gap_skill: str = Field(..., description="Missing, partial, or transferable gap being addressed")
    priority: Literal["high", "medium", "low"] = Field(default="medium")
    suggestion_type: Literal["skill_to_learn", "portfolio_project", "bridge_exercise"]
    title: str
    description: str
    resume_note: str = Field(
        default="Not yet on resume — only add after completing and verifying this work."
    )


class LearningResource(BaseModel):
    """Verified, reputable official documentation or free learning resource for a gap skill."""

    skill: str
    resource_title: str
    provider: str
    url: str
    cost_tier: Literal["free", "free_tier"] = Field(default="free")


class JobRoleRecommendation(BaseModel):
    """Explainable job-role suggestion based on the candidate's current documented skills."""

    role_title: str
    level: str
    alignment_score: float = Field(..., ge=0.0, le=100.0)
    matched_skills: list[str] = Field(default_factory=list)
    transferable_skills: list[str] = Field(default_factory=list)
    missing_skills: list[str] = Field(default_factory=list)
    rationale: str


class RecommendationLLMPayload(BaseModel):
    """Subset generated by Gemini (keeps verified links and role math deterministic in Python)."""

    existing_experience_rewrites: list[ExperienceRewrite] = Field(default_factory=list)
    new_skills_or_projects_to_learn: list[NewSkillProjectSuggestion] = Field(default_factory=list)
    overall_coaching_note: str = Field(default="")


class RecommendationReport(BaseModel):
    """Complete ethical recommendation report combining rewrites, upskilling, links & role matches."""

    resume_id: str
    job_id: str
    target_role: str
    generation_method: Literal["llm_gemini", "deterministic_fallback"]
    existing_experience_rewrites: list[ExperienceRewrite] = Field(default_factory=list)
    new_skills_or_projects_to_learn: list[NewSkillProjectSuggestion] = Field(default_factory=list)
    learning_resources: list[LearningResource] = Field(default_factory=list)
    recommended_roles: list[JobRoleRecommendation] = Field(default_factory=list)
    overall_coaching_note: str = Field(default="")
    warnings: list[str] = Field(default_factory=list)
    integrity_notice: str = Field(
        default=(
            "ResQ never fabricates candidate achievements. 'Existing Experience Rewrites' "
            "refine facts already on your resume; 'New Skills / Projects' are future steps to complete."
        )
    )
