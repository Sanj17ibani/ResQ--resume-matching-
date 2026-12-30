#single enrtry point orchestration for  all backend modules
"""End-to-end MatchingEngine integration facade for ResQ.

Decouples the Streamlit UI completely from parsing, retrieval, scoring,
gap analysis, LLM calls, and recommendation internals.
"""

from __future__ import annotations

import time
from typing import Callable, Literal

from pydantic import BaseModel, Field

from modules.embeddings import EmbeddingService
from modules.job_analyzer import analyze_job_description
from modules.llm_client import GeminiClient, load_prompt
from modules.rag_pipeline import (
    HybridRAGPipeline,
    build_citations,
    verify_citations,
)
from modules.recommendation_engine import generate_recommendations
from modules.resume_parser import parse_resume_bytes
from modules.scoring_engine import compute_match_score
from modules.skill_extractor import SkillTaxonomy
from modules.skill_gap_analyzer import analyze_skill_gaps
from modules.vector_store import ResumeVectorStore
from schemas.job import ParsedJobDescription
from schemas.matching import (
    MatchScoreBreakdown,
    RAGResponse,
    RecommendationReport,
    ScoringWeights,
    SkillGapReport,
)
from schemas.resume import ParsedResume

ProgressCallback = Callable[[str, float], None]


class AnalysisBundle(BaseModel):
    """Complete integrated output for one Resume-vs-JD analysis run."""

    resume: ParsedResume
    job: ParsedJobDescription
    score_breakdown: MatchScoreBreakdown
    gap_report: SkillGapReport
    explanation_rag: RAGResponse
    recommendations: RecommendationReport
    ingestion_status: str = Field(default="indexed")
    timings_ms: dict[str, float] = Field(default_factory=dict)
    llm_tokens_used: int = Field(default=0, ge=0)
    llm_estimated_cost_usd: float = Field(default=0.0, ge=0.0)


class MatchingEngine:
    """High-level orchestrator running the entire ResQ Hybrid RAG workflow."""

    def __init__(
        self,
        vector_store: ResumeVectorStore | None = None,
        embedder: EmbeddingService | None = None,
        taxonomy: SkillTaxonomy | None = None,
        llm_client: GeminiClient | None = None,
    ) -> None:
        self.embedder = embedder or EmbeddingService()
        self.taxonomy = taxonomy or SkillTaxonomy()
        self.vector_store = vector_store or ResumeVectorStore(embedder=self.embedder)
        self.rag_pipeline = HybridRAGPipeline(vector_store=self.vector_store)
        self.llm_client = llm_client or GeminiClient()

    def parse_resume(self, file_bytes: bytes, filename: str) -> ParsedResume:
        return parse_resume_bytes(file_bytes=file_bytes, filename=filename)

    def analyze_job(self, job_text: str, use_llm: bool = False) -> ParsedJobDescription:
        return analyze_job_description(raw_text=job_text, use_llm=use_llm)

    def _build_match_explanation_rag(
        self,
        resume: ParsedResume,
        job: ParsedJobDescription,
        breakdown: MatchScoreBreakdown,
        retrieval_mode: Literal["bm25", "vector", "hybrid", "reranked"],
        use_llm: bool,
    ) -> RAGResponse:
        """Retrieve supporting resume evidence and produce a citation-verified explanation."""
        req_text = ", ".join(job.required_skills[:8])
        query = f"Evidence for {job.job_title} requirements: {req_text}".strip()

        chunks = self.rag_pipeline.retriever.retrieve(
            query=query,
            mode=retrieval_mode,
            top_k=4,
            resume_id=resume.resume_id,
        )
        citations = build_citations(chunks)

        if not citations:
            return RAGResponse(
                query=query,
                answer="Insufficient evidence found in the resume to support this match.",
                retrieval_method=retrieval_mode,
                generation_method="extractive_fallback",
                retrieved_chunks=[],
                citations=[],
                sufficient_evidence=False,
            )

        if use_llm and self.llm_client.is_configured:
            try:
                score_lines = [
                    f"Overall Documented Alignment: {breakdown.overall_score:.1f}/100 ({breakdown.alignment_band})",
                ]
                for key in ("skill", "experience", "project", "qualification"):
                    c = breakdown.components[key]
                    score_lines.append(f"- {c.name}: {c.raw_score:.0%} (weight {c.effective_weight:.0%}, {c.weighted_points:.1f} pts)")
                if breakdown.missing_required_skills:
                    score_lines.append(f"Missing Required: {', '.join(breakdown.missing_required_skills)}")
                if breakdown.transferable_skills:
                    score_lines.append(f"Transferable: {', '.join(breakdown.transferable_skills)}")

                ev_block = "\n\n".join(
                    f'[{c.citation_id}] (section="{c.section}", chunk_id="{c.chunk_id}")\n{c.quote}'
                    for c in citations
                )
                prompt = load_prompt(
                    "explainable_match",
                    query=query,
                    score_summary="\n".join(score_lines),
                    evidence_context=ev_block,
                )
                res = self.llm_client.generate_text(prompt, task="reasoning")
                verified, unverified = verify_citations(res.text, citations)
                return RAGResponse(
                    query=query,
                    answer=res.text,
                    retrieval_method=retrieval_mode,
                    generation_method="llm_gemini",
                    retrieved_chunks=chunks,
                    citations=citations,
                    verified_citation_ids=verified,
                    unverified_citation_ids=unverified,
                    sufficient_evidence=True,
                )
            except Exception:
                pass  # Fall through cleanly to deterministic extractive explanation

        # Deterministic citation-backed explanation (always verifiable!)
        bullet_lines = [
            f"Overall documented alignment is **{breakdown.overall_score:.1f}/100** "
            f"({breakdown.alignment_band}). Note: this is **not** a hiring probability."
        ]
        for key in ("skill", "experience", "project", "qualification"):
            c = breakdown.components[key]
            bullet_lines.append(f"- **{c.name}**: `{c.weighted_points:.1f} pts` ({c.raw_score:.0%}) — {c.summary}")

        bullet_lines.append("\n**Top Retrieved Evidence Excerpts:**")
        for c in citations:
            snippet = c.quote.replace("\n", " ").strip()[:200]
            bullet_lines.append(f"- [{c.citation_id}] (`{c.section}`): \"{snippet}\"")

        answer = "\n".join(bullet_lines)
        verified, unverified = verify_citations(answer, citations)
        return RAGResponse(
            query=query,
            answer=answer,
            retrieval_method=retrieval_mode,
            generation_method="extractive_fallback",
            retrieved_chunks=chunks,
            citations=citations,
            verified_citation_ids=verified,
            unverified_citation_ids=unverified,
            sufficient_evidence=True,
        )

    def run_full_analysis(
        self,
        resume: ParsedResume,
        job: ParsedJobDescription,
        retrieval_mode: Literal["bm25", "vector", "hybrid", "reranked"] = "hybrid",
        use_llm: bool = False,
        weights: ScoringWeights | None = None,
        progress_cb: ProgressCallback | None = None,
    ) -> AnalysisBundle:
        """Run the complete ResQ pipeline from ParsedResume + ParsedJobDescription."""
        def _notify(msg: str, pct: float) -> None:
            if progress_cb:
                progress_cb(msg, pct)

        timings: dict[str, float] = {}
        start_tokens = self.llm_client.session_usage.total_tokens
        start_cost = self.llm_client.session_usage.estimated_cost_usd

        # 1. Index resume into ChromaDB & refresh BM25 cache
        _notify("Indexing resume chunks (ChromaDB + BM25)...", 0.15)
        t0 = time.perf_counter()
        ingest_info = self.rag_pipeline.ingest_resume(resume)
        timings["ingestion_ms"] = round((time.perf_counter() - t0) * 1000, 1)

        # 2. Deterministic 4-component scoring
        _notify("Computing deterministic explainable match score...", 0.40)
        t0 = time.perf_counter()
        breakdown = compute_match_score(
            resume=resume,
            job=job,
            weights=weights,
            taxonomy=self.taxonomy,
            embedder=self.embedder,
        )
        timings["scoring_ms"] = round((time.perf_counter() - t0) * 1000, 1)

        # 3. Prioritized Skill Gap Analysis
        _notify("Analyzing matched, partial, transferable & missing skills...", 0.60)
        t0 = time.perf_counter()
        gap_report = analyze_skill_gaps(
            resume=resume,
            job=job,
            score_breakdown=breakdown,
            taxonomy=self.taxonomy,
        )
        timings["gap_analysis_ms"] = round((time.perf_counter() - t0) * 1000, 1)

        # 4. Hybrid RAG Evidence & Explanation
        _notify(f"Retrieving evidence via {retrieval_mode.upper()} RAG...", 0.78)
        t0 = time.perf_counter()
        rag_response = self._build_match_explanation_rag(
            resume=resume,
            job=job,
            breakdown=breakdown,
            retrieval_mode=retrieval_mode,
            use_llm=use_llm,
        )
        timings["rag_explanation_ms"] = round((time.perf_counter() - t0) * 1000, 1)

        # 5. Ethical AI Recommendations & Role Matching
        _notify("Generating ethical rewrites, learning plan & role matches...", 0.92)
        t0 = time.perf_counter()
        recommendations = generate_recommendations(
            resume=resume,
            gap_report=gap_report,
            use_llm=use_llm,
            llm_client=self.llm_client,
            taxonomy=self.taxonomy,
        )
        timings["recommendations_ms"] = round((time.perf_counter() - t0) * 1000, 1)
        timings["total_ms"] = round(sum(timings.values()), 1)

        _notify("Analysis complete!", 1.0)
        return AnalysisBundle(
            resume=resume,
            job=job,
            score_breakdown=breakdown,
            gap_report=gap_report,
            explanation_rag=rag_response,
            recommendations=recommendations,
            ingestion_status=str(ingest_info.get("status", "indexed")),
            timings_ms=timings,
            llm_tokens_used=max(0, self.llm_client.session_usage.total_tokens - start_tokens),
            llm_estimated_cost_usd=round(
                max(0.0, self.llm_client.session_usage.estimated_cost_usd - start_cost), 6
            ),
        )

    def delete_resume_data(self, resume_id: str) -> int:
        """Remove a candidate's stored vectors & cached BM25 chunks (privacy control)."""
        deleted = self.vector_store.delete_resume(resume_id)
        self.rag_pipeline.retriever.invalidate_cache(resume_id)
        return deleted