"""NLP preprocessing, skill normalization, taxonomy management, and
hybrid exact + semantic skill matching for ResQ.
"""

from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal, Protocol

import numpy as np
import spacy
from spacy.language import Language

from config.settings import PROJECT_ROOT
from modules.embeddings import EmbeddingService, cosine_similarity
from schemas.matching import SemanticEvidenceMatch, SkillMatchResult

# Categories that represent conceptual domains (eligible for semantic sentence-evidence matching)
# vs. specific named tools/frameworks (restricted to exact/synonym/transferable matches to prevent false equivalence).
CONCEPTUAL_CATEGORIES = {"AI / Machine Learning", "Concept", "Domain"}
TOOL_ONLY_OVERRIDES = {"Vector Databases"}  # Even if grouped under DB, keep explicit tool/alias check


class EmbedderProtocol(Protocol):
    """Minimal interface so tests can inject a lightweight mock embedder when desired."""

    def embed_texts(self, texts: list[str], normalize: bool = True) -> np.ndarray: ...


@lru_cache(maxsize=1)
def get_spacy_nlp() -> Language:
    """Load and cache spaCy's lightweight English pipeline."""
    try:
        return spacy.load("en_core_web_sm")
    except OSError as exc:
        raise RuntimeError(
            "spaCy model 'en_core_web_sm' is not installed. "
            "Run: python -m spacy download en_core_web_sm"
        ) from exc


def preprocess_text_spacy(text: str) -> list[str]:
    """Tokenize, lowercase, lemmatize, and remove stopwords/punctuation using spaCy."""
    nlp = get_spacy_nlp()
    doc = nlp(text)
    return [
        token.lemma_.lower()
        for token in doc
        if not token.is_space and not token.is_punct and not token.is_stop
    ]


def split_into_sentences(text: str, min_chars: int = 15) -> list[str]:
    """Split resume text into clean individual evidence sentences/bullets using spaCy + line structure."""
    nlp = get_spacy_nlp()
    sentences: list[str] = []
    seen: set[str] = set()

    # Process line-by-line first so resume bullets aren't merged together awkwardly
    for raw_line in text.split("\n"):
        line = raw_line.lstrip("-•* ").strip()
        if len(line) < min_chars:
            continue
        doc = nlp(line)
        for sent in doc.sents:
            cleaned = sent.text.strip()
            if len(cleaned) >= min_chars and cleaned.lower() not in seen:
                seen.add(cleaned.lower())
                sentences.append(cleaned)
    return sentences


class SkillTaxonomy:
    """Manages canonical skills, exact synonyms/aliases, and related-but-distinct sibling skills."""

    def __init__(self, taxonomy_path: Path | None = None) -> None:
        self.path = taxonomy_path or (PROJECT_ROOT / "data" / "processed" / "skill_taxonomy.json")
        self.entries: list[dict[str, Any]] = []
        self.alias_to_canonical: dict[str, str] = {}
        self.canonical_to_category: dict[str, str] = {}
        self.canonical_to_siblings: dict[str, set[str]] = {}
        self.canonical_to_mode: dict[str, Literal["concept", "tool"]] = {}
        self._load()

    def _load(self) -> None:
        if not self.path.exists():
            return
        data = json.loads(self.path.read_text(encoding="utf-8"))
        self.entries = data.get("skills", [])

        for entry in self.entries:
            canonical = entry["canonical"].strip()
            category = entry.get("category", "General")
            self.canonical_to_category[canonical] = category
            self.alias_to_canonical[canonical.lower()] = canonical

            for alias in entry.get("aliases", []):
                self.alias_to_canonical[alias.strip().lower()] = canonical

            # Determine match mode: explicit field if present, else inferred from category
            explicit_mode = entry.get("match_mode")
            if explicit_mode in ("concept", "tool"):
                self.canonical_to_mode[canonical] = explicit_mode
            elif category in CONCEPTUAL_CATEGORIES and canonical not in TOOL_ONLY_OVERRIDES:
                self.canonical_to_mode[canonical] = "concept"
            else:
                self.canonical_to_mode[canonical] = "tool"

        # Second pass: normalize sibling names so lookups work even when aliases are listed
        for entry in self.entries:
            canonical = entry["canonical"].strip()
            normalized_siblings = {
                self.normalize(sib).lower()
                for sib in entry.get("related_transferable", [])
                if sib.strip()
            }
            self.canonical_to_siblings[canonical.lower()] = normalized_siblings

    def normalize(self, skill: str) -> str:
        """Normalize a raw skill string to its canonical taxonomy name (or cleaned original)."""
        cleaned = re.sub(r"\s+", " ", skill).strip(" -•|;:,.")
        return self.alias_to_canonical.get(cleaned.lower(), cleaned)

    def are_synonyms(self, skill_a: str, skill_b: str) -> bool:
        """Return True ONLY when two terms refer to the exact same canonical skill."""
        return self.normalize(skill_a).lower() == self.normalize(skill_b).lower()

    def is_transferable_sibling(self, required_skill: str, candidate_skill: str) -> bool:
        """Return True when candidate_skill is a related-but-distinct sibling of required_skill."""
        req_norm = self.normalize(required_skill).lower()
        cand_norm = self.normalize(candidate_skill).lower()
        if req_norm == cand_norm:
            return False
        return cand_norm in self.canonical_to_siblings.get(req_norm, set())

    def allows_semantic_evidence(self, skill: str) -> bool:
        """Conceptual domains allow semantic sentence matching; specific named tools do not."""
        canonical = self.normalize(skill)
        if canonical in self.canonical_to_mode:
            return self.canonical_to_mode[canonical] == "concept"
        # Unknown multi-word descriptive requirements (e.g., "data visualization") can use semantic matching
        return len(canonical.split()) >= 2


def find_best_semantic_evidence(
    requirement_query: str,
    resume_sentences: list[str],
    embedder: EmbedderProtocol | None = None,
) -> SemanticEvidenceMatch | None:
    """Find the single resume sentence with the highest cosine similarity to a job requirement."""
    if not resume_sentences:
        return None

    service = embedder or EmbeddingService()
    query_vec = service.embed_texts([requirement_query], normalize=True)[0]
    sent_vecs = service.embed_texts(resume_sentences, normalize=True)

    best_idx = 0
    best_score = -1.0
    for idx, vec in enumerate(sent_vecs):
        score = cosine_similarity(query_vec, vec)
        if score > best_score:
            best_score = score
            best_idx = idx

    return SemanticEvidenceMatch(
        requirement=requirement_query,
        evidence_sentence=resume_sentences[best_idx],
        similarity_score=round(best_score, 4),
    )


def _find_literal_evidence_sentence(skill_term: str, resume_sentences: list[str]) -> str:
    """Return the first resume sentence mentioning the matched skill term, if any."""
    pattern = re.compile(rf"(?<!\w){re.escape(skill_term)}(?!\w)", re.IGNORECASE)
    for sent in resume_sentences:
        if pattern.search(sent):
            return sent
    return f"Listed in candidate skills: {skill_term}"


def match_skills(
    job_skills: list[str],
    candidate_skills: list[str],
    resume_text: str,
    importance: Literal["required", "preferred"] = "required",
    taxonomy: SkillTaxonomy | None = None,
    embedder: EmbedderProtocol | None = None,
    semantic_threshold: float = 0.60,
    transferable_credit: float = 0.60,
) -> list[SkillMatchResult]:
    """Match a list of job skills against a candidate's skills and resume text using a 4-stage pipeline:
      1. Exact match (1.0)
      2. Taxonomy Synonym/Alias match (1.0)
      3. Transferable Sibling match (0.60) — guards against false equivalence (e.g., MySQL != PostgreSQL)
      4. Semantic Sentence Evidence match (cosine similarity >= threshold) — for conceptual skills only!
      5. Missing (0.0)
    """
    tax = taxonomy or SkillTaxonomy()
    service = embedder or EmbeddingService()
    resume_sentences = split_into_sentences(resume_text)

    # Precompute candidate skill lookup tables
    cand_raw_lower = {s.strip().lower(): s.strip() for s in candidate_skills if s.strip()}
    cand_canonical_map: dict[str, str] = {}
    for raw_s in candidate_skills:
        norm = tax.normalize(raw_s)
        cand_canonical_map.setdefault(norm.lower(), raw_s.strip())

    # Pre-embed resume sentences ONCE for efficiency instead of re-embedding per skill!
    sent_vecs = (
        service.embed_texts(resume_sentences, normalize=True)
        if resume_sentences
        else np.empty((0, 0), dtype=np.float32)
    )

    results: list[SkillMatchResult] = []

    for req_skill in job_skills:
        canonical_req = tax.normalize(req_skill)
        req_lower = req_skill.strip().lower()
        canonical_lower = canonical_req.lower()

        # --- Stage 1: Exact Keyword Match ---
        if req_lower in cand_raw_lower:
            matched_term = cand_raw_lower[req_lower]
            results.append(
                SkillMatchResult(
                    required_skill=req_skill,
                    canonical_skill=canonical_req,
                    importance=importance,
                    status="exact",
                    match_score=1.0,
                    matched_candidate_skill=matched_term,
                    evidence_quote=_find_literal_evidence_sentence(matched_term, resume_sentences),
                    semantic_similarity=1.0,
                    explanation=f"Exact match: '{matched_term}' is explicitly present on the resume.",
                )
            )
            continue

        # --- Stage 2: True Synonym / Taxonomy Alias Match ---
        if canonical_lower in cand_canonical_map:
            matched_term = cand_canonical_map[canonical_lower]
            results.append(
                SkillMatchResult(
                    required_skill=req_skill,
                    canonical_skill=canonical_req,
                    importance=importance,
                    status="synonym",
                    match_score=1.0,
                    matched_candidate_skill=matched_term,
                    evidence_quote=_find_literal_evidence_sentence(matched_term, resume_sentences),
                    semantic_similarity=1.0,
                    explanation=(
                        f"Synonym match: resume lists '{matched_term}', which normalizes to "
                        f"canonical skill '{canonical_req}'."
                    ),
                )
            )
            continue

        # --- Stage 3: Related-but-Distinct Transferable Sibling Guardrail ---
        # Checked BEFORE semantic embeddings so MySQL is never falsely promoted to PostgreSQL!
        sibling_hit: str | None = None
        for cand_raw in candidate_skills:
            if tax.is_transferable_sibling(canonical_req, cand_raw):
                sibling_hit = cand_raw
                break

        if sibling_hit is not None:
            results.append(
                SkillMatchResult(
                    required_skill=req_skill,
                    canonical_skill=canonical_req,
                    importance=importance,
                    status="transferable",
                    match_score=transferable_credit,
                    matched_candidate_skill=sibling_hit,
                    evidence_quote=_find_literal_evidence_sentence(sibling_hit, resume_sentences),
                    semantic_similarity=None,
                    explanation=(
                        f"Transferable (not equivalent): resume shows '{sibling_hit}', which is "
                        f"related to '{canonical_req}', but direct '{canonical_req}' evidence was not found."
                    ),
                )
            )
            continue

        # --- Stage 4: Semantic Sentence-Evidence Match (Conceptual Skills Only) ---
        best_sent = ""
        best_sim = 0.0
        if len(resume_sentences) > 0 and sent_vecs.size > 0:
            query_text = f"Experience in {canonical_req}."
            q_vec = service.embed_texts([query_text], normalize=True)[0]
            sims = [cosine_similarity(q_vec, sv) for sv in sent_vecs]
            best_idx = int(np.argmax(sims))
            best_sim = round(float(sims[best_idx]), 4)
            best_sent = resume_sentences[best_idx]

        if tax.allows_semantic_evidence(canonical_req) and best_sim >= semantic_threshold:
            results.append(
                SkillMatchResult(
                    required_skill=req_skill,
                    canonical_skill=canonical_req,
                    importance=importance,
                    status="semantic",
                    match_score=round(min(0.95, best_sim), 4),
                    matched_candidate_skill=None,
                    evidence_quote=best_sent,
                    semantic_similarity=best_sim,
                    explanation=(
                        f"Semantic match (cosine={best_sim:.2f}): '{canonical_req}' is not named verbatim, "
                        f"but strongly evidenced by resume sentence: \"{best_sent}\""
                    ),
                )
            )
            continue

        # --- Stage 5: Missing Skill ---
        results.append(
            SkillMatchResult(
                required_skill=req_skill,
                canonical_skill=canonical_req,
                importance=importance,
                status="missing",
                match_score=0.0,
                matched_candidate_skill=None,
                evidence_quote="",
                semantic_similarity=best_sim if best_sent else None,
                explanation=(
                    f"Missing: no direct or sufficient evidence found for '{canonical_req}' "
                    f"(closest resume sentence cosine={best_sim:.2f})."
                ),
            )
        )

    return results

