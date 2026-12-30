
"""Keyword (BM25), Semantic (ChromaDB), Hybrid (RRF), and Reranked retrieval for ResQ."""
#tokeniser for BM25: for preserving tokens for c++,nodejs,scikit-learn etc

from __future__ import annotations

import math
import re
from functools import lru_cache
from typing import Any, Literal, Protocol

from rank_bm25 import BM25Plus

from modules.vector_store import ResumeVectorStore
from schemas.matching import DocumentChunk, RetrievedChunk, RetrievalComparisonResult

# Preserves technical terms like c++, c#, node.js, scikit-learn, f1, bm25
BM25_TOKEN_RE = re.compile(r"[a-zA-Z]\+\+|[a-zA-Z]#|[a-zA-Z0-9]+(?:[+#._-][a-zA-Z0-9]+)*")

# Small English stopwords to prevent noise like "in", "the", "with" dominating keyword matches
STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has",
    "in", "is", "it", "of", "on", "or", "that", "the", "to", "using", "was",
    "with", "experience", "strong", "skills", "knowledge", "hands-on",
}

DEFAULT_RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


class RerankerProtocol(Protocol):
    """Minimal interface allowing fast mock rerankers in unit tests."""

    def predict(self, pairs: list[tuple[str, str]]) -> list[float]: ...


@lru_cache(maxsize=1)
def _load_cross_encoder(model_name: str) -> Any:
    """Lazy-load and cache the Cross-Encoder model only when reranking is requested."""
    from sentence_transformers import CrossEncoder

    return CrossEncoder(model_name)


def tokenize_for_bm25(text: str) -> list[str]:
    """Lowercase and tokenize text while preserving technical identifiers."""
    tokens = [m.group(0).lower() for m in BM25_TOKEN_RE.finditer(text)]
    return [tok for tok in tokens if tok not in STOPWORDS and len(tok) > 1 or tok in {"r", "c"}]


class BM25Retriever:
    """In-memory BM25Plus keyword retriever over DocumentChunks with metadata filtering."""

    def __init__(self, chunks: list[DocumentChunk] | None = None) -> None:
        self.chunks: list[DocumentChunk] = []
        self._tokenized_docs: list[list[str]] = []
        self._token_sets: list[set[str]] = []
        self._bm25: BM25Plus | None = None
        if chunks:
            self.index_chunks(chunks)

    def index_chunks(self, chunks: list[DocumentChunk]) -> None:
        """Build or rebuild the BM25 index from a list of DocumentChunks."""
        self.chunks = list(chunks)
        self._tokenized_docs = []
        self._token_sets = []

        for chunk in self.chunks:
            # Include section name so queries like "projects with Python" boost project chunks
            tokens = tokenize_for_bm25(f"{chunk.section} {chunk.text}")
            self._tokenized_docs.append(tokens)
            self._token_sets.append(set(tokens))

        if self._tokenized_docs:
            self._bm25 = BM25Plus(self._tokenized_docs)
        else:
            self._bm25 = None

    def search(
        self,
        query: str,
        top_k: int = 5,
        resume_id: str | None = None,
        section: str | None = None,
    ) -> list[RetrievedChunk]:
        """Search indexed chunks by lexical keyword overlap scored via BM25Plus."""
        if not self._bm25 or not query.strip():
            return []

        query_tokens = tokenize_for_bm25(query)
        if not query_tokens:
            return []
        query_set = set(query_tokens)

        raw_scores = self._bm25.get_scores(query_tokens)
        candidates: list[RetrievedChunk] = []

        for idx, chunk in enumerate(self.chunks):
            if resume_id and chunk.resume_id != resume_id:
                continue
            if section and chunk.section != section:
                continue

            # Explicit overlap guard: BM25Plus adds a baseline delta even to non-matching docs,
            # so exclude chunks that share ZERO tokens with the query!
            if not (query_set & self._token_sets[idx]):
                continue

            score = round(float(raw_scores[idx]), 4)
            candidates.append(
                RetrievedChunk(
                    chunk_id=chunk.chunk_id,
                    resume_id=chunk.resume_id,
                    section=chunk.section,
                    text=chunk.text,
                    score=score,
                    retrieval_method="bm25",
                    metadata=dict(chunk.metadata),
                )
            )

        candidates.sort(key=lambda r: r.score, reverse=True)
        return candidates[:top_k]


def reciprocal_rank_fusion(
    bm25_results: list[RetrievedChunk],
    vector_results: list[RetrievedChunk],
    top_k: int = 5,
    rrf_k: int = 60,
    bm25_weight: float = 0.5,
    vector_weight: float = 0.5,
) -> list[RetrievedChunk]:
    """Merge keyword and vector ranked lists using Reciprocal Rank Fusion (RRF).

    Formula: score(d) = w_bm25 / (k + rank_bm25) + w_vec / (k + rank_vec)
    Ranks are 1-indexed. Avoids raw score-scale mismatch between BM25 and cosine similarity.
    """
    fused_scores: dict[str, float] = {}
    chunk_map: dict[str, RetrievedChunk] = {}

    for rank, item in enumerate(bm25_results, start=1):
        fused_scores[item.chunk_id] = fused_scores.get(item.chunk_id, 0.0) + (
            bm25_weight / (rrf_k + rank)
        )
        chunk_map.setdefault(item.chunk_id, item)

    for rank, item in enumerate(vector_results, start=1):
        fused_scores[item.chunk_id] = fused_scores.get(item.chunk_id, 0.0) + (
            vector_weight / (rrf_k + rank)
        )
        chunk_map.setdefault(item.chunk_id, item)

    ranked_ids = sorted(fused_scores.items(), key=lambda pair: pair[1], reverse=True)

    results: list[RetrievedChunk] = []
    for chunk_id, rrf_score in ranked_ids[:top_k]:
        base = chunk_map[chunk_id]
        results.append(
            RetrievedChunk(
                chunk_id=base.chunk_id,
                resume_id=base.resume_id,
                section=base.section,
                text=base.text,
                score=round(rrf_score, 6),
                retrieval_method="hybrid",
                metadata=dict(base.metadata),
            )
        )
    return results


def _sigmoid(x: float) -> float:
    """Convert raw Cross-Encoder logit into an intuitive 0..1 relevance scale."""
    return 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, x))))


class CrossEncoderReranker:
    """Optional neural reranker scoring (query, chunk) pairs jointly."""

    def __init__(
        self,
        model_name: str = DEFAULT_RERANKER_MODEL,
        model: RerankerProtocol | None = None,
    ) -> None:
        self.model_name = model_name
        self._model = model

    @property
    def model(self) -> RerankerProtocol:
        if self._model is None:
            self._model = _load_cross_encoder(self.model_name)
        return self._model

    def rerank(
        self,
        query: str,
        candidates: list[RetrievedChunk],
        top_k: int = 5,
    ) -> list[RetrievedChunk]:
        """Re-score and re-sort retrieved chunks using joint Cross-Encoder attention."""
        if not candidates or not query.strip():
            return []

        pairs = [(query, f"[{c.section.upper()}] {c.text}") for c in candidates]
        raw_logits = self.model.predict(pairs)

        reranked: list[RetrievedChunk] = []
        for cand, logit in zip(candidates, raw_logits):
            norm_score = round(_sigmoid(float(logit)), 4)
            reranked.append(
                RetrievedChunk(
                    chunk_id=cand.chunk_id,
                    resume_id=cand.resume_id,
                    section=cand.section,
                    text=cand.text,
                    score=norm_score,
                    retrieval_method="reranked",
                    metadata={**cand.metadata, "raw_rerank_logit": round(float(logit), 4)},
                )
            )

        reranked.sort(key=lambda r: r.score, reverse=True)
        return reranked[:top_k]


class HybridRetriever:
    """Unified retriever supporting 'bm25', 'vector', 'hybrid', and 'reranked' modes."""

    def __init__(
        self,
        vector_store: ResumeVectorStore,
        reranker: CrossEncoderReranker | None = None,
        rrf_k: int = 60,
        bm25_weight: float = 0.45,
        vector_weight: float = 0.55,
    ) -> None:
        self.vector_store = vector_store
        self.reranker = reranker
        self.rrf_k = rrf_k
        self.bm25_weight = bm25_weight
        self.vector_weight = vector_weight
        self._bm25_cache: dict[str, BM25Retriever] = {}

    def _get_bm25(self, resume_id: str | None = None) -> BM25Retriever:
        """Build/fetch BM25 index synced directly from ChromaDB's stored chunks."""
        cache_key = resume_id or "__ALL__"
        if resume_id:
            chunks = self.vector_store.get_resume_chunks(resume_id)
        else:
            chunks = []
            for rid in self.vector_store.list_indexed_resumes():
                chunks.extend(self.vector_store.get_resume_chunks(rid))

        # Rebuild if chunk count changed (handles updates & deletions seamlessly)
        cached = self._bm25_cache.get(cache_key)
        if cached is not None and len(cached.chunks) == len(chunks):
            cached_ids = {c.chunk_id for c in cached.chunks}
            if cached_ids == {c.chunk_id for c in chunks}:
                return cached

        retriever = BM25Retriever(chunks)
        self._bm25_cache[cache_key] = retriever
        return retriever

    def invalidate_cache(self, resume_id: str | None = None) -> None:
        """Clear cached BM25 indexes after document updates or deletions."""
        if resume_id:
            self._bm25_cache.pop(resume_id, None)
            self._bm25_cache.pop("__ALL__", None)
        else:
            self._bm25_cache.clear()

    def retrieve(
        self,
        query: str,
        mode: Literal["bm25", "vector", "hybrid", "reranked"] = "hybrid",
        top_k: int = 5,
        candidate_pool: int = 10,
        resume_id: str | None = None,
        section: str | None = None,
    ) -> list[RetrievedChunk]:
        """Run retrieval using the chosen strategy with optional resume/section filters."""
        if mode == "bm25":
            return self._get_bm25(resume_id).search(
                query=query, top_k=top_k, resume_id=resume_id, section=section
            )

        if mode == "vector":
            return self.vector_store.search(
                query=query, top_k=top_k, resume_id=resume_id, section=section
            )

        # Hybrid RRF pulls a slightly larger candidate pool from both legs before fusing
        pool_size = max(candidate_pool, top_k)
        bm25_hits = self._get_bm25(resume_id).search(
            query=query, top_k=pool_size, resume_id=resume_id, section=section
        )
        vector_hits = self.vector_store.search(
            query=query, top_k=pool_size, resume_id=resume_id, section=section
        )
        hybrid_hits = reciprocal_rank_fusion(
            bm25_results=bm25_hits,
            vector_results=vector_hits,
            top_k=pool_size if mode == "reranked" else top_k,
            rrf_k=self.rrf_k,
            bm25_weight=self.bm25_weight,
            vector_weight=self.vector_weight,
        )

        if mode == "hybrid":
            return hybrid_hits[:top_k]

        # mode == "reranked": apply Cross-Encoder over top hybrid candidates
        reranker = self.reranker or CrossEncoderReranker()
        return reranker.rerank(query=query, candidates=hybrid_hits, top_k=top_k)

    def compare_methods(
        self,
        query: str,
        top_k: int = 3,
        resume_id: str | None = None,
        section: str | None = None,
        include_reranker: bool = True,
    ) -> RetrievalComparisonResult:
        """Compare Keyword, Semantic, Hybrid, and Hybrid+Reranked results for one query."""
        bm25_res = self.retrieve(query, mode="bm25", top_k=top_k, resume_id=resume_id, section=section)
        vector_res = self.retrieve(query, mode="vector", top_k=top_k, resume_id=resume_id, section=section)
        hybrid_res = self.retrieve(query, mode="hybrid", top_k=top_k, resume_id=resume_id, section=section)
        reranked_res = (
            self.retrieve(query, mode="reranked", top_k=top_k, resume_id=resume_id, section=section)
            if include_reranker
            else []
        )
        return RetrievalComparisonResult(
            query=query,
            bm25=bm25_res,
            vector=vector_res,
            hybrid=hybrid_res,
            reranked=reranked_res,
        )