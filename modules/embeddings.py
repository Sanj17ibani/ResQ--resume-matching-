"""Local Sentence Transformers embedding service and cosine similarity utilities."""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from sentence_transformers import SentenceTransformer

from config.settings import get_settings


@lru_cache(maxsize=2)
def load_embedding_model(model_name: str) -> SentenceTransformer:
    """Load and cache a SentenceTransformer model so it stays in memory across calls."""
    return SentenceTransformer(model_name)


def cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    """Compute cosine similarity between two 1D vectors safely (handles zero vectors)."""
    a = np.asarray(vec_a, dtype=np.float32)
    b = np.asarray(vec_b, dtype=np.float32)
    norm_a = float(np.linalg.norm(a))
    norm_b = float(np.linalg.norm(b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    score = float(np.dot(a, b) / (norm_a * norm_b))
    # Clip floating-point rounding drift (e.g., 1.0000001 -> 1.0)
    return max(-1.0, min(1.0, score))


class EmbeddingService:
    """Clean wrapper around SentenceTransformer for single and batch text embeddings."""

    def __init__(self, model_name: str | None = None) -> None:
        self.model_name = model_name or get_settings().embedding_model

    @property
    def model(self) -> SentenceTransformer:
        return load_embedding_model(self.model_name)

    def embed_texts(self, texts: list[str], normalize: bool = True) -> np.ndarray:
        """Encode a list of texts into a 2D NumPy float32 array of shape (N, dim)."""
        if not texts:
            return np.empty((0, 0), dtype=np.float32)
        vectors = self.model.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=normalize,
            show_progress_bar=False,
        )
        return np.asarray(vectors, dtype=np.float32)

    def embed_text(self, text: str, normalize: bool = True) -> np.ndarray:
        """Encode a single text string into a 1D NumPy float32 vector."""
        return self.embed_texts([text], normalize=normalize)[0]

    def similarity(self, text_a: str, text_b: str) -> float:
        """Compute semantic cosine similarity directly between two text strings."""
        vecs = self.embed_texts([text_a, text_b], normalize=True)
        return cosine_similarity(vecs[0], vecs[1])

