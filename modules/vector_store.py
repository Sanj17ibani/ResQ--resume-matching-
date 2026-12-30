
"""Persistent ChromaDB vector store and section-aware resume chunker for ResQ."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Protocol

import chromadb
import numpy as np

from config.settings import get_settings
from modules.embeddings import EmbeddingService
from schemas.matching import DocumentChunk, RetrievedChunk
from schemas.resume import ParsedResume


class EmbedderProtocol(Protocol):
    """Minimal embedding interface allowing fast mock embedders in unit tests."""

    def embed_texts(self, texts: list[str], normalize: bool = True) -> np.ndarray: ...


def _split_section_text(
    text: str,
    max_chunk_chars: int = 450,
    overlap_chars: int = 60,
) -> list[str]:
    """Split a single resume section along line/bullet boundaries without cutting words in half."""
    cleaned = text.strip()
    if not cleaned:
        return []
    if len(cleaned) <= max_chunk_chars:
        return [cleaned]

    lines = [ln.strip() for ln in cleaned.split("\n") if ln.strip()]
    chunks: list[str] = []
    current_lines: list[str] = []
    current_len = 0

    for line in lines:
        # If a single very long line exceeds max_chunk_chars, slice it cleanly on word boundaries
        if len(line) > max_chunk_chars:
            if current_lines:
                chunks.append("\n".join(current_lines))
                current_lines = []
                current_len = 0
            words = line.split()
            buf: list[str] = []
            buf_len = 0
            for word in words:
                if buf and buf_len + len(word) + 1 > max_chunk_chars:
                    chunks.append(" ".join(buf))
                    # Keep a small word tail for overlap continuity
                    tail = " ".join(buf)[-overlap_chars:].strip()
                    buf = [tail, word] if tail else [word]
                    buf_len = len(" ".join(buf))
                else:
                    buf.append(word)
                    buf_len += len(word) + (1 if buf_len else 0)
            if buf:
                chunks.append(" ".join(buf))
            continue

        # Normal line packing with overlap of the previous line when starting a new chunk
        if current_lines and current_len + len(line) + 1 > max_chunk_chars:
            chunks.append("\n".join(current_lines))
            prev_tail = current_lines[-1]
            if overlap_chars > 0 and len(prev_tail) <= overlap_chars * 2:
                current_lines = [prev_tail, line]
                current_len = len(prev_tail) + len(line) + 1
            else:
                current_lines = [line]
                current_len = len(line)
        else:
            current_lines.append(line)
            current_len += len(line) + (1 if current_len else 0)

    if current_lines:
        chunks.append("\n".join(current_lines))

    return chunks


def chunk_parsed_resume(
    parsed_resume: ParsedResume,
    max_chunk_chars: int = 450,
    overlap_chars: int = 60,
) -> list[DocumentChunk]:
    """Convert a ParsedResume into section-aware DocumentChunks with deterministic IDs."""
    doc_hash = hashlib.sha256(parsed_resume.cleaned_text.encode("utf-8")).hexdigest()[:16]
    sections_to_chunk = parsed_resume.sections or {"full_text": parsed_resume.cleaned_text}

    chunks: list[DocumentChunk] = []
    for section_name, section_text in sections_to_chunk.items():
        # Skip header-only contact block if other richer sections exist
        if section_name == "header" and len(sections_to_chunk) > 1:
            continue

        pieces = _split_section_text(
            section_text,
            max_chunk_chars=max_chunk_chars,
            overlap_chars=overlap_chars,
        )
        for idx, piece in enumerate(pieces):
            chunk_id = f"{parsed_resume.resume_id}__{section_name}__{idx:02d}"
            chunks.append(
                DocumentChunk(
                    chunk_id=chunk_id,
                    resume_id=parsed_resume.resume_id,
                    section=section_name,
                    chunk_index=idx,
                    text=piece,
                    metadata={
                        "resume_id": parsed_resume.resume_id,
                        "source_filename": parsed_resume.source_filename,
                        "section": section_name,
                        "chunk_index": idx,
                        "char_length": len(piece),
                        "doc_hash": doc_hash,
                    },
                )
            )
    return chunks


class ResumeVectorStore:
    """ChromaDB-backed vector store for resume chunks with metadata filtering and dedup/update safety."""

    def __init__(
        self,
        persist_dir: Path | str | None = None,
        collection_name: str = "resq_resumes",
        embedder: EmbedderProtocol | None = None,
    ) -> None:
        self.persist_dir = Path(persist_dir) if persist_dir else get_settings().chroma_path
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.collection_name = collection_name
        self.embedder = embedder or EmbeddingService()

        # PersistentClient saves vectors & metadata to disk automatically
        self.client = chromadb.PersistentClient(path=str(self.persist_dir))
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def count(self) -> int:
        """Return total number of chunks currently stored in the collection."""
        return int(self.collection.count())

    def delete_resume(self, resume_id: str) -> int:
        """Delete all stored chunks belonging to `resume_id` (supports updates & privacy deletion)."""
        existing = self.collection.get(where={"resume_id": resume_id}, include=[])
        ids = existing.get("ids", [])
        if ids:
            self.collection.delete(ids=ids)
        return len(ids)

    def index_resume(
        self,
        parsed_resume: ParsedResume,
        max_chunk_chars: int = 450,
        overlap_chars: int = 60,
        replace_existing: bool = True,
    ) -> dict[str, Any]:
        """Chunk, embed, and store a resume while preventing duplicates and stale orphan chunks."""
        chunks = chunk_parsed_resume(
            parsed_resume,
            max_chunk_chars=max_chunk_chars,
            overlap_chars=overlap_chars,
        )
        if not chunks:
            return {
                "status": "empty",
                "resume_id": parsed_resume.resume_id,
                "chunks_indexed": 0,
            }

        new_doc_hash = str(chunks[0].metadata["doc_hash"])

        # Check if this resume_id is already indexed
        existing = self.collection.get(
            where={"resume_id": parsed_resume.resume_id},
            include=["metadatas"],
        )
        existing_ids = existing.get("ids", [])
        existing_metas = existing.get("metadatas") or []

        # Duplicate check: same resume_id, same content hash, and same chunk count -> skip!
        if (
            existing_ids
            and len(existing_ids) == len(chunks)
            and all(m.get("doc_hash") == new_doc_hash for m in existing_metas)
        ):
            return {
                "status": "unchanged",
                "resume_id": parsed_resume.resume_id,
                "chunks_indexed": len(existing_ids),
            }

        # Update safety: remove old chunks BEFORE upserting so fewer chunks never leave orphans
        deleted_old = 0
        if existing_ids and replace_existing:
            deleted_old = self.delete_resume(parsed_resume.resume_id)

        # Prefix section label into the embedded string for sharper section-aware semantics,
        # while storing the clean original chunk text in ChromaDB documents!
        texts_to_embed = [f"[{c.section.upper()}] {c.text}" for c in chunks]
        vectors = self.embedder.embed_texts(texts_to_embed, normalize=True).tolist()

        self.collection.upsert(
            ids=[c.chunk_id for c in chunks],
            documents=[c.text for c in chunks],
            embeddings=vectors,
            metadatas=[c.metadata for c in chunks],
        )

        return {
            "status": "updated" if deleted_old > 0 else "indexed",
            "resume_id": parsed_resume.resume_id,
            "chunks_indexed": len(chunks),
            "old_chunks_removed": deleted_old,
        }

    def get_resume_chunks(self, resume_id: str) -> list[DocumentChunk]:
        """Retrieve all stored DocumentChunks for a given resume_id, ordered by section & index."""
        res = self.collection.get(
            where={"resume_id": resume_id},
            include=["documents", "metadatas"],
        )
        ids = res.get("ids", [])
        docs = res.get("documents") or []
        metas = res.get("metadatas") or []

        chunks: list[DocumentChunk] = []
        for cid, doc, meta in zip(ids, docs, metas):
            chunks.append(
                DocumentChunk(
                    chunk_id=cid,
                    resume_id=str(meta.get("resume_id", resume_id)),
                    section=str(meta.get("section", "other")),
                    chunk_index=int(meta.get("chunk_index", 0)),
                    text=str(doc),
                    metadata=dict(meta),
                )
            )
        return sorted(chunks, key=lambda c: (c.section, c.chunk_index))

    def list_indexed_resumes(self) -> list[str]:
        """Return sorted unique resume_ids stored in this collection."""
        if self.count() == 0:
            return []
        res = self.collection.get(include=["metadatas"])
        metas = res.get("metadatas") or []
        return sorted({str(m["resume_id"]) for m in metas if "resume_id" in m})

    def _build_where_filter(
        self,
        resume_id: str | None = None,
        section: str | None = None,
    ) -> dict[str, Any] | None:
        """Build a valid ChromaDB `where` filter supporting 0, 1, or 2 conditions."""
        clauses: list[dict[str, str]] = []
        if resume_id:
            clauses.append({"resume_id": resume_id})
        if section:
            clauses.append({"section": section})

        if not clauses:
            return None
        if len(clauses) == 1:
            return clauses[0]
        return {"$and": clauses}

    def search(
        self,
        query: str,
        top_k: int = 5,
        resume_id: str | None = None,
        section: str | None = None,
    ) -> list[RetrievedChunk]:
        """Run cosine similarity search with optional resume_id and section metadata filters."""
        if not query.strip() or self.count() == 0:
            return []

        where_filter = self._build_where_filter(resume_id=resume_id, section=section)

        # Count matching records first so n_results never exceeds available chunks in ChromaDB
        if where_filter is not None:
            matching = self.collection.get(where=where_filter, include=[])
            available = len(matching.get("ids", []))
        else:
            available = self.count()

        if available == 0:
            return []

        n_results = min(top_k, available)
        query_vec = self.embedder.embed_texts([query], normalize=True)[0].tolist()

        raw = self.collection.query(
            query_embeddings=[query_vec],
            n_results=n_results,
            where=where_filter,
            include=["documents", "metadatas", "distances"],
        )

        ids = (raw.get("ids") or [[]])[0]
        docs = (raw.get("documents") or [[]])[0]
        metas = (raw.get("metadatas") or [[]])[0]
        dists = (raw.get("distances") or [[]])[0]

        results: list[RetrievedChunk] = []
        for cid, doc, meta, dist in zip(ids, docs, metas, dists):
            # ChromaDB cosine space returns distance = 1 - cosine_similarity
            similarity = round(max(0.0, min(1.0, 1.0 - float(dist))), 4)
            results.append(
                RetrievedChunk(
                    chunk_id=cid,
                    resume_id=str(meta.get("resume_id", "")),
                    section=str(meta.get("section", "other")),
                    text=str(doc),
                    score=similarity,
                    retrieval_method="vector",
                    metadata=dict(meta),
                )
            )
        return results