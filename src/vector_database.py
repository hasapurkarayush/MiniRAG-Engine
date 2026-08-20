"""In-memory FAISS vector index and retrieval result types."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import faiss
import numpy as np


@dataclass(frozen=True)
class DocumentChunk:
    """A chunk plus the source information required for a useful result."""

    document_name: str
    text: str
    chunk_number: int


@dataclass(frozen=True)
class SearchResult:
    """A retrieved chunk and its cosine similarity to the query."""

    document_name: str
    text: str
    chunk_number: int
    score: float


class VectorDatabase:
    """Use FAISS inner-product search over normalized vectors (cosine similarity)."""

    def __init__(self) -> None:
        self._index: faiss.Index | None = None
        self._chunks: list[DocumentChunk] = []

    @property
    def size(self) -> int:
        return len(self._chunks)

    def clear(self) -> None:
        """Discard indexed vectors and their corresponding metadata."""
        self._index = None
        self._chunks.clear()

    def add(self, embeddings: np.ndarray, chunks: Sequence[DocumentChunk]) -> None:
        """Create or extend a FAISS index with normalized chunk embeddings."""
        vectors = np.asarray(embeddings, dtype=np.float32)
        if vectors.ndim != 2 or vectors.shape[0] == 0:
            raise ValueError("embeddings must be a non-empty two-dimensional array.")
        if vectors.shape[0] != len(chunks):
            raise ValueError("Each embedding must have exactly one document chunk.")

        if self._index is None:
            self._index = faiss.IndexFlatIP(vectors.shape[1])
        elif self._index.d != vectors.shape[1]:
            raise ValueError("Embedding dimensions do not match the existing index.")

        self._index.add(np.ascontiguousarray(vectors))
        self._chunks.extend(chunks)

    def search(self, query_embedding: np.ndarray, top_k: int = 3) -> list[SearchResult]:
        """Return up to top_k highest-cosine-similarity chunks."""
        if self._index is None or not self._chunks:
            return []
        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")

        query = np.asarray(query_embedding, dtype=np.float32).reshape(1, -1)
        if query.shape[1] != self._index.d:
            raise ValueError("Query embedding dimension does not match the index.")
        scores, indices = self._index.search(query, min(top_k, len(self._chunks)))

        return [
            SearchResult(
                document_name=self._chunks[index].document_name,
                text=self._chunks[index].text,
                chunk_number=self._chunks[index].chunk_number,
                score=float(score),
            )
            for score, index in zip(scores[0], indices[0])
            if index != -1
        ]
