"""Local sentence-transformer embeddings for semantic document search."""

from __future__ import annotations

from typing import Protocol, Sequence

import numpy as np
from sentence_transformers import SentenceTransformer


class EmbeddingModel(Protocol):
    """Small protocol that also makes the generator simple to test."""

    def encode(self, sentences: Sequence[str], **kwargs: object) -> np.ndarray: ...


class EmbeddingGenerator:
    """Generate normalized vectors with the all-MiniLM-L6-v2 model.

    Embeddings are dense numeric representations of text. Semantically related
    passages receive vectors that point in similar directions, so cosine
    similarity can retrieve relevant wording even without exact keyword matches.
    """

    MODEL_NAME = "all-MiniLM-L6-v2"

    def __init__(self, model: EmbeddingModel | None = None) -> None:
        self._model = model

    @property
    def model(self) -> EmbeddingModel:
        """Load the model only when a document is actually processed."""
        if self._model is None:
            self._model = SentenceTransformer(self.MODEL_NAME)
        return self._model

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        """Embed many chunks and L2-normalize them for cosine similarity."""
        if not texts:
            return np.empty((0, 0), dtype=np.float32)
        vectors = self.model.encode(
            list(texts), show_progress_bar=False, convert_to_numpy=True
        )
        return self._normalize(vectors)

    def embed_query(self, query: str) -> np.ndarray:
        """Embed one non-empty natural-language query."""
        if not query or not query.strip():
            raise ValueError("Search query cannot be empty.")
        vectors = self.model.encode([query.strip()], show_progress_bar=False, convert_to_numpy=True)
        return self._normalize(vectors)[0]

    @staticmethod
    def _normalize(vectors: np.ndarray) -> np.ndarray:
        values = np.asarray(vectors, dtype=np.float32)
        if values.ndim != 2:
            raise ValueError("The embedding model must return a two-dimensional array.")
        norms = np.linalg.norm(values, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        return values / norms
