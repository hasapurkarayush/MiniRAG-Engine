"""High-level orchestration for indexing documents and retrieving context."""

from __future__ import annotations

from collections.abc import Iterable

from .document_loader import LoadedDocument
from .embedding_generator import EmbeddingGenerator
from .text_chunker import chunk_text
from .vector_database import DocumentChunk, SearchResult, VectorDatabase


class RetrievalEngine:
    """Coordinate chunking, local embedding generation, and FAISS retrieval."""

    def __init__(
        self,
        embedder: EmbeddingGenerator | None = None,
        database: VectorDatabase | None = None,
    ) -> None:
        self.embedder = embedder or EmbeddingGenerator()
        self.database = database or VectorDatabase()

    @property
    def indexed_chunks(self) -> int:
        return self.database.size

    def index_documents(
        self, documents: Iterable[LoadedDocument], chunk_size: int = 800, overlap: int = 150
    ) -> int:
        """Replace the current index with chunks from the supplied documents."""
        all_chunks: list[DocumentChunk] = []
        for document in documents:
            pieces = chunk_text(document.text, chunk_size=chunk_size, overlap=overlap)
            all_chunks.extend(
                DocumentChunk(document.name, piece, number)
                for number, piece in enumerate(pieces, start=1)
            )
        if not all_chunks:
            raise ValueError("No text chunks were created from the uploaded documents.")

        embeddings = self.embedder.embed_documents([chunk.text for chunk in all_chunks])
        self.database.clear()
        self.database.add(embeddings, all_chunks)
        return self.database.size

    def search(self, query: str, top_k: int = 3) -> list[SearchResult]:
        """Retrieve document passages most semantically similar to a query."""
        return self.database.search(self.embedder.embed_query(query), top_k=top_k)
