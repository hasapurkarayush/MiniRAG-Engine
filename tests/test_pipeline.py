"""Fast unit tests for the local MiniRAG processing pipeline."""

from __future__ import annotations

import unittest
from unittest.mock import patch

import numpy as np

from src.document_loader import DocumentLoader, EmptyDocumentError, UnsupportedFileTypeError
from src.embedding_generator import EmbeddingGenerator
from src.retrieval import RetrievalEngine
from src.text_chunker import chunk_text


class FakeSentenceTransformer:
    """Deterministic substitute that avoids downloading a model in unit tests."""

    def encode(self, sentences: list[str], **_: object) -> np.ndarray:
        return np.array([[len(sentence), 1.0] for sentence in sentences], dtype=np.float32)


class KeywordEmbedder:
    """Tiny fixed embedder used to test FAISS retrieval independently of ML weights."""

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return np.asarray([self._vector(text) for text in texts], dtype=np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        return np.asarray(self._vector(query), dtype=np.float32)

    @staticmethod
    def _vector(text: str) -> list[float]:
        lower = text.lower()
        raw = np.asarray(["architecture" in lower, "training" in lower], dtype=np.float32)
        return (raw / np.linalg.norm(raw)).tolist() if raw.any() else [0.0, 1.0]


class DocumentLoaderTests(unittest.TestCase):
    def test_loads_and_cleans_text_file(self) -> None:
        document = DocumentLoader().load_bytes("notes.txt", b"  First line.\r\n\r\nSecond line.  ")
        self.assertEqual(document.name, "notes.txt")
        self.assertEqual(document.text, "First line.\n\nSecond line.")

    def test_rejects_empty_and_unsupported_files(self) -> None:
        loader = DocumentLoader()
        with self.assertRaises(EmptyDocumentError):
            loader.load_bytes("blank.txt", b"   ")
        with self.assertRaises(UnsupportedFileTypeError):
            loader.load_bytes("notes.docx", b"content")

    def test_extracts_pdf_pages(self) -> None:
        class FakePage:
            def extract_text(self) -> str:
                return "Architecture details."

        class FakeReader:
            pages = [FakePage()]

        with patch("src.document_loader.PdfReader", return_value=FakeReader()):
            document = DocumentLoader().load_bytes("paper.pdf", b"not-a-real-pdf")
        self.assertEqual(document.text, "Architecture details.")


class ChunkingTests(unittest.TestCase):
    def test_chunks_are_bounded_and_overlapping(self) -> None:
        text = "One short sentence. Two short sentence. Three short sentence. Four short sentence."
        chunks = chunk_text(text, chunk_size=45, overlap=12)
        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(len(chunk) <= 45 for chunk in chunks))
        self.assertIn("sentence", chunks[1])

    def test_overlap_does_not_become_a_chunk_on_its_own(self) -> None:
        text = "First paragraph concludes. " + "The model architecture uses encoders."
        chunks = chunk_text(text, chunk_size=45, overlap=12)
        self.assertEqual(len(chunks), 2)
        self.assertEqual(chunks[1], "The model architecture uses encoders.")


class EmbeddingAndRetrievalTests(unittest.TestCase):
    def test_embedding_generator_returns_normalized_vectors(self) -> None:
        generator = EmbeddingGenerator(model=FakeSentenceTransformer())
        embeddings = generator.embed_documents(["small", "a longer chunk"])
        np.testing.assert_allclose(np.linalg.norm(embeddings, axis=1), [1.0, 1.0])

    def test_retrieves_the_best_matching_chunk(self) -> None:
        loader = DocumentLoader()
        document = loader.load_bytes(
            "research.txt", b"The model architecture uses an encoder. Training uses augmented data."
        )
        engine = RetrievalEngine(embedder=KeywordEmbedder())  # type: ignore[arg-type]
        engine.index_documents([document], chunk_size=45, overlap=0)
        results = engine.search("Describe the architecture", top_k=1)
        self.assertEqual(results[0].document_name, "research.txt")
        self.assertIn("architecture", results[0].text.lower())


if __name__ == "__main__":
    unittest.main()
