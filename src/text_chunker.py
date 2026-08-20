"""Context-preserving text chunking for document retrieval."""

from __future__ import annotations

import re


class ChunkingError(ValueError):
    """Raised when chunk settings cannot produce valid chunks."""


def chunk_text(text: str, chunk_size: int = 800, overlap: int = 150) -> list[str]:
    """Split text into overlapping, sentence-aware character chunks.

    Retrieval works best on focused passages rather than a whole document.
    The overlap preserves nearby context when a concept falls at a chunk boundary.
    """
    if chunk_size <= 0:
        raise ChunkingError("chunk_size must be greater than zero.")
    if overlap < 0 or overlap >= chunk_size:
        raise ChunkingError("overlap must be non-negative and smaller than chunk_size.")
    text = text.strip()
    if not text:
        return []

    sentences = _split_sentences(text)
    chunks: list[str] = []
    current = ""

    for sentence in sentences:
        for piece in _split_long_sentence(sentence, chunk_size):
            candidate = f"{current} {piece}".strip() if current else piece
            if len(candidate) <= chunk_size:
                current = candidate
                continue

            if current:
                chunks.append(current)
                current = _overlap_tail(current, overlap)
            candidate = f"{current} {piece}".strip() if current else piece

            # The preserved tail can make the next sentence too large. In that
            # case start a fresh chunk rather than emitting the overlap alone.
            if len(candidate) > chunk_size and current:
                current = piece
            else:
                current = candidate

    if current:
        chunks.append(current)
    return chunks


def _split_sentences(text: str) -> list[str]:
    """Use lightweight sentence boundaries without an external NLP dependency."""
    return [part.strip() for part in re.split(r"(?<=[.!?])\s+|\n{2,}", text) if part.strip()]


def _split_long_sentence(sentence: str, chunk_size: int) -> list[str]:
    """Prefer word breaks when a single sentence is larger than one chunk."""
    if len(sentence) <= chunk_size:
        return [sentence]

    pieces: list[str] = []
    remaining = sentence
    while len(remaining) > chunk_size:
        split_at = remaining.rfind(" ", 0, chunk_size + 1)
        if split_at <= 0:
            split_at = chunk_size
        pieces.append(remaining[:split_at].strip())
        remaining = remaining[split_at:].strip()
    if remaining:
        pieces.append(remaining)
    return pieces


def _overlap_tail(text: str, overlap: int) -> str:
    """Return a word-aligned tail so overlap does not begin mid-word."""
    if overlap == 0:
        return ""
    tail = text[-overlap:]
    first_space = tail.find(" ")
    return tail[first_space + 1 :].strip() if first_space >= 0 else tail.strip()
