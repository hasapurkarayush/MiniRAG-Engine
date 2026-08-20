"""Loading and cleaning utilities for supported document types."""

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
import re

from pypdf import PdfReader


class DocumentLoadingError(Exception):
    """Base error raised when a document cannot be prepared for retrieval."""


class UnsupportedFileTypeError(DocumentLoadingError):
    """Raised when an uploaded file is neither PDF nor plain text."""


class EmptyDocumentError(DocumentLoadingError):
    """Raised when extraction produced no meaningful text."""


@dataclass(frozen=True)
class LoadedDocument:
    """The cleaned text and display name of one source document."""

    name: str
    text: str


class DocumentLoader:
    """Extract text from user-provided PDF and TXT document bytes."""

    SUPPORTED_SUFFIXES = {".pdf", ".txt"}

    def load_bytes(self, filename: str, content: bytes) -> LoadedDocument:
        """Load one upload and return cleaned text.

        Keeping this method byte-based makes it work for Streamlit uploads and
        keeps the pipeline independent of a temporary-file location.
        """
        suffix = Path(filename).suffix.lower()
        if suffix not in self.SUPPORTED_SUFFIXES:
            supported = ", ".join(sorted(self.SUPPORTED_SUFFIXES))
            raise UnsupportedFileTypeError(
                f"Unsupported file type '{suffix or 'unknown'}'. Use: {supported}."
            )
        if not content:
            raise EmptyDocumentError(f"'{filename}' is empty.")

        try:
            raw_text = self._extract_pdf(content) if suffix == ".pdf" else self._extract_txt(content)
        except DocumentLoadingError:
            raise
        except Exception as exc:
            raise DocumentLoadingError(f"Could not extract text from '{filename}'.") from exc

        cleaned_text = self.clean_text(raw_text)
        if not cleaned_text:
            raise EmptyDocumentError(
                f"'{filename}' has no extractable text. It may be scanned or blank."
            )
        return LoadedDocument(name=Path(filename).name, text=cleaned_text)

    @staticmethod
    def clean_text(text: str) -> str:
        """Normalize whitespace while retaining paragraph boundaries where possible."""
        normalized = text.replace("\r\n", "\n").replace("\r", "\n")
        normalized = re.sub(r"[ \t]+", " ", normalized)
        normalized = re.sub(r"\n{3,}", "\n\n", normalized)
        return normalized.strip()

    @staticmethod
    def _extract_txt(content: bytes) -> str:
        """Decode common UTF text files with a clear message for binary files."""
        try:
            return content.decode("utf-8-sig")
        except UnicodeDecodeError:
            try:
                return content.decode("latin-1")
            except UnicodeDecodeError as exc:
                raise DocumentLoadingError("The TXT file could not be decoded.") from exc

    @staticmethod
    def _extract_pdf(content: bytes) -> str:
        """Extract selectable text from every readable page of a PDF."""
        try:
            reader = PdfReader(BytesIO(content))
            pages = [(page.extract_text() or "") for page in reader.pages]
        except Exception as exc:
            raise DocumentLoadingError(
                "The PDF could not be read. Check that it is a valid, unencrypted PDF."
            ) from exc
        return "\n\n".join(pages)
