"""Streamlit user interface for MiniRAG-Engine."""

from __future__ import annotations

import streamlit as st

from src.document_loader import DocumentLoader, DocumentLoadingError
from src.retrieval import RetrievalEngine


st.set_page_config(page_title="MiniRAG Engine", page_icon="🔎", layout="wide")


def get_engine() -> RetrievalEngine:
    """Retain the in-memory index while a visitor interacts with the page."""
    if "engine" not in st.session_state:
        st.session_state.engine = RetrievalEngine()
    return st.session_state.engine


def main() -> None:
    st.title("🔎 MiniRAG Engine")
    st.caption("Local semantic search for PDF and TXT documents — no cloud APIs required.")

    with st.sidebar:
        st.header("Index settings")
        chunk_size = st.slider("Chunk size (characters)", 300, 1_500, 800, 50)
        overlap = st.slider("Chunk overlap (characters)", 0, 400, 150, 25)
        top_k = st.slider("Results to return", 1, 10, 3)

    uploads = st.file_uploader(
        "Upload PDF or TXT documents", type=["pdf", "txt"], accept_multiple_files=True
    )
    engine = get_engine()

    if uploads:
        if st.button("Process documents", type="primary"):
            loader = DocumentLoader()
            documents = []
            errors = []
            for upload in uploads:
                try:
                    documents.append(loader.load_bytes(upload.name, upload.getvalue()))
                except DocumentLoadingError as exc:
                    errors.append(str(exc))

            for error in errors:
                st.warning(error)
            if documents:
                try:
                    with st.spinner("Generating local embeddings and building the FAISS index..."):
                        count = engine.index_documents(documents, chunk_size, overlap)
                    st.success(f"Indexed {count} chunks from {len(documents)} document(s).")
                except Exception as exc:
                    st.error(f"Processing failed: {exc}")

    st.divider()
    st.subheader("Search your documents")
    query = st.text_input("Ask a natural-language question", placeholder="What does this document explain?")
    if st.button("Search", disabled=engine.indexed_chunks == 0):
        try:
            results = engine.search(query, top_k=top_k)
        except ValueError as exc:
            st.info(str(exc))
            return

        if not results:
            st.info("No matching context was found.")
            return
        st.subheader("Relevant sections")
        for rank, result in enumerate(results, start=1):
            with st.container(border=True):
                st.markdown(f"**{rank}. Source:** `{result.document_name}` · chunk {result.chunk_number}")
                st.metric("Cosine similarity", f"{result.score:.3f}")
                st.caption("Retrieved context")
                st.write(result.text)


if __name__ == "__main__":
    main()
