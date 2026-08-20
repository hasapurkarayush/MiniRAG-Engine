# MiniRAG-Engine

A lightweight, fully local Retrieval-Augmented Generation (RAG) document search engine. Upload PDF or TXT files, then ask a natural-language question to retrieve the most relevant source sections. MiniRAG-Engine is designed as a clear, portfolio-ready example of a practical AI retrieval pipeline.

> No OpenAI API, paid API, cloud service, or external database is required. The embedding model downloads once from Hugging Face when it is first used, then runs locally.

## Why this project?

Keyword search only finds passages containing the exact terms a user types. MiniRAG-Engine uses **semantic search** instead: it represents both document chunks and questions as embedding vectors, then finds the vectors with the closest meanings. This lets a question such as “How does the system find related sections?” retrieve a passage about vector similarity even when the wording differs.

RAG is a pattern that first retrieves relevant source context and then (optionally) supplies it to a language model for a grounded answer. This project implements the retrieval half of that workflow locally and displays the original source passages directly.

## Architecture

```text
Documents (PDF / TXT)
        ↓
Text extraction and cleaning
        ↓
Sentence-aware chunking with overlap
        ↓
all-MiniLM-L6-v2 embeddings
        ↓
FAISS vector database
        ↓
Cosine-similarity semantic retrieval
        ↓
Relevant source context
```

## Features

- PDF and UTF-8/Latin-1 TXT ingestion with clear validation errors
- Clean, context-preserving sentence-aware chunks with configurable size and overlap
- Local `all-MiniLM-L6-v2` embeddings via Sentence Transformers
- Fast FAISS cosine-similarity search over normalized embedding vectors
- Streamlit UI with processing state, sliders, and ranked source results
- Result metadata: document name, chunk number, similarity score, and retrieved text
- Unit tests for loading, chunking, embeddings, and FAISS retrieval

## Screenshot

![MiniRAG-Engine search results](screenshots/search-results.png)

## Project structure

```text
MiniRAG-Engine/
├── app.py
├── requirements.txt
├── src/
│   ├── document_loader.py
│   ├── text_chunker.py
│   ├── embedding_generator.py
│   ├── vector_database.py
│   └── retrieval.py
├── data/sample_documents/
├── tests/test_pipeline.py
└── screenshots/
```

## Installation

MiniRAG-Engine requires Python 3.10 or newer.

```bash
git clone <your-repository-url>
cd MiniRAG-Engine
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\\Scripts\\activate
pip install -r requirements.txt
```

On first indexing, Sentence Transformers downloads the open `all-MiniLM-L6-v2` model. Subsequent runs use its local cache.

## Run the app

```bash
streamlit run app.py
```

1. Upload one or more `.pdf` or `.txt` documents. Try `data/sample_documents/ai_engineering_notes.txt`.
2. Adjust chunk size, overlap, or the number of results if desired.
3. Select **Process documents**.
4. Ask a question and select **Search**.

## Example queries

- `What is retrieval-augmented generation?`
- `How do embeddings improve document search?`
- `Why does chunk overlap matter?`
- `How is similarity calculated?`

## Testing

The test suite uses standard-library `unittest`; its fake embedding model avoids a network download.

```bash
python -m unittest discover -s tests -v
```

## Future improvements

- Generate grounded answers with a local or hosted LLM
- Add a cross-encoder reranking stage for higher-quality ordering
- Combine keyword and vector retrieval with hybrid search
- Support metadata filtering by page, source, date, or document type
- Persist the FAISS index and document metadata between sessions

## Technology

- Python 3.10+
- Streamlit
- FAISS
- Sentence Transformers
- PyPDF
- NumPy
