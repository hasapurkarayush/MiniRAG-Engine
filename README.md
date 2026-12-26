# MiniRAG-Engine

MiniRAG-Engine is a local semantic search app for PDF and TXT documents. It chunks uploaded files, embeds the chunks with `all-MiniLM-L6-v2`, stores the vectors in an in-memory FAISS index, and returns the passages most similar to a natural-language query.

The current code implements retrieval only. Search results are the original source chunks, with document name, chunk number, and cosine similarity. There is no LLM call and no generated answer.

## How it works

1. **Ingestion.** `app.py` accepts one or more `.pdf` or `.txt` uploads. `DocumentLoader.load_bytes()` extracts text: PDF pages via `pypdf`, TXT as UTF-8 (with BOM) and then Latin-1. The loader normalizes line endings and whitespace, then rejects empty files, unsupported suffixes, unreadable PDFs, and documents with no extractable text.
2. **Chunking.** `chunk_text()` splits cleaned text on sentence endings and blank lines, then packs sentences into overlapping character windows. Defaults are 800 characters per chunk and 150 characters of overlap. A sentence longer than the chunk size is split on word boundaries. Overlap is taken from a word-aligned tail of the previous chunk.
3. **Embeddings and indexing.** `RetrievalEngine.index_documents()` embeds every chunk with Sentence Transformers `all-MiniLM-L6-v2`, L2-normalizes the vectors, and writes them to `faiss.IndexFlatIP`. Because the vectors are normalized, inner-product search is cosine similarity. Each **Process documents** run clears the previous index and rebuilds it from the current uploads. The index lives in Streamlit session state and is not written to disk.
4. **Retrieval.** `RetrievalEngine.search()` embeds the query with the same model, searches the FAISS index, and returns up to `top_k` chunks. The UI default is 3 results.
5. **Generation.** Not implemented. The Streamlit page displays ranked source passages. It does not send retrieved context to a language model.

```text
PDF / TXT upload
        ↓
DocumentLoader (extract + clean)
        ↓
chunk_text (sentence-aware, overlapping)
        ↓
all-MiniLM-L6-v2 embeddings (L2-normalized)
        ↓
FAISS IndexFlatIP (in memory)
        ↓
cosine-similarity search
        ↓
ranked source chunks in the Streamlit UI
```

## Tech stack

| Component | Role in this repo |
| --- | --- |
| Python 3.10+ | Application language. The modules use `X \| Y` union syntax. |
| Streamlit | Web UI in `app.py` |
| Sentence Transformers | Local `all-MiniLM-L6-v2` embeddings |
| FAISS (`faiss-cpu`) | In-memory inner-product vector index |
| pypdf | PDF text extraction |
| NumPy | Embedding arrays and L2 normalization |
| `unittest` | Tests in `tests/test_pipeline.py` |

Direct dependencies and version bounds are in `requirements.txt`:

```text
streamlit>=1.36,<2.0
faiss-cpu>=1.8.0
sentence-transformers>=3.0.0
pypdf>=4.2.0
numpy>=1.26.0
```

The app does not call a hosted LLM, paid API, or external database. The first embedding run loads `all-MiniLM-L6-v2`; if the weights are not already cached, Sentence Transformers downloads them.

## Project structure

```text
MiniRAG-Engine/
├── app.py                      # Streamlit UI: upload, index settings, search
├── requirements.txt
├── src/
│   ├── document_loader.py      # PDF/TXT loading and text cleaning
│   ├── text_chunker.py         # Sentence-aware overlapping chunks
│   ├── embedding_generator.py  # all-MiniLM-L6-v2 embeddings
│   ├── vector_database.py      # FAISS index and result types
│   └── retrieval.py            # Indexing and search orchestration
├── data/sample_documents/
│   └── ai_engineering_notes.txt
├── tests/test_pipeline.py
└── screenshots/search-results.png
```

## Setup

The application code does not read any environment variables. No API keys are required.

```bash
git clone https://github.com/hasapurkarayush/MiniRAG-Engine.git
cd MiniRAG-Engine
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Usage

```bash
streamlit run app.py
```

1. Upload one or more `.pdf` or `.txt` files. `data/sample_documents/ai_engineering_notes.txt` is included for a first run.
2. Optionally change the sidebar sliders:
   - Chunk size: 300–1,500 characters (default 800)
   - Chunk overlap: 0–400 characters (default 150)
   - Results to return: 1–10 (default 3)
3. Click **Process documents**. The spinner reports embedding and FAISS indexing. A successful run shows how many chunks were indexed.
4. Enter a question and click **Search**. Each result shows the source filename, chunk number, cosine similarity, and retrieved text.

**Search** stays disabled until at least one chunk is indexed. The index is stored in Streamlit session state and is not written to disk; restarting the app process clears it.

![Search results after indexing the sample document](screenshots/search-results.png)

## Tests

```bash
python -m unittest discover -s tests -v
```

The suite covers text loading, chunking, embedding normalization, and FAISS retrieval. Embedding and PDF tests use fakes, so they do not download model weights.

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE).
