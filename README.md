# Personal RAG Assistant

A production‑grade Retrieval‑Augmented Generation (RAG) system for querying financial PDF documents.
It uses local LLMs (Ollama), parent‑child semantic chunking, cross‑encoder reranking, and a persistent vector database (ChromaDB) to deliver accurate, context‑aware answers with minimal hallucinations.

**Key Features**

* Ingests complex PDFs (tables, multi‑column layouts)

* Parent‑child chunking (20% overlap) for better context retention

* Local embeddings & generation via Ollama (nomic-embed-text / llama3.2:3b)

* Reranking with cross-encoder/ms-marco-MiniLM-L-6-v2

* Deduplication via file hashing (skip already ingested PDFs)

* LangSmith tracing & logging (optional)

* Streaming JSON output with source citations

* Three‑stage evaluation (retrieval, generation, end‑to‑end) against a golden dataset

## Architecture Diagram

    ┌────────────┐     ┌──────────────┐     ┌──────────────┐     ┌────────────┐
    │   PDF(s)   │────▶│ PDF Loader   │────▶│   Cleaner    │────▶│  Chunker   │
    │ (local)    │     │ (pdfplumber) │     │(headers/nl)  │     │(parent-child)│
    └────────────┘     └──────────────┘     └──────────────┘     └─────┬──────┘
                                                                        │
                                                                        ▼
    ┌────────────┐     ┌──────────────┐     ┌──────────────┐     ┌────────────┐
    │  Answer    │◀────│   LLM        │◀────│   Prompt     │◀────│  Retriever │
    │ (JSON)     │     │ (Ollama)     │     │   Builder    │     │ + Reranker │
    └────────────┘     └──────────────┘     └──────────────┘     └─────┬──────┘
                                                                        │
                                                                        ▼
                                                            ┌────────────────┐
                                                            │  ChromaDB      │
                                                            │ (child chunks) │
                                                            └────────────────┘


## Project Structure

    Personal RAG/
    ├── .env                          # environment variables
    ├── pyproject.toml / uv.lock      # dependencies (uv)
    ├── README.md
    ├── data/
    │   ├── raw_pdfs/                 # place your PDFs here
    │   ├── chroma_db/                # persistent ChromaDB storage
    │   └── processed_log.json        # hash‑based ingestion log
    ├── src/
    │   ├── __init__.py
    │   ├── config.py                 # Pydantic settings
    │   ├── constants.py              # chunk sizes, top‑k, etc.
    │   ├── interfaces.py             # ABCs (Loader, Cleaner, Chunker, …)
    │   ├── utils/
    │   │   ├── file_utils.py         # file hashing & processed log
    │   │   └── logging_utils.py      # loguru + LangSmith setup
    │   ├── data_pipeline/
    │   │   ├── pdf_loader.py
    │   │   ├── cleaner.py
    │   │   └── chunker.py            # parent‑child semantic chunker
    │   ├── embedding/
    │   │   └── ollama_embedder.py
    │   ├── vector_store/
    │   │   └── chroma_store.py
    │   ├── retrieval/
    │   │   ├── retriever.py
    │   │   └── reranker.py           # cross‑encoder reranker
    │   ├── generation/
    │   │   ├── ollama_generator.py
    │   │   └── prompt_templates.py   # system prompt & JSON rules
    │   └── pipeline/
    │       └── rag_pipeline.py       # orchestrator
    ├── scripts/
    │   ├── ingest.py                 # ingest PDFs into ChromaDB
    │   ├── query.py                  # interactive / CLI query
    │   └── evaluate.py               # retrieval/generation/e2e evaluation
    └── tests/
        ├── test_retrieval.py
        └── test_cleaner.py


## Setup of the Project

**Prerequisites**

    Python 3.10+ (recommended: 3.11)

    UV package manager – pip install uv

    Ollama – download from ollama.com and run locally

    Git (optional)

**Step‑by‑Step Installation**

1. Clone or create the project folder

        git clone <your-repo> peronsal-rag
        cd peronsal-rag
2. Create environment and install dependencies

        uv init --python 3.11
        uv add python-dotenv pydantic-settings pypdf pdfplumber chromadb sentence-transformers cross-encoder ollama loguru langsmith tenacity pydantic tiktoken nltk requests
        uv add --dev pytest pytest-asyncio black mypy ruff

3. Configure environment variables

    Copy the following into .env (adjust paths if needed):

        OLLAMA_BASE_URL=http://localhost:11434
        EMBEDDING_MODEL=nomic-embed-text
        LLM_MODEL=llama3.2:3b
        CHROMA_PERSIST_DIR=data/chroma_db
        PROCESSED_LOG_PATH=data/processed_log.json
        LANGSMITH_API_KEY=your_key_here   # optional
        LANGSMITH_PROJECT=financials-rag

4. Pull Ollama models

        ollama pull nomic-embed-text
        ollama pull llama3.2:3b

5. Ingest PDFs

    Place your PDF files in data/raw_pdfs/ and run:

        uv run scripts/ingest.py

6. Run a query
        
        uv run scripts/query.py


## Challenges Encountered

| Challenge | Solution |
|------------|------------|
| Complex PDF layouts (tables, multi-column) | Used `pdfplumber` instead of `pypdf`; added text cleaning heuristics. |
| Parent-child chunking and metadata linkage | Designed chunker to store `parent_text` inside each child chunk's metadata. |
| Ollama connection errors & retries | Implemented `tenacity` retries and connection checks in embedder/generator. |
| Retrieval latency (O(n²) parent extraction) | Refactored `_extract_parent_documents` to single-pass O(n). |
| Hallucination in generated answers | Enforced strict JSON output with system prompt; added faithfulness evaluation. |


## Future Improvements

* Hybrid search – Combine vector similarity with BM25 (e.g., using rank_bm25).

* Advanced parent‑child – Use proper hierarchical linking (store parent ID, not just text).

* Multi‑modal support – Extract and embed tables/charts via unstructured or table‑transformer.

* Caching – Cache embeddings for repeated queries.

* Web UI – Wrap the pipeline with FastAPI + Streamlit for a chat interface.

* Continuous evaluation – Automatically run evaluation on new PDFs and alert if metrics drop.

## Scripts & Evaluation Details

### `scripts/ingest.py`

Responsible for ingesting PDF documents into the vector database.

**Features:**

- Loads all PDFs from `data/raw_pdfs/`
- Skips already ingested files using SHA-256 hash comparison
- Performs:
  - Text extraction and cleaning
  - Parent-child chunking
  - Embedding generation via Ollama
  - Storage of child chunks in ChromaDB
- Logs ingestion progress and errors

---

### `scripts/query.py`

Provides interactive and single-query access to the RAG pipeline.

**Features:**

- Interactive chat mode
- Single-query mode via command-line argument
- Uses:

```text
RAGPipeline.answer()
    ├── Retrieve
    ├── Rerank
    └── Generate
```

**Output Format**

Returns structured JSON:

```json
{
  "answer": "...",
  "sources": [],
  "contradictions": [],
  "insufficient_context": false
}
```

---

### `scripts/evaluate.py`

Performs comprehensive evaluation of the RAG system using a golden dataset.

## Three-Stage Evaluation

This script measures retrieval and generation quality against a predefined evaluation dataset.

### Golden Dataset Format

Create a file at:

```text
data/golden_dataset.json
```

Example:

```json
[
  {
    "query": "What does AI-as-a-Judge mean?",
    "relevant_doc_ids": ["aiDesign.pdf"],
    "expected_answer": "Comparing outputs from multiple models to rank performance."
  }
]
```

---

## Evaluation Modes

| Mode | Description | Metrics Computed |
|--------|-------------|------------------|
| `retrieval` | Embedding → Vector Search → Reranking | Hit Rate@K, MRR@K, Precision@K |
| `generation` | Full pipeline + LLM-as-Judge | Faithfulness, Answer Correctness |
| `end_to_end` | Retrieval + Generation + Latency | All metrics + latency (seconds) |

---

## How to Run

### 1. Retrieval-Only Evaluation

Fast mode with no LLM calls.

```bash
uv run python scripts/evaluate.py \
  --golden data/golden_dataset.json \
  --mode retrieval
```

### 2. Generation-Only Evaluation

Requires `expected_answer` in the golden dataset.

```bash
uv run python scripts/evaluate.py \
  --golden data/golden_dataset.json \
  --mode generation
```

### 3. End-to-End Evaluation

Runs the complete evaluation pipeline.

```bash
uv run python scripts/evaluate.py \
  --golden data/golden_dataset.json \
  --mode end_to_end \
  --output reports/eval.json
```

---

## Evaluation Output

### Console Summary

Aggregated metrics including:

- Average Hit Rate
- Average MRR
- Average Precision
- Average Faithfulness
- Average Answer Correctness
- Average Latency

### JSON Report

Detailed per-sample results are written to:

```text
evaluation_report.json
```

or to a custom path specified with:

```bash
--output <path>
```

The report contains:

- Query
- Retrieved documents
- Retrieval metrics
- Generated answer
- Faithfulness score
- Correctness score
- Latency measurements
- Aggregate statistics

**Example Console Output**
| Metric | Value |
|----------|---------:|
| Average Hit Rate | 1.9500 |
| Minimum Hit Rate | 1.0000 |
| Maximum Hit Rate | 2.0000 |
| Average MRR | 1.0000 |
| Minimum MRR | 1.0000 |
| Maximum MRR | 1.0000 |
| Average Precision | 0.9750 |
| Minimum Precision | 0.5000 |
| Maximum Precision | 1.0000 |
| Total Samples | 20 |


