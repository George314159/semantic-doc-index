# semantic-doc-index

A lightweight, local-first document indexing and hybrid semantic search (RAG) tool built in Python.

**Author:** Yifeng Hua — Information Systems Consultant  
**Engagement Window:** December 19, 2026 – January 11, 2027

## Overview
`semantic-doc-index` transforms unstructured local documents (`.md`, `.txt`, `.pdf`) into a structured, searchable knowledge index. It combines **semantic vector retrieval** (dense embeddings) with **lexical keyword matching** (BM25) to surface relevant, cited snippets without requiring external paid APIs.

## Planned Architecture
- `docs/` — Project brief, architecture notes, and retrieval evaluation findings
- `data/sample_docs/` — Public sample corpus for testing and benchmarking
- `src/ingest.py` — Document loading, metadata extraction, and SHA-256 deduplication
- `src/chunker.py` — Configurable sliding-window and heading-aware text chunking
- `src/embedder.py` — Local embedding generation (`sentence-transformers`)
- `src/index_store.py` — Persistent metadata (SQLite) and vector index (FAISS)
- `src/retriever.py` — Hybrid semantic + BM25 ranking
- `src/cli.py` — CLI commands for indexing and querying documents
- `tests/` — Unit tests covering chunking, indexing, and retrieval logic

## Setup
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Status
- **Day 1 (Dec 19, 2026):** Repository scaffolded with project brief, dependency manifest, and `.gitignore`.
- **Day 2 (Dec 21, 2026):** Added sample corpus (`data/sample_docs/`), document ingestion & SHA-256 deduplication module (`src/ingest.py`), and unit tests (`tests/test_ingest.py`).
- **Day 3 (Dec 22, 2026):** Added heading-aware and sliding-window chunking module (`src/chunker.py`) with section breadcrumb provenance and unit tests (`tests/test_chunker.py`).
- **Day 4 (Dec 23, 2026):** Added local embedding module (`src/embedder.py`) supporting `sentence-transformers` and a zero-dependency signed feature-hashing TF-IDF fallback, plus unit tests (`tests/test_embedder.py`).
- **Day 5 (Dec 24, 2026):** Added persistent SQLite metadata and vector store (`src/index_store.py`) with SHA-256 incremental syncing, cascading deletes, and unit tests (`tests/test_index_store.py`).
- **Day 6 (Dec 25, 2026):** Added hybrid semantic + Okapi BM25 retriever (`src/retriever.py`) with weighted linear and Reciprocal Rank Fusion (RRF) scoring, plus unit tests (`tests/test_retriever.py`).
