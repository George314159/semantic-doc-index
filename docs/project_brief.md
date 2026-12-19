# Project Brief: Local Document Indexing & Semantic Search (RAG) Tool

**Consultant:** Yifeng Hua  
**Role:** Information Systems Consultant  
**Project Start Date:** December 19, 2026  
**Target Completion:** January 11, 2027  
**Repository:** `semantic-doc-index`

## 1. Objective
Design and build a lightweight, local-first document indexing and retrieval framework that converts unstructured documents (Markdown, plain text, and PDF) into a searchable knowledge index. The system supports both dense semantic vector search and lexical keyword search (BM25) without relying on paid external APIs.

## 2. Information Studies Alignment
This engagement directly applies core Information Studies principles across the information lifecycle:
- **Metadata & Provenance:** Extracting structured metadata (title, file path, modified timestamp, SHA-256 content hash) to support traceability and deduplication.
- **Document Segmentation:** Evaluating fixed-size sliding-window vs. heading-aware chunking to preserve context boundaries and improve retrieval precision.
- **Hybrid Information Retrieval:** Combining semantic vector similarity with lexical BM25 scoring to balance conceptual recall and exact-term accuracy.
- **Retrieval Evaluation:** Measuring query-document relevance (`hit@k`, `precision@k`) and documenting failure modes and tuning decisions.

## 3. Planned Architecture
1. `src/ingest.py` — File discovery, text extraction (`.md`, `.txt`, `.pdf`), metadata capture, and SHA-256 hashing.
2. `src/chunker.py` — Heading-aware and sliding-window chunking with configurable size and overlap.
3. `src/embedder.py` — Local embedding generation (`all-MiniLM-L6-v2`) with a lightweight fallback option.
4. `src/index_store.py` — Persistent local index storage (SQLite metadata + FAISS vector index) with incremental updates.
5. `src/retriever.py` — Hybrid ranking combining cosine similarity and BM25 scores.
6. `src/cli.py` — Command-line interface for `index` and `query` operations with cited source snippets.

## 4. Milestones (Dec 19, 2026 – Jan 11, 2027)
- **Week 1 (Dec 19 – Dec 25):** Architecture, project brief, sample corpus, document ingestion, chunking module, and unit tests.
- **Week 2 (Dec 26 – Jan 1):** Local embedding pipeline, persistent vector/metadata store, and hybrid retriever.
- **Week 3 (Jan 2 – Jan 8):** CLI interface, retrieval evaluation script, tuning notes (`docs/eval_notes.md`), and structured logging.
- **Wrap-Up (Jan 9 – Jan 11):** Final test suite verification, README polish, `v1.0.0` tag, and documentation closure.
