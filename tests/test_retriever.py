"""Unit tests for BM25 lexical scoring and hybrid retrieval fusion."""

from pathlib import Path

from src.chunker import chunk_documents
from src.embedder import HashTfidfEmbedder
from src.index_store import IndexedChunk
from src.ingest import DocumentRecord, compute_sha256
from src.retriever import BM25Index, HybridRetriever


def _build_indexed_items() -> tuple[list[IndexedChunk], HashTfidfEmbedder]:
    embedder = HashTfidfEmbedder(dimension=128)
    raw_docs = [
        (
            "ir.md",
            "Information Retrieval",
            "# Information Retrieval\n\nBM25 ranks documents using exact term frequency and inverse document frequency.",
        ),
        (
            "meta.md",
            "Metadata Governance",
            "# Metadata Governance\n\nSHA-256 content hashes enable deduplication and document provenance tracking.",
        ),
        (
            "chunk.md",
            "Chunking Strategies",
            "# Chunking Strategies\n\nSliding window overlap prevents concepts from being split across passage boundaries.",
        ),
    ]

    docs: list[DocumentRecord] = []
    for path, title, body in raw_docs:
        digest = compute_sha256(body)
        docs.append(
            DocumentRecord(
                doc_id=digest[:12],
                title=title,
                source_path=path,
                extension=Path(path).suffix,
                content=body,
                sha256=digest,
                byte_size=len(body.encode("utf-8")),
                word_count=len(body.split()),
                modified_at="2026-12-25T00:00:00+00:00",
            )
        )

    chunks = chunk_documents(docs, strategy="heading_aware", max_words=100, overlap_words=20)
    embeddings = embedder.embed_texts([c.text for c in chunks])
    items = [
        IndexedChunk(
            chunk=chunk,
            embedding=vec,
            model_name=embedder.model_name,
            dimension=embedder.dimension,
        )
        for chunk, vec in zip(chunks, embeddings)
    ]
    return items, embedder


def test_bm25_scores_exact_match_highest() -> None:
    index = BM25Index(
        [
            ["bm25", "lexical", "term", "frequency"],
            ["vector", "embeddings", "semantic", "cosine"],
            ["sha", "256", "deduplication", "provenance"],
        ]
    )
    scores = index.score_all(["bm25", "frequency"])
    assert scores[0] > scores[1]
    assert scores[0] > scores[2]
    assert scores[1] == 0.0


def test_hybrid_retriever_weighted_and_rrf() -> None:
    items, embedder = _build_indexed_items()
    retriever = HybridRetriever(items, embedder)

    weighted = retriever.search("SHA-256 deduplication provenance", top_k=2, alpha=0.5, fusion="weighted")
    assert len(weighted) == 2
    assert weighted[0].rank == 1
    assert weighted[0].source_path == "meta.md"
    assert weighted[0].bm25_score > 0.0
    assert weighted[0].semantic_score > 0.0

    rrf = retriever.search("sliding window overlap", top_k=3, fusion="rrf")
    assert len(rrf) == 3
    assert rrf[0].source_path == "chunk.md"
    assert rrf[0].score > rrf[1].score


def test_hybrid_retriever_empty_and_validation() -> None:
    items, embedder = _build_indexed_items()
    retriever = HybridRetriever(items, embedder)
    assert retriever.search("   ") == []
    assert HybridRetriever([], embedder).search("test") == []

    for kwargs in [{"top_k": 0}, {"alpha": -0.1}, {"alpha": 1.2}, {"fusion": "invalid"}]:
        try:
            retriever.search("bm25", **kwargs)
        except ValueError:
            continue
        raise AssertionError(f"Expected ValueError for kwargs={kwargs}")
