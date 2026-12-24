"""Unit tests for local embedding backends and similarity utilities."""

import math

from src.embedder import (
    HashTfidfEmbedder,
    build_embedder,
    cosine_similarity,
    l2_normalize,
    tokenize,
)


def test_tokenize_lowercase_alphanumeric() -> None:
    assert tokenize("Hybrid RAG: BM25 + SHA-256!") == ["hybrid", "rag", "bm25", "sha", "256"]


def test_l2_normalize_unit_length_and_zero_vector() -> None:
    unit = l2_normalize([3.0, 4.0])
    assert math.isclose(unit[0], 0.6, rel_tol=1e-9)
    assert math.isclose(unit[1], 0.8, rel_tol=1e-9)
    assert l2_normalize([0.0, 0.0, 0.0]) == [0.0, 0.0, 0.0]


def test_cosine_similarity_metrics_and_mismatch() -> None:
    assert math.isclose(cosine_similarity([1.0, 0.0], [1.0, 0.0]), 1.0, rel_tol=1e-9)
    assert math.isclose(cosine_similarity([1.0, 0.0], [0.0, 1.0]), 0.0, abs_tol=1e-9)
    assert cosine_similarity([0.0, 0.0], [1.0, 2.0]) == 0.0

    try:
        cosine_similarity([1.0, 2.0], [1.0])
    except ValueError:
        pass
    else:
        raise AssertionError("Expected ValueError for mismatched vector dimensions")


def test_hash_tfidf_embedder_deterministic_and_semantic_ordering() -> None:
    embedder = HashTfidfEmbedder(dimension=128)
    docs = [
        "Hybrid retrieval combines BM25 keyword matching and dense vector search.",
        "SHA-256 content hashing enforces document deduplication and metadata provenance.",
    ]
    vecs = embedder.embed_texts(docs)
    assert len(vecs) == 2
    assert all(len(v) == 128 for v in vecs)

    # Determinism check
    assert vecs[0] == embedder.embed_query(docs[0])

    # Unit norm check
    norm = math.sqrt(sum(x * x for x in vecs[0]))
    assert math.isclose(norm, 1.0, rel_tol=1e-9)

    # Empty input produces zero vector
    assert all(x == 0.0 for x in embedder.embed_query("   "))

    # Query closer to matching topic
    query_vec = embedder.embed_query("BM25 vector search retrieval")
    sim_ir = cosine_similarity(query_vec, vecs[0])
    sim_meta = cosine_similarity(query_vec, vecs[1])
    assert sim_ir > sim_meta


def test_build_embedder_factory() -> None:
    embedder = build_embedder(backend="hash_tfidf", dimension=64)
    assert embedder.dimension == 64
    assert embedder.model_name == "hash-tfidf-64"

    auto_embedder = build_embedder(backend="auto", dimension=64)
    assert auto_embedder.dimension > 0

    try:
        build_embedder(backend="unknown_backend")
    except ValueError:
        pass
    else:
        raise AssertionError("Expected ValueError for unsupported backend")
