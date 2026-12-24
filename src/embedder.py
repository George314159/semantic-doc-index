"""Local text embedding backends with cosine similarity utilities.

Supports two interchangeable backends behind a unified interface:
- ``sentence_transformers``: dense neural embeddings (default: ``all-MiniLM-L6-v2``)
  when ``sentence-transformers`` is installed.
- ``hash_tfidf``: deterministic L2-normalized feature-hashing vectors using only the
  Python standard library (ideal for offline CI, unit tests, and fast baselines).
"""

from __future__ import annotations

from collections import Counter
import hashlib
import math
import re
from typing import Protocol, Sequence

_TOKEN_RE = re.compile(r"[a-z0-9]+")


class BaseEmbedder(Protocol):
    """Protocol implemented by all local embedding backends."""

    model_name: str
    dimension: int

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        """Encode a batch of text passages into equal-length float vectors."""
        ...

    def embed_query(self, query: str) -> list[float]:
        """Encode a single search query into a float vector."""
        ...


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokenizer used by the lightweight fallback embedder."""
    return _TOKEN_RE.findall(text.lower())


def l2_normalize(vector: Sequence[float]) -> list[float]:
    """Return an L2-normalized copy of ``vector`` (or zeros if norm is 0)."""
    norm = math.sqrt(sum(v * v for v in vector))
    if norm == 0.0:
        return [0.0 for _ in vector]
    return [v / norm for v in vector]


def cosine_similarity(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    """Compute cosine similarity between two equal-length vectors."""
    if len(vec_a) != len(vec_b):
        raise ValueError(
            f"Vector dimension mismatch: {len(vec_a)} != {len(vec_b)}"
        )
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def _stable_bucket(feature: str, dimension: int) -> tuple[int, float]:
    """Map a token or n-gram deterministically to (bucket_index, sign)."""
    digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
    raw = int.from_bytes(digest, byteorder="big", signed=False)
    index = raw % dimension
    sign = 1.0 if ((raw >> 63) & 1) == 0 else -1.0
    return index, sign


class HashTfidfEmbedder:
    """Deterministic local embedder using signed unigram/bigram feature hashing.

    Sublinear term-frequency weighting (``1 + log(tf)``) dampens repetitive words,
    while L2 normalization makes dot products equal to cosine similarity.
    """

    def __init__(self, dimension: int = 256) -> None:
        if dimension <= 0:
            raise ValueError("dimension must be greater than 0")
        self.dimension = dimension
        self.model_name = f"hash-tfidf-{dimension}"

    def _encode_one(self, text: str) -> list[float]:
        tokens = tokenize(text)
        if not tokens:
            return [0.0] * self.dimension

        features = list(tokens)
        if len(tokens) > 1:
            features.extend(f"{tokens[i]}_{tokens[i + 1]}" for i in range(len(tokens) - 1))

        counts = Counter(features)
        vector = [0.0] * self.dimension
        for feature, tf in counts.items():
            weight = 1.0 + math.log(tf)
            bucket, sign = _stable_bucket(feature, self.dimension)
            vector[bucket] += sign * weight

        return l2_normalize(vector)

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._encode_one(text) for text in texts]

    def embed_query(self, query: str) -> list[float]:
        return self._encode_one(query)


class SentenceTransformerEmbedder:
    """Dense neural embedder backed by ``sentence-transformers``."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RuntimeError(
                "sentence-transformers is not installed. "
                "Install requirements.txt or use backend='hash_tfidf'."
            ) from exc

        self.model_name = model_name
        self._model = SentenceTransformer(model_name)
        dim = self._model.get_sentence_embedding_dimension()
        if dim is None:
            raise RuntimeError(f"Could not determine embedding dimension for {model_name}")
        self.dimension = int(dim)

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        encoded = self._model.encode(list(texts), normalize_embeddings=True)
        return [row.tolist() for row in encoded]

    def embed_query(self, query: str) -> list[float]:
        return self.embed_texts([query])[0]


def build_embedder(
    backend: str = "auto",
    model_name: str = "all-MiniLM-L6-v2",
    dimension: int = 256,
) -> BaseEmbedder:
    """Instantiate a local embedding backend.

    Args:
        backend: ``"auto"``, ``"sentence_transformers"``, or ``"hash_tfidf"``.
        model_name: HuggingFace model name for the ``sentence_transformers`` backend.
        dimension: Vector size for the ``hash_tfidf`` backend.
    """
    normalized = backend.strip().lower()
    if normalized == "hash_tfidf":
        return HashTfidfEmbedder(dimension=dimension)
    if normalized == "sentence_transformers":
        return SentenceTransformerEmbedder(model_name=model_name)
    if normalized == "auto":
        try:
            return SentenceTransformerEmbedder(model_name=model_name)
        except RuntimeError:
            return HashTfidfEmbedder(dimension=dimension)
    raise ValueError(
        f"Unsupported backend '{backend}'. Choose 'auto', 'sentence_transformers', or 'hash_tfidf'."
    )
