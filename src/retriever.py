"""Hybrid semantic + lexical (BM25) retriever over indexed document chunks.

Supports two score fusion strategies:
- ``weighted``: min-max normalizes cosine similarity and BM25 scores, then
  computes ``alpha * semantic + (1 - alpha) * bm25``.
- ``rrf``: Reciprocal Rank Fusion (``1 / (k + rank)``) combining the semantic
  and lexical rankings without sensitivity to raw score scale.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
import math
from typing import Literal, Sequence

from src.embedder import BaseEmbedder, cosine_similarity, tokenize
from src.index_store import IndexedChunk

FusionMethod = Literal["weighted", "rrf"]


@dataclass(frozen=True)
class SearchResult:
    """Ranked retrieval result with provenance metadata and score breakdown."""

    rank: int
    chunk_id: str
    doc_id: str
    title: str
    source_path: str
    section_heading: str
    score: float
    semantic_score: float
    bm25_score: float
    snippet: str

    def to_dict(self) -> dict[str, str | int | float]:
        return asdict(self)


def _min_max_normalize(scores: Sequence[float]) -> list[float]:
    """Scale scores into [0, 1]. Returns zeros when all scores are equal."""
    if not scores:
        return []
    low = min(scores)
    high = max(scores)
    span = high - low
    if span <= 1e-12:
        return [0.0 if high <= 0.0 else 1.0 for _ in scores]
    return [(s - low) / span for s in scores]


def _make_snippet(text: str, max_chars: int = 240) -> str:
    """Return a compact single-line passage preview."""
    collapsed = " ".join(text.split())
    if len(collapsed) <= max_chars:
        return collapsed
    return collapsed[: max_chars - 3].rstrip() + "..."


class BM25Index:
    """Lightweight Okapi BM25 lexical index implemented with the stdlib."""

    def __init__(
        self,
        tokenized_docs: Sequence[list[str]],
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        self.k1 = k1
        self.b = b
        self._doc_count = len(tokenized_docs)
        self._doc_lens = [len(doc) for doc in tokenized_docs]
        self._avg_len = (
            sum(self._doc_lens) / self._doc_count if self._doc_count > 0 else 0.0
        )
        self._term_freqs: list[Counter[str]] = [Counter(doc) for doc in tokenized_docs]

        df: Counter[str] = Counter()
        for counts in self._term_freqs:
            for term in counts:
                df[term] += 1

        self._idf: dict[str, float] = {
            term: math.log(1.0 + (self._doc_count - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }

    def score_all(self, query_tokens: Sequence[str]) -> list[float]:
        """Compute Okapi BM25 scores across all indexed documents."""
        if self._doc_count == 0 or not query_tokens:
            return [0.0] * self._doc_count

        scores = [0.0] * self._doc_count
        avg_len = self._avg_len if self._avg_len > 0.0 else 1.0

        for idx, counts in enumerate(self._term_freqs):
            doc_len = self._doc_lens[idx]
            norm_factor = self.k1 * (1.0 - self.b + self.b * (doc_len / avg_len))
            total = 0.0
            for term in query_tokens:
                tf = counts.get(term, 0)
                if tf == 0:
                    continue
                idf = self._idf.get(term, 0.0)
                total += idf * (tf * (self.k1 + 1.0)) / (tf + norm_factor)
            scores[idx] = total

        return scores


class HybridRetriever:
    """Combines dense/hashed vector similarity with BM25 lexical scoring."""

    def __init__(
        self,
        items: Sequence[IndexedChunk],
        embedder: BaseEmbedder,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        self._items = list(items)
        self._embedder = embedder
        self._bm25 = BM25Index(
            [tokenize(item.chunk.text) for item in self._items],
            k1=k1,
            b=b,
        )

    def search(
        self,
        query: str,
        top_k: int = 5,
        alpha: float = 0.5,
        fusion: FusionMethod = "weighted",
        rrf_k: int = 60,
        snippet_chars: int = 240,
    ) -> list[SearchResult]:
        """Search indexed chunks and return top-k ranked ``SearchResult`` items.

        Args:
            query: Natural-language or keyword search string.
            top_k: Maximum number of results to return.
            alpha: Semantic weight in ``[0.0, 1.0]`` for ``weighted`` fusion.
            fusion: ``"weighted"`` linear fusion or ``"rrf"`` reciprocal rank fusion.
            rrf_k: Smoothing constant for RRF (standard default: ``60``).
            snippet_chars: Maximum preview length per returned snippet.
        """
        if top_k <= 0:
            raise ValueError("top_k must be greater than 0")
        if not (0.0 <= alpha <= 1.0):
            raise ValueError("alpha must be between 0.0 and 1.0")
        if fusion not in ("weighted", "rrf"):
            raise ValueError(f"Unsupported fusion method: {fusion}")
        if not self._items or not query.strip():
            return []

        query_vec = self._embedder.embed_query(query)
        query_tokens = tokenize(query)

        semantic_scores = [
            cosine_similarity(query_vec, item.embedding) for item in self._items
        ]
        bm25_scores = self._bm25.score_all(query_tokens)

        if fusion == "weighted":
            sem_norm = _min_max_normalize(semantic_scores)
            bm25_norm = _min_max_normalize(bm25_scores)
            combined = [
                alpha * s + (1.0 - alpha) * l for s, l in zip(sem_norm, bm25_norm)
            ]
        else:
            n = len(self._items)
            sem_order = sorted(range(n), key=lambda i: semantic_scores[i], reverse=True)
            bm25_order = sorted(range(n), key=lambda i: bm25_scores[i], reverse=True)
            combined = [0.0] * n
            for rank_pos, idx in enumerate(sem_order, start=1):
                combined[idx] += 1.0 / (rrf_k + rank_pos)
            for rank_pos, idx in enumerate(bm25_order, start=1):
                combined[idx] += 1.0 / (rrf_k + rank_pos)

        ranked_indices = sorted(
            range(len(self._items)),
            key=lambda i: (combined[i], semantic_scores[i], bm25_scores[i]),
            reverse=True,
        )[:top_k]

        results: list[SearchResult] = []
        for rank_num, idx in enumerate(ranked_indices, start=1):
            chunk = self._items[idx].chunk
            results.append(
                SearchResult(
                    rank=rank_num,
                    chunk_id=chunk.chunk_id,
                    doc_id=chunk.doc_id,
                    title=chunk.title,
                    source_path=chunk.source_path,
                    section_heading=chunk.section_heading,
                    score=round(combined[idx], 6),
                    semantic_score=round(semantic_scores[idx], 6),
                    bm25_score=round(bm25_scores[idx], 6),
                    snippet=_make_snippet(chunk.text, max_chars=snippet_chars),
                )
            )
        return results
