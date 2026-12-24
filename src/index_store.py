"""Persistent SQLite store for document metadata, chunks, and embedding vectors.

Supports incremental re-indexing keyed by document SHA-256 content hash so
unchanged documents do not need to be re-chunked or re-embedded on subsequent runs.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
from typing import Iterable, Sequence

from src.chunker import ChunkRecord, ChunkStrategy, chunk_document
from src.embedder import BaseEmbedder
from src.ingest import DocumentRecord

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS documents (
    doc_id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    source_path TEXT NOT NULL UNIQUE,
    extension TEXT NOT NULL,
    sha256 TEXT NOT NULL,
    byte_size INTEGER NOT NULL,
    word_count INTEGER NOT NULL,
    modified_at TEXT NOT NULL,
    strategy TEXT NOT NULL,
    model_name TEXT NOT NULL,
    indexed_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS chunks (
    chunk_id TEXT PRIMARY KEY,
    doc_id TEXT NOT NULL,
    title TEXT NOT NULL,
    source_path TEXT NOT NULL,
    section_heading TEXT NOT NULL,
    chunk_index INTEGER NOT NULL,
    word_count INTEGER NOT NULL,
    strategy TEXT NOT NULL,
    text TEXT NOT NULL,
    embedding_json TEXT NOT NULL,
    model_name TEXT NOT NULL,
    dimension INTEGER NOT NULL,
    FOREIGN KEY (doc_id) REFERENCES documents (doc_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_chunks_doc_id ON chunks (doc_id);
"""


@dataclass(frozen=True)
class IndexedChunk:
    """A persisted chunk paired with its stored embedding vector."""

    chunk: ChunkRecord
    embedding: list[float]
    model_name: str
    dimension: int


@dataclass(frozen=True)
class IndexSyncReport:
    """Summary of an incremental index synchronization run."""

    added: int = 0
    updated: int = 0
    unchanged: int = 0
    removed: int = 0
    total_chunks: int = 0


def _utc_now_iso() -> str:
    return datetime.now(tz=timezone.utc).isoformat()


class IndexStore:
    """SQLite-backed store for documents, chunks, and dense/hashed vectors."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.db_path))
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys = ON;")
        self._conn.executescript(SCHEMA_SQL)
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> "IndexStore":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def upsert_document(
        self,
        document: DocumentRecord,
        chunks: Sequence[ChunkRecord],
        embeddings: Sequence[Sequence[float]],
        model_name: str,
    ) -> None:
        """Persist a document and replace all of its chunks atomically."""
        if len(chunks) != len(embeddings):
            raise ValueError(
                f"Chunk/embedding count mismatch: {len(chunks)} != {len(embeddings)}"
            )

        now = _utc_now_iso()
        strategy = chunks[0].strategy if chunks else "heading_aware"

        with self._conn:
            # Remove any existing record sharing the same source_path or doc_id.
            existing = self._conn.execute(
                "SELECT doc_id FROM documents WHERE source_path = ? OR doc_id = ?",
                (document.source_path, document.doc_id),
            ).fetchall()
            for row in existing:
                self._conn.execute("DELETE FROM documents WHERE doc_id = ?", (row["doc_id"],))

            self._conn.execute(
                """
                INSERT INTO documents (
                    doc_id, title, source_path, extension, sha256,
                    byte_size, word_count, modified_at, strategy, model_name, indexed_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    document.doc_id,
                    document.title,
                    document.source_path,
                    document.extension,
                    document.sha256,
                    document.byte_size,
                    document.word_count,
                    document.modified_at,
                    strategy,
                    model_name,
                    now,
                ),
            )

            self._conn.executemany(
                """
                INSERT INTO chunks (
                    chunk_id, doc_id, title, source_path, section_heading,
                    chunk_index, word_count, strategy, text,
                    embedding_json, model_name, dimension
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        chunk.chunk_id,
                        chunk.doc_id,
                        chunk.title,
                        chunk.source_path,
                        chunk.section_heading,
                        chunk.chunk_index,
                        chunk.word_count,
                        chunk.strategy,
                        chunk.text,
                        json.dumps(list(vec)),
                        model_name,
                        len(vec),
                    )
                    for chunk, vec in zip(chunks, embeddings)
                ],
            )

    def delete_document(self, doc_id: str) -> bool:
        """Delete a document and its cascading chunks. Returns True if removed."""
        with self._conn:
            cursor = self._conn.execute("DELETE FROM documents WHERE doc_id = ?", (doc_id,))
        return cursor.rowcount > 0

    def sync_documents(
        self,
        documents: Iterable[DocumentRecord],
        embedder: BaseEmbedder,
        strategy: ChunkStrategy = "heading_aware",
        max_words: int = 180,
        overlap_words: int = 30,
        prune_missing: bool = True,
    ) -> IndexSyncReport:
        """Incrementally index documents, skipping unchanged entries."""
        existing_rows = {
            row["source_path"]: dict(row)
            for row in self._conn.execute(
                "SELECT doc_id, source_path, sha256, strategy, model_name FROM documents"
            ).fetchall()
        }

        incoming_paths: set[str] = set()
        added = 0
        updated = 0
        unchanged = 0
        removed = 0

        for doc in documents:
            incoming_paths.add(doc.source_path)
            prev = existing_rows.get(doc.source_path)

            if (
                prev is not None
                and prev["sha256"] == doc.sha256
                and prev["strategy"] == strategy
                and prev["model_name"] == embedder.model_name
            ):
                unchanged += 1
                continue

            chunks = chunk_document(
                doc,
                strategy=strategy,
                max_words=max_words,
                overlap_words=overlap_words,
            )
            embeddings = embedder.embed_texts([c.text for c in chunks]) if chunks else []
            self.upsert_document(
                document=doc,
                chunks=chunks,
                embeddings=embeddings,
                model_name=embedder.model_name,
            )

            if prev is None:
                added += 1
            else:
                updated += 1

        if prune_missing:
            for source_path, prev in existing_rows.items():
                if source_path not in incoming_paths:
                    if self.delete_document(prev["doc_id"]):
                        removed += 1

        stats = self.get_stats()
        return IndexSyncReport(
            added=added,
            updated=updated,
            unchanged=unchanged,
            removed=removed,
            total_chunks=stats["chunk_count"],
        )

    def load_all_chunks(self) -> list[IndexedChunk]:
        """Return all stored chunks with decoded embedding vectors."""
        rows = self._conn.execute(
            """
            SELECT chunk_id, doc_id, title, source_path, section_heading,
                   chunk_index, word_count, strategy, text,
                   embedding_json, model_name, dimension
            FROM chunks
            ORDER BY source_path ASC, chunk_index ASC
            """
        ).fetchall()

        results: list[IndexedChunk] = []
        for row in rows:
            chunk = ChunkRecord(
                chunk_id=row["chunk_id"],
                doc_id=row["doc_id"],
                title=row["title"],
                source_path=row["source_path"],
                section_heading=row["section_heading"],
                chunk_index=row["chunk_index"],
                word_count=row["word_count"],
                strategy=row["strategy"],
                text=row["text"],
            )
            results.append(
                IndexedChunk(
                    chunk=chunk,
                    embedding=json.loads(row["embedding_json"]),
                    model_name=row["model_name"],
                    dimension=row["dimension"],
                )
            )
        return results

    def list_documents(self) -> list[dict[str, str | int]]:
        """Return metadata records for all currently indexed documents."""
        rows = self._conn.execute(
            """
            SELECT doc_id, title, source_path, extension, sha256,
                   byte_size, word_count, modified_at, strategy, model_name, indexed_at
            FROM documents
            ORDER BY source_path ASC
            """
        ).fetchall()
        return [dict(row) for row in rows]

    def get_stats(self) -> dict[str, int]:
        """Return document and chunk counts."""
        doc_count = self._conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
        chunk_count = self._conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
        return {"document_count": int(doc_count), "chunk_count": int(chunk_count)}
