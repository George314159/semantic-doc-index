"""Unit tests for the persistent SQLite IndexStore."""

from pathlib import Path

from src.embedder import HashTfidfEmbedder
from src.index_store import IndexStore
from src.ingest import DocumentRecord, compute_sha256


def _make_doc(source_path: str, content: str, title: str = "Doc") -> DocumentRecord:
    digest = compute_sha256(content)
    return DocumentRecord(
        doc_id=digest[:12],
        title=title,
        source_path=source_path,
        extension=Path(source_path).suffix.lower() or ".md",
        content=content,
        sha256=digest,
        byte_size=len(content.encode("utf-8")),
        word_count=len(content.split()),
        modified_at="2026-12-24T00:00:00+00:00",
    )


def test_sync_documents_add_unchanged_update_and_prune(tmp_path: Path) -> None:
    db_path = tmp_path / "index" / "semantic.db"
    embedder = HashTfidfEmbedder(dimension=64)

    doc_a = _make_doc("a.md", "# Alpha\n\nMetadata provenance and SHA-256 hashing.", title="Alpha")
    doc_b = _make_doc("b.md", "# Beta\n\nHybrid BM25 and vector retrieval scoring.", title="Beta")

    with IndexStore(db_path) as store:
        # Initial add
        report1 = store.sync_documents([doc_a, doc_b], embedder=embedder)
        assert report1.added == 2
        assert report1.updated == 0
        assert report1.unchanged == 0
        assert report1.removed == 0
        assert report1.total_chunks == 2

        # Re-sync unchanged
        report2 = store.sync_documents([doc_a, doc_b], embedder=embedder)
        assert report2.added == 0
        assert report2.updated == 0
        assert report2.unchanged == 2
        assert report2.removed == 0

        # Update doc_a and remove doc_b
        doc_a_v2 = _make_doc(
            "a.md",
            "# Alpha\n\nUpdated intro.\n\n## Details\n\nExpanded section on indexing.",
            title="Alpha",
        )
        report3 = store.sync_documents([doc_a_v2], embedder=embedder, prune_missing=True)
        assert report3.added == 0
        assert report3.updated == 1
        assert report3.unchanged == 0
        assert report3.removed == 1
        assert report3.total_chunks == 2

        indexed = store.load_all_chunks()
        assert len(indexed) == 2
        assert all(item.chunk.source_path == "a.md" for item in indexed)
        assert all(len(item.embedding) == 64 for item in indexed)
        assert [item.chunk.section_heading for item in indexed] == [
            "Alpha",
            "Alpha > Details",
        ]


def test_sync_reindexes_when_model_changes(tmp_path: Path) -> None:
    db_path = tmp_path / "semantic.db"
    doc = _make_doc("notes.md", "# Notes\n\nVector indexing basics.", title="Notes")

    with IndexStore(db_path) as store:
        report1 = store.sync_documents([doc], embedder=HashTfidfEmbedder(dimension=32))
        assert report1.added == 1

        report2 = store.sync_documents([doc], embedder=HashTfidfEmbedder(dimension=64))
        assert report2.updated == 1
        assert report2.unchanged == 0

        chunks = store.load_all_chunks()
        assert len(chunks) == 1
        assert chunks[0].dimension == 64
        assert chunks[0].model_name == "hash-tfidf-64"


def test_delete_document_cascades_chunks(tmp_path: Path) -> None:
    db_path = tmp_path / "semantic.db"
    doc = _make_doc("delete_me.md", "# Temp\n\nTemporary content.", title="Temp")

    with IndexStore(db_path) as store:
        store.sync_documents([doc], embedder=HashTfidfEmbedder(dimension=32))
        assert store.get_stats() == {"document_count": 1, "chunk_count": 1}

        assert store.delete_document(doc.doc_id) is True
        assert store.delete_document(doc.doc_id) is False
        assert store.get_stats() == {"document_count": 0, "chunk_count": 0}
