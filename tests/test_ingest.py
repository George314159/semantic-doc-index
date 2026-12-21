"""Unit tests for document ingestion and metadata extraction."""

from pathlib import Path

from src.ingest import (
    compute_sha256,
    discover_files,
    extract_title,
    ingest_directory,
    normalize_whitespace,
)


def test_normalize_whitespace() -> None:
    raw = "Line 1   \r\n\r\n\r\nLine 2\t\n"
    assert normalize_whitespace(raw) == "Line 1\n\nLine 2"


def test_extract_title_markdown_heading() -> None:
    md_text = "# Custom Title\n\nBody content here."
    assert extract_title(Path("fallback_name.md"), md_text) == "Custom Title"


def test_extract_title_fallback_filename() -> None:
    assert extract_title(Path("chunking_strategies.txt"), "Plain body.") == "Chunking Strategies"


def test_ingest_directory_deduplicates_exact_copies(tmp_path: Path) -> None:
    original = tmp_path / "doc_a.md"
    duplicate = tmp_path / "nested" / "doc_a_copy.md"
    unique = tmp_path / "notes.txt"

    duplicate.parent.mkdir(parents=True)
    content = "# Shared Doc\n\nIdentical content for dedup testing."
    original.write_text(content, encoding="utf-8")
    duplicate.write_text(content + "   \n", encoding="utf-8")
    unique.write_text("Unique note body.", encoding="utf-8")

    discovered = discover_files(tmp_path)
    assert len(discovered) == 3

    docs, skipped = ingest_directory(tmp_path, deduplicate=True)
    assert len(docs) == 2
    assert skipped == ["nested/doc_a_copy.md"]
    assert docs[0].sha256 == compute_sha256(normalize_whitespace(content))
    assert docs[0].title == "Shared Doc"
    assert docs[0].word_count == 8


def test_ingest_directory_skips_empty_and_unsupported(tmp_path: Path) -> None:
    (tmp_path / "empty.txt").write_text("   \n\n", encoding="utf-8")
    (tmp_path / "ignore.csv").write_text("a,b\n1,2\n", encoding="utf-8")
    (tmp_path / "valid.md").write_text("# Valid\n\nHello world.", encoding="utf-8")

    docs, skipped = ingest_directory(tmp_path)
    assert len(docs) == 1
    assert docs[0].source_path == "valid.md"
    assert skipped == []
