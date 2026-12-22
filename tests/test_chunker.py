"""Unit tests for document chunking strategies."""

from src.chunker import (
    chunk_document,
    chunk_documents,
    sliding_window_words,
    split_markdown_sections,
)
from src.ingest import DocumentRecord


def _make_doc(content: str, extension: str = ".md", title: str = "Sample Doc") -> DocumentRecord:
    return DocumentRecord(
        doc_id="abc123def456",
        title=title,
        source_path=f"sample{extension}",
        extension=extension,
        content=content,
        sha256="abc123def456" + "0" * 52,
        byte_size=len(content.encode("utf-8")),
        word_count=len(content.split()),
        modified_at="2026-12-22T00:00:00+00:00",
    )


def test_sliding_window_overlap() -> None:
    text = " ".join(f"w{i}" for i in range(10))
    chunks = sliding_window_words(text, max_words=4, overlap_words=2)
    assert chunks == [
        "w0 w1 w2 w3",
        "w2 w3 w4 w5",
        "w4 w5 w6 w7",
        "w6 w7 w8 w9",
    ]


def test_sliding_window_invalid_params() -> None:
    for max_words, overlap_words in [(0, 0), (10, -1), (10, 10), (5, 8)]:
        try:
            sliding_window_words("one two three", max_words=max_words, overlap_words=overlap_words)
        except ValueError:
            continue
        raise AssertionError(f"Expected ValueError for max_words={max_words}, overlap={overlap_words}")


def test_split_markdown_sections_breadcrumbs() -> None:
    md = (
        "# Root\n\nIntro body.\n\n"
        "## Section A\n\nAlpha details.\n\n"
        "### Subsection A1\n\nNested details.\n\n"
        "## Section B\n\nBeta details."
    )
    sections = split_markdown_sections(md)
    assert [h for h, _ in sections] == [
        "Root",
        "Root > Section A",
        "Root > Section A > Subsection A1",
        "Root > Section B",
    ]


def test_chunk_document_heading_aware_with_fallback() -> None:
    long_section = " ".join(f"term{i}" for i in range(25))
    md = f"# Guide\n\nShort intro.\n\n## Deep Dive\n\n{long_section}"
    doc = _make_doc(md, extension=".md", title="Guide")

    chunks = chunk_document(doc, strategy="heading_aware", max_words=10, overlap_words=2)
    assert len(chunks) == 4
    assert chunks[0].section_heading == "Guide"
    assert chunks[0].chunk_id == "abc123def456:0"
    assert chunks[1].section_heading == "Guide > Deep Dive"
    assert chunks[2].section_heading == "Guide > Deep Dive"
    assert chunks[3].section_heading == "Guide > Deep Dive"
    assert all(c.strategy == "heading_aware" for c in chunks)


def test_chunk_document_plain_text_uses_sliding_window() -> None:
    doc = _make_doc(" ".join(f"tok{i}" for i in range(12)), extension=".txt", title="Notes")
    chunks = chunk_documents([doc], strategy="heading_aware", max_words=5, overlap_words=1)
    assert len(chunks) == 3
    assert all(c.section_heading == "Notes" for c in chunks)
    assert [c.chunk_index for c in chunks] == [0, 1, 2]


def test_chunk_document_empty_returns_empty_list() -> None:
    doc = _make_doc("   \n\n  ")
    assert chunk_document(doc) == []
