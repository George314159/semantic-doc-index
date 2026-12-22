"""Document chunking strategies: fixed-size sliding window and heading-aware."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import re
from typing import Iterable, Literal

from src.ingest import DocumentRecord

ChunkStrategy = Literal["sliding_window", "heading_aware"]

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")


@dataclass(frozen=True)
class ChunkRecord:
    """A single indexed text passage linked back to its source document."""

    chunk_id: str
    doc_id: str
    title: str
    source_path: str
    section_heading: str
    chunk_index: int
    word_count: int
    strategy: ChunkStrategy
    text: str

    def to_dict(self) -> dict[str, str | int]:
        return asdict(self)


def _validate_window_params(max_words: int, overlap_words: int) -> None:
    if max_words <= 0:
        raise ValueError("max_words must be greater than 0")
    if overlap_words < 0:
        raise ValueError("overlap_words cannot be negative")
    if overlap_words >= max_words:
        raise ValueError("overlap_words must be smaller than max_words")


def sliding_window_words(
    text: str,
    max_words: int = 180,
    overlap_words: int = 30,
) -> list[str]:
    """Split text into overlapping word-based chunks."""
    _validate_window_params(max_words, overlap_words)

    words = text.split()
    if not words:
        return []

    if len(words) <= max_words:
        return [" ".join(words)]

    chunks: list[str] = []
    step = max_words - overlap_words
    for start in range(0, len(words), step):
        window = words[start : start + max_words]
        if not window:
            break
        chunks.append(" ".join(window))
        if start + max_words >= len(words):
            break

    return chunks


def split_markdown_sections(text: str, default_heading: str = "Introduction") -> list[tuple[str, str]]:
    """Split Markdown text into (heading, section_body) tuples.

    Preserves heading text in a simple breadcrumb hierarchy when subsections appear.
    """
    sections: list[tuple[str, str]] = []
    heading_stack: list[tuple[int, str]] = []
    current_lines: list[str] = []
    current_heading = default_heading

    def flush() -> None:
        body = "\n".join(current_lines).strip()
        if body:
            sections.append((current_heading, body))

    for line in text.splitlines():
        match = _HEADING_RE.match(line.strip())
        if match:
            flush()
            current_lines = []
            level = len(match.group(1))
            title = match.group(2).strip()

            while heading_stack and heading_stack[-1][0] >= level:
                heading_stack.pop()
            heading_stack.append((level, title))
            current_heading = " > ".join(item[1] for item in heading_stack)
        else:
            current_lines.append(line)

    flush()
    return sections


def chunk_document(
    document: DocumentRecord,
    strategy: ChunkStrategy = "heading_aware",
    max_words: int = 180,
    overlap_words: int = 30,
) -> list[ChunkRecord]:
    """Segment a DocumentRecord into ChunkRecords with provenance metadata."""
    _validate_window_params(max_words, overlap_words)

    if not document.content.strip():
        return []

    chunks: list[ChunkRecord] = []
    raw_segments: list[tuple[str, str]] = []

    if strategy == "heading_aware" and document.extension == ".md":
        sections = split_markdown_sections(document.content, default_heading=document.title)
        for heading, body in sections:
            for passage in sliding_window_words(body, max_words=max_words, overlap_words=overlap_words):
                raw_segments.append((heading, passage))
    else:
        for passage in sliding_window_words(
            document.content,
            max_words=max_words,
            overlap_words=overlap_words,
        ):
            raw_segments.append((document.title, passage))

    for idx, (heading, passage) in enumerate(raw_segments):
        chunks.append(
            ChunkRecord(
                chunk_id=f"{document.doc_id}:{idx}",
                doc_id=document.doc_id,
                title=document.title,
                source_path=document.source_path,
                section_heading=heading,
                chunk_index=idx,
                word_count=len(passage.split()),
                strategy=strategy,
                text=passage,
            )
        )

    return chunks


def chunk_documents(
    documents: Iterable[DocumentRecord],
    strategy: ChunkStrategy = "heading_aware",
    max_words: int = 180,
    overlap_words: int = 30,
) -> list[ChunkRecord]:
    """Chunk an iterable of DocumentRecords into a flat ordered list of ChunkRecords."""
    all_chunks: list[ChunkRecord] = []
    for doc in documents:
        all_chunks.extend(
            chunk_document(
                doc,
                strategy=strategy,
                max_words=max_words,
                overlap_words=overlap_words,
            )
        )
    return all_chunks
