"""Document ingestion, metadata extraction, and SHA-256 deduplication."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
from pathlib import Path
import re
from typing import Iterable

SUPPORTED_EXTENSIONS = {".md", ".txt", ".pdf"}


@dataclass(frozen=True)
class DocumentRecord:
    """Normalized document representation with provenance metadata."""

    doc_id: str
    title: str
    source_path: str
    extension: str
    content: str
    sha256: str
    byte_size: int
    word_count: int
    modified_at: str

    def to_dict(self) -> dict[str, str | int]:
        return asdict(self)


def compute_sha256(text: str) -> str:
    """Return the hex SHA-256 digest of normalized UTF-8 text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def normalize_whitespace(text: str) -> str:
    """Standardize line endings and collapse excessive blank lines."""
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    normalized = re.sub(r"[ \t]+\n", "\n", normalized)
    normalized = re.sub(r"\n{3,}", "\n\n", normalized)
    return normalized.strip()


def extract_title(path: Path, text: str) -> str:
    """Extract a human-readable title from Markdown heading or filename."""
    if path.suffix.lower() == ".md":
        for line in text.splitlines():
            stripped = line.strip()
            if stripped.startswith("# "):
                return stripped[2:].strip()
    return path.stem.replace("_", " ").replace("-", " ").title()


def _read_pdf_text(path: Path) -> str:
    """Extract text from a PDF using pypdf when installed."""
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise RuntimeError(
            "pypdf is required to ingest PDF files. Install requirements.txt first."
        ) from exc

    reader = PdfReader(str(path))
    pages = [(page.extract_text() or "").strip() for page in reader.pages]
    return "\n\n".join(page for page in pages if page)


def read_document_text(path: Path) -> str:
    """Read raw text content from a supported file path."""
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported file extension: {suffix}")

    if suffix == ".pdf":
        raw_text = _read_pdf_text(path)
    else:
        raw_text = path.read_text(encoding="utf-8", errors="replace")

    return normalize_whitespace(raw_text)


def load_document(path: Path, base_dir: Path | None = None) -> DocumentRecord:
    """Load a single file and return a structured DocumentRecord."""
    resolved = path.resolve()
    content = read_document_text(resolved)
    digest = compute_sha256(content)
    stat = resolved.stat()
    modified_at = datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).isoformat()

    if base_dir is not None:
        try:
            source_path = str(resolved.relative_to(base_dir.resolve()))
        except ValueError:
            source_path = str(resolved)
    else:
        source_path = str(resolved)

    return DocumentRecord(
        doc_id=digest[:12],
        title=extract_title(resolved, content),
        source_path=source_path,
        extension=resolved.suffix.lower(),
        content=content,
        sha256=digest,
        byte_size=stat.st_size,
        word_count=len(content.split()),
        modified_at=modified_at,
    )


def discover_files(
    root_dir: Path,
    extensions: Iterable[str] = SUPPORTED_EXTENSIONS,
) -> list[Path]:
    """Recursively discover supported files sorted deterministically."""
    allowed = {ext.lower() for ext in extensions}
    if not root_dir.exists():
        raise FileNotFoundError(f"Directory does not exist: {root_dir}")

    files = [
        path
        for path in root_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in allowed
    ]
    return sorted(files, key=lambda p: str(p).lower())


def ingest_directory(
    root_dir: Path,
    deduplicate: bool = True,
) -> tuple[list[DocumentRecord], list[str]]:
    """Ingest all supported documents in a directory with optional deduplication.

    Returns:
        A tuple of (unique_documents, skipped_duplicate_paths).
    """
    documents: list[DocumentRecord] = []
    skipped_duplicates: list[str] = []
    seen_hashes: set[str] = set()

    for file_path in discover_files(root_dir):
        record = load_document(file_path, base_dir=root_dir)
        if not record.content:
            continue

        if deduplicate and record.sha256 in seen_hashes:
            skipped_duplicates.append(record.source_path)
            continue

        seen_hashes.add(record.sha256)
        documents.append(record)

    return documents, skipped_duplicates
