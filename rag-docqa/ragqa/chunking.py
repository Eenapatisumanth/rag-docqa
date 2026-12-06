"""Document loading and chunking.

Splits text into overlapping chunks along sentence boundaries so that a chunk
never cuts a sentence in half (unless a single sentence is longer than the
chunk size).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")


@dataclass
class Chunk:
    id: str
    text: str
    source: str
    metadata: dict = field(default_factory=dict)


def load_text(path: str | Path) -> str:
    """Load a .txt/.md file, or a .pdf if pypdf is installed."""
    path = Path(path)
    if path.suffix.lower() == ".pdf":
        try:
            from pypdf import PdfReader
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError("Install pypdf to read PDFs: pip install pypdf") from exc
        reader = PdfReader(str(path))
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    return path.read_text(encoding="utf-8")


def split_sentences(text: str) -> list[str]:
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []
    return [s for s in _SENTENCE_SPLIT.split(text) if s]


def chunk_text(text: str, source: str, chunk_size: int = 500, overlap: int = 100) -> list[Chunk]:
    """Greedily pack sentences into chunks of ~chunk_size characters.

    The last sentences of each chunk (up to `overlap` characters) are repeated
    at the start of the next chunk to preserve context across boundaries.
    """
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    sentences = split_sentences(text)
    chunks: list[Chunk] = []
    current: list[str] = []
    current_len = 0

    def flush() -> None:
        if current:
            idx = len(chunks)
            chunks.append(Chunk(id=f"{source}::{idx}", text=" ".join(current), source=source,
                                metadata={"chunk_index": idx}))

    for sentence in sentences:
        if current and current_len + len(sentence) + 1 > chunk_size:
            flush()
            # carry over trailing sentences for overlap
            carried: list[str] = []
            carried_len = 0
            for prev in reversed(current):
                if carried_len + len(prev) > overlap:
                    break
                carried.insert(0, prev)
                carried_len += len(prev) + 1
            current, current_len = carried, carried_len
        current.append(sentence)
        current_len += len(sentence) + 1
    flush()
    return chunks


def chunk_directory(directory: str | Path, **kwargs) -> list[Chunk]:
    chunks: list[Chunk] = []
    for path in sorted(Path(directory).iterdir()):
        if path.suffix.lower() in {".txt", ".md", ".pdf"}:
            chunks.extend(chunk_text(load_text(path), source=path.name, **kwargs))
    return chunks
