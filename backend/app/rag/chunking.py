"""Structure-aware chunking.

Interview points:
- Split on headings first, so a chunk never mixes two sections.
- Inside a section, use a sliding window of N words with overlap, so a
  sentence cut at a boundary still appears whole in the next chunk.
- Words are a cheap proxy for tokens (1 token ~ 0.75 words).
"""

import re
from dataclasses import dataclass

HEADING_RE = re.compile(r"^#{1,6}\s+(.*)")


@dataclass
class Chunk:
    text: str
    heading: str
    index: int


def split_sections(text: str) -> list[tuple[str, str]]:
    """Split markdown-like text into (heading, body) pairs."""
    sections: list[tuple[str, str]] = []
    heading = "Introduction"
    buf: list[str] = []
    for line in text.splitlines():
        match = HEADING_RE.match(line.strip())
        if match:
            body = "\n".join(buf).strip()
            if body:
                sections.append((heading, body))
            heading = match.group(1).strip()
            buf = []
        else:
            buf.append(line)
    body = "\n".join(buf).strip()
    if body:
        sections.append((heading, body))
    return sections


def sliding_window(words: list[str], size: int, overlap: int) -> list[list[str]]:
    if size <= 0:
        raise ValueError("chunk size must be positive")
    if not 0 <= overlap < size:
        raise ValueError("overlap must be >= 0 and smaller than chunk size")
    step = size - overlap
    windows: list[list[str]] = []
    for start in range(0, len(words), step):
        windows.append(words[start : start + size])
        if start + size >= len(words):
            break
    return windows


def chunk_document(text: str, chunk_size: int = 120, overlap: int = 20) -> list[Chunk]:
    chunks: list[Chunk] = []
    for heading, body in split_sections(text):
        for window in sliding_window(body.split(), chunk_size, overlap):
            chunks.append(Chunk(text=" ".join(window), heading=heading, index=len(chunks)))
    return chunks
