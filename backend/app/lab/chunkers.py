"""Six ways to split the same documents.

Interview points:
- fixed:     N words at a time. Simple, but cuts through sentences and topics.
- sentence:  packs whole sentences up to N words. Never cuts a sentence.
- recursive: packs paragraphs, and falls back to sentences only when a paragraph is too long.
- heading:   never mixes two sections. Best when documents are well structured.
- semantic:  starts a new chunk where the meaning changes (low similarity between neighbours).
- agentic:   an LLM reads the document and decides where each topic starts. Best quality, highest cost.
"""

import re
from dataclasses import dataclass

import numpy as np

from app.rag.chunking import chunk_document, sliding_window, split_sections

SENTENCE_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9])")
SEMANTIC_PERCENTILE = 30  # split at the 30% weakest links between neighbouring sentences


@dataclass(frozen=True)
class LabChunk:
    source: str
    heading: str
    text: str


@dataclass(frozen=True)
class Unit:
    """A piece of text that should stay whole (a sentence or a paragraph)."""

    heading: str
    text: str

    @property
    def words(self) -> int:
        return len(self.text.split())


def paragraphs(doc: str) -> list[Unit]:
    return [
        Unit(heading, " ".join(p.split()))
        for heading, body in split_sections(doc)
        for p in body.split("\n\n")
        if p.strip()
    ]


def sentences(doc: str) -> list[Unit]:
    return [Unit(p.heading, s) for p in paragraphs(doc) for s in SENTENCE_RE.split(p.text)]


def pack(units: list[Unit], size: int, overlap: int) -> list[list[Unit]]:
    """Fill each chunk with whole units up to `size` words; repeat the last ones as overlap."""
    chunks: list[list[Unit]] = []
    current: list[Unit] = []
    for unit in units:
        if current and sum(u.words for u in current) + unit.words > size:
            chunks.append(current)
            carried: list[Unit] = []
            for previous in reversed(current):
                carried_words = sum(u.words for u in carried) + previous.words
                if carried_words > overlap or carried_words + unit.words > size:
                    break
                carried.insert(0, previous)
            current = carried
        current = [*current, unit]
    return [*chunks, current] if current else chunks


def split_at(units: list[Unit], starts: set[int]) -> list[list[Unit]]:
    """Start a new group at each index in `starts`."""
    groups: list[list[Unit]] = []
    for i, unit in enumerate(units):
        if i == 0 or i in starts:
            groups.append([])
        groups[-1].append(unit)
    return groups


def semantic_starts(vectors: np.ndarray) -> set[int]:
    """Indices where the text changes topic. `vectors` are normalised sentence embeddings."""
    if len(vectors) < 3:
        return set()
    similarity = np.sum(vectors[:-1] * vectors[1:], axis=1)
    threshold = np.percentile(similarity, SEMANTIC_PERCENTILE)
    return {i + 1 for i, s in enumerate(similarity) if s < threshold}


def chunk(source: str, doc: str, method: str, size: int, overlap: int, embed=None, llm_starts=None) -> list[LabChunk]:
    """`embed` is used by semantic only; `llm_starts` (sentence indices) by agentic only."""
    if method == "heading":
        return [LabChunk(source, c.heading, c.text) for c in chunk_document(doc, size, overlap)]

    if method == "fixed":
        words = [(p.heading, w) for p in paragraphs(doc) for w in p.text.split()]
        return [
            LabChunk(source, window[0][0], " ".join(w for _, w in window))
            for window in sliding_window(words, size, overlap)
        ]

    if method == "recursive":
        units = []
        for p in paragraphs(doc):
            units += [p] if p.words <= size else [Unit(p.heading, s) for s in SENTENCE_RE.split(p.text)]
        groups = pack(units, size, overlap)
    elif method == "sentence":
        groups = pack(sentences(doc), size, overlap)
    elif method == "semantic":
        units = sentences(doc)
        groups = [part for g in split_at(units, semantic_starts(embed([u.text for u in units]))) for part in pack(g, size, 0)]
    elif method == "agentic":
        groups = split_at(sentences(doc), set(llm_starts))
    else:
        raise ValueError(f"Unknown chunking method: {method}")
    return [LabChunk(source, g[0].heading, " ".join(u.text for u in g)) for g in groups]
