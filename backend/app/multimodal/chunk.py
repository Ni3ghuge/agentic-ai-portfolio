"""Split parsed elements into chunks. Chunks never cross a page, so every citation has a page number.

Interview points:
- Text methods (fixed, recursive, sentence, heading, semantic) reuse the Experiment Lab chunkers.
- Images are always their own chunk: a caption mixed into a paragraph is hard to find again.
- "table": every table stays one chunk, so numbers keep their column headers.
- "page": one chunk per page with its text, tables and captions together. Big chunks, full context.
- "parent_child" (small-to-big): search small chunks for precision, send the whole page to the LLM.
"""

from dataclasses import dataclass, field

from app.lab.chunkers import chunk as text_chunk
from app.multimodal.parse import Element, ParsedDoc

CHILD_DIVISOR = 3  # parent-child: children are a third of the chunk size


@dataclass
class Chunk:
    id: int
    kind: str  # text | table | image
    page: int
    heading: str
    text: str
    kinds: frozenset[str]
    images: tuple[str, ...] = ()  # image shas, so a vision model can look at the picture itself
    parent: str = ""  # parent-child: the bigger text that is sent to the LLM
    parser: str = ""
    context: str = ""  # contextual retrieval: a line about the document, added before embedding

    @property
    def search_text(self) -> str:
        return f"{self.context}\n{self.heading}\n{self.text}".strip() if self.context else self.text

    def contains(self, kinds: set[str] | list[str]) -> bool:
        return bool(self.kinds & set(kinds))


def _page_markdown(elements: list[Element]) -> str:
    lines, heading = [], None
    for e in elements:
        if e.heading != heading:
            lines.append(f"# {e.heading}")
            heading = e.heading
        lines.append(e.text)
    return "\n\n".join(lines)


def _kinds_of(text: str, elements: list[Element]) -> frozenset[str]:
    """Which kinds of content a text chunk holds: tables are spotted by their markdown pipes."""
    kinds = {"text"}
    if "|" in text and any(e.kind == "table" for e in elements):
        kinds.add("table")
    start = " ".join(text.split())[:50]
    for e in elements:  # OCR and vision transcripts carry what the page held (a scan holds text, tables and an image)
        if e.parser in ("ocr", "vision_page") and start in " ".join(e.text.split()):
            kinds |= e.has()
    return frozenset(kinds)


def build_chunks(parsed: ParsedDoc, method: str, size: int, overlap: int, embed=None) -> list[Chunk]:
    chunks: list[Chunk] = []

    def add(**kw) -> None:
        chunks.append(Chunk(id=len(chunks), **kw))

    for page in sorted({e.page for e in parsed.elements}):
        on_page = [e for e in parsed.elements if e.page == page]
        images = [e for e in on_page if e.kind == "image" and e.parser != "vision_page"]
        flowing = [e for e in on_page if e not in images and not (method == "table" and e.kind == "table")]

        if method == "page":
            parts = [e for e in on_page if e.text]
            if parts:
                add(kind="image" if images else ("table" if any(e.kind == "table" for e in parts) else "text"),
                    page=page, heading=parts[0].heading, text=_page_markdown(parts),
                    kinds=frozenset().union(*(e.has() for e in on_page)), images=tuple(e.image for e in images if e.image),
                    parser="+".join(sorted({e.parser for e in parts})))
            continue

        if flowing:
            doc = _page_markdown(flowing)
            if method == "parent_child":
                child_size = max(30, size // CHILD_DIVISOR)
                pieces = text_chunk(f"p{page}", doc, "recursive", child_size, min(overlap, child_size // 2))
            else:
                lab_method = "fixed" if method in ("fixed", "fixed_overlap") else method
                if method == "table":
                    lab_method = "recursive"
                pieces = text_chunk(f"p{page}", doc, lab_method, size, 0 if method == "fixed" else overlap, embed=embed)
            for piece in pieces:
                kinds = _kinds_of(piece.text, flowing)
                add(kind="table" if "table" in kinds and len(kinds) == 2 else "text", page=page, heading=piece.heading,
                    text=piece.text, kinds=kinds, parent=doc if method == "parent_child" else "",
                    parser="+".join(sorted({e.parser for e in flowing})))

        if method == "table":
            for e in on_page:
                if e.kind == "table":
                    add(kind="table", page=page, heading=e.heading, text=e.text, kinds=frozenset({"table"}), parser=e.parser)

        for e in images:
            add(kind="image", page=page, heading=e.heading, text=e.text, kinds=e.has(), images=(e.image,) if e.image else (), parser=e.parser)
    return chunks


@dataclass
class ChunkStats:
    count: int
    by_kind: dict[str, int] = field(default_factory=dict)
    avg_words: int = 0


def stats(chunks: list[Chunk]) -> ChunkStats:
    by_kind: dict[str, int] = {}
    for c in chunks:
        by_kind[c.kind] = by_kind.get(c.kind, 0) + 1
    words = [len(c.text.split()) for c in chunks if c.text]
    return ChunkStats(len(chunks), by_kind, round(sum(words) / len(words)) if words else 0)
