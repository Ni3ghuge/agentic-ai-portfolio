"""Turn uploaded files into plain text."""

import io
from pathlib import Path

from pypdf import PdfReader

SUPPORTED = {".pdf", ".txt", ".md"}


class UnsupportedFile(ValueError):
    pass


def load_text(filename: str, content: bytes) -> str:
    suffix = Path(filename).suffix.lower()
    if suffix not in SUPPORTED:
        raise UnsupportedFile(f"Unsupported file type '{suffix}'. Use: {', '.join(sorted(SUPPORTED))}")
    if suffix == ".pdf":
        reader = PdfReader(io.BytesIO(content))
        # One heading per page keeps page numbers in the citations.
        return "\n\n".join(f"# Page {n}\n{page.extract_text() or ''}" for n, page in enumerate(reader.pages, start=1))
    return content.decode("utf-8", errors="ignore")
