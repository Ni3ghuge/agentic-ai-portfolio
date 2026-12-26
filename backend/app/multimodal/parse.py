"""Read a PDF into elements: text paragraphs, tables and images, each with its page and section.

Interview points:
- PyMuPDF reads the text layer: fast, keeps font sizes (so headings can be found), but a table comes
  out as loose words, and images and scanned pages give no text at all.
- pdfplumber finds tables from their ruling lines and keeps rows and columns. The text inside a table
  is then skipped by PyMuPDF, so the numbers are not indexed twice.
- OCR (RapidOCR, ONNX on CPU) reads pixels: needed when a page is a scan with no text layer.
- A vision LLM can caption a chart ("Q3 +18%") or transcribe a whole page. Best quality, costs tokens,
  so the result is cached by image hash.
"""

import hashlib
import io
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
import pymupdf
from PIL import Image

from app.multimodal import llm

HEADING_SIZE = 13.0  # points: bigger text is a heading
MIN_IMAGE_SIDE = 100  # smaller images are logos and icons
SCAN_MAX_CHARS = 20  # a page with less text than this is treated as a scan
OCR_DPI = 150
VISION_DPI = 110
CAPTION_PROMPT = (
    "Describe this image so it can be found by search and used to answer questions. "
    "Say what kind of image it is and give its title, every label and every number you can read, and the main trend "
    "or what is connected to what. If it is a scanned document, transcribe its key fields, table rows and totals. "
    "Plain text, at most 150 words."
)
PAGE_PROMPT = (
    "Transcribe this document page as markdown. Keep headings, write tables as markdown tables, and describe each "
    "chart or diagram in one or two sentences with the numbers and labels it shows. Do not add anything that is not on the page."
)


@dataclass(frozen=True)
class Element:
    kind: str  # text | table | image (what the UI shows)
    page: int
    heading: str
    text: str
    parser: str
    image: str | None = None  # sha of the image bytes, for images
    kinds: frozenset[str] = frozenset()  # what the element contains, for evidence checks and type filters

    def has(self) -> frozenset[str]:
        return self.kinds or frozenset({self.kind})


@dataclass
class ParsedDoc:
    pages: int
    elements: list[Element]
    images: dict[str, bytes] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    tokens: dict[str, int] = field(default_factory=lambda: {"input": 0, "output": 0})
    vision_calls: int = 0
    vision_cached: int = 0


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()[:16]


# ------------------------------------------------------------------ OCR
@lru_cache
def _ocr_engine():
    from rapidocr_onnxruntime import RapidOCR

    return RapidOCR()


def ocr_lines(png: bytes) -> list[str]:
    """OCR text grouped into lines (top to bottom, left to right), so table rows stay on one line."""
    image = np.array(Image.open(io.BytesIO(png)).convert("RGB"))
    result, _ = _ocr_engine()(image)
    if not result:
        return []
    boxes = sorted(
        ((sum(p[1] for p in box) / 4, min(p[0] for p in box), max(p[1] for p in box) - min(p[1] for p in box), text) for box, text, _ in result),
        key=lambda b: b[0],
    )
    lines: list[list[tuple]] = []
    for box in boxes:
        if lines and abs(box[0] - lines[-1][0][0]) < max(8, box[2] * 0.6):
            lines[-1].append(box)
        else:
            lines.append([box])
    return ["   ".join(b[3] for b in sorted(line, key=lambda b: b[1])) for line in lines]


def render(page: pymupdf.Page, dpi: int) -> bytes:
    return page.get_pixmap(dpi=dpi).tobytes("png")


# ------------------------------------------------------------------ tables
def _markdown(rows: list[list[str | None]]) -> str:
    rows = [[" ".join((c or "").split()) for c in row] for row in rows if any(c for c in row)]
    if not rows:
        return ""
    lines = ["| " + " | ".join(rows[0]) + " |", "|" + "---|" * len(rows[0])]
    return "\n".join(lines + ["| " + " | ".join(r) + " |" for r in rows[1:]])


def plumber_tables(data: bytes) -> dict[int, list[tuple[tuple, str]]]:
    """page -> [(bbox, markdown table)]"""
    import pdfplumber

    out: dict[int, list[tuple[tuple, str]]] = {}
    with pdfplumber.open(io.BytesIO(data)) as pdf:
        for number, page in enumerate(pdf.pages, start=1):
            for table in page.find_tables():
                md = _markdown(table.extract())
                if md:
                    out.setdefault(number, []).append((table.bbox, md))
    return out


def plumber_text(data: bytes) -> dict[int, list[str]]:
    """Plain text per page from pdfplumber (used when PyMuPDF is not selected)."""
    import pdfplumber

    with pdfplumber.open(io.BytesIO(data)) as pdf:
        return {n: [p for p in (page.extract_text() or "").split("\n") if p.strip()] for n, page in enumerate(pdf.pages, start=1)}


def _inside(bbox: tuple, boxes: list[tuple]) -> bool:
    x0, y0, x1, y1 = bbox
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    return any(b[0] - 2 <= cx <= b[2] + 2 and b[1] - 2 <= cy <= b[3] + 2 for b in boxes)


# ------------------------------------------------------------------ main
def parse(data: bytes, parsers: tuple[str, ...], images_mode: str, vision_model: str = "groq-qwen", max_vision: int = 20) -> ParsedDoc:
    doc = pymupdf.open(stream=data, filetype="pdf")
    out = ParsedDoc(pages=doc.page_count, elements=[])
    tables = plumber_tables(data) if "pdfplumber" in parsers else {}
    loose_text = plumber_text(data) if "pdfplumber" in parsers and "pymupdf" not in parsers else {}

    def vision(prompt: str, image: bytes) -> str | None:
        if out.vision_calls + out.vision_cached >= max_vision:
            out.notes.append(f"Vision limit of {max_vision} images reached: the rest were skipped.")
            return None
        text, usage, cached = llm.cached_vision(vision_model, prompt, image)
        out.vision_cached += cached
        out.vision_calls += not cached
        out.tokens["input"] += usage["input"]
        out.tokens["output"] += usage["output"]
        return text

    for number, page in enumerate(doc, start=1):
        heading = f"Page {number}"
        scanned = len(page.get_text().strip()) < SCAN_MAX_CHARS
        table_boxes = [bbox for bbox, _ in tables.get(number, [])]
        page_has_image = False

        if "pymupdf" in parsers:
            for block in page.get_text("dict")["blocks"]:
                if block.get("type") != 0:
                    continue
                spans = [s for line in block["lines"] for s in line["spans"] if s["text"].strip()]
                if not spans:
                    continue
                text = " ".join(" ".join(s["text"] for s in line["spans"]).strip() for line in block["lines"]).strip()
                if max(s["size"] for s in spans) >= HEADING_SIZE:
                    heading = text
                    continue
                if _inside(block["bbox"], table_boxes):
                    continue  # pdfplumber gives this table with its rows intact
                out.elements.append(Element("text", number, heading, text, "pymupdf"))
        elif loose_text.get(number):
            out.elements.append(Element("text", number, heading, "\n".join(loose_text[number]), "pdfplumber"))

        for _, md in tables.get(number, []):
            out.elements.append(Element("table", number, heading, md, "pdfplumber"))

        if "ocr" in parsers and scanned:
            lines = ocr_lines(render(page, OCR_DPI))
            if lines:
                out.elements.append(Element("text", number, heading, "\n".join(lines), "ocr", kinds=frozenset({"text", "table", "image"})))

        # Images inside the page (charts, photos, or the whole page when it is a scan).
        for info in page.get_images(full=True):
            pix = pymupdf.Pixmap(doc, info[0])
            if pix.width < MIN_IMAGE_SIDE or pix.height < MIN_IMAGE_SIDE:
                continue
            if pix.n - pix.alpha >= 4:  # CMYK -> RGB
                pix = pymupdf.Pixmap(pymupdf.csRGB, pix)
            png = pix.tobytes("png")
            page_has_image = True
            if images_mode == "ignore":
                continue
            key = sha(png)
            out.images[key] = png
            kinds = frozenset({"image", "text", "table"}) if scanned else frozenset({"image"})
            if images_mode == "caption":
                text = vision(CAPTION_PROMPT, png)
                if text is None:
                    continue
            elif images_mode == "ocr":
                text = "\n".join(ocr_lines(png))
            else:  # clip: the picture itself is searched; no text for keyword search
                text = ""
            out.elements.append(Element("image", number, heading, text, images_mode, image=key, kinds=kinds))

        if "vision_page" in parsers:
            png = render(page, VISION_DPI)
            text = vision(PAGE_PROMPT, png)
            if text:
                kinds = {"text"} | ({"table"} if "|" in text else set()) | ({"image"} if page_has_image else set())
                out.elements.append(Element("image" if page_has_image else "text", number, heading, text, "vision_page", kinds=frozenset(kinds)))

    if not out.elements:
        out.notes.append("Nothing was read from this document: for a scanned PDF, add OCR or a vision parser.")
    return out


def to_pdf(filename: str, content: bytes) -> bytes:
    """Uploads: a PNG or JPG becomes a one-page PDF, so everything goes through the same parser."""
    name = filename.lower()
    if name.endswith(".pdf"):
        return content
    kind = "png" if name.endswith(".png") else "jpg"
    image_doc = pymupdf.open(stream=content, filetype=kind)
    return image_doc.convert_to_pdf()
