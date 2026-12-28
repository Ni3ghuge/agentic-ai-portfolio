"""Build the three sample PDFs for the Multimodal RAG Lab.

Run once: `python -m app.multimodal.make_samples`. The PDFs are committed, so the server
never runs this. Each document hides some answers where plain text extraction cannot see them:
- sales report: per-quarter growth is only in a bar chart, online share only in a line chart
- invoice: page 1 is a scanned image (no text layer), so the total needs OCR or a vision model
- research paper: the architecture is only in a diagram

The companies and numbers are made up for the demo.
"""

import io
import random
from pathlib import Path

import pymupdf
from PIL import Image, ImageDraw, ImageFilter, ImageFont

OUT = Path(__file__).parent / "samples"
A4 = pymupdf.paper_rect("a4")
MARGIN = 56


def font(size: int) -> ImageFont.ImageFont:
    return ImageFont.load_default(size=size)


def png(image: Image.Image) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, "PNG")
    return buffer.getvalue()


# ------------------------------------------------------------------ charts (images only)
def bar_chart(title: str, labels: list[str], values: list[float], unit: str) -> bytes:
    w, h = 900, 520
    img = Image.new("RGB", (w, h), "white")
    d = ImageDraw.Draw(img)
    d.text((40, 20), title, fill="black", font=font(30))
    top, bottom, left = 90, h - 70, 90
    d.line([(left, top), (left, bottom), (w - 40, bottom)], fill="#444", width=2)
    peak = max(values) * 1.2
    step = (w - left - 80) / len(values)
    for i, (label, v) in enumerate(zip(labels, values)):
        x = left + 30 + i * step
        y = bottom - (bottom - top) * v / peak
        d.rectangle([x, y, x + step * 0.6, bottom], fill="#3b6fb6")
        d.text((x + step * 0.12, y - 34), f"{v:g}{unit}", fill="black", font=font(24))
        d.text((x + step * 0.18, bottom + 14), label, fill="black", font=font(24))
    return png(img)


def line_chart(title: str, labels: list[str], values: list[float], unit: str) -> bytes:
    w, h = 900, 520
    img = Image.new("RGB", (w, h), "white")
    d = ImageDraw.Draw(img)
    d.text((40, 20), title, fill="black", font=font(30))
    top, bottom, left, right = 90, h - 70, 90, w - 50
    d.line([(left, top), (left, bottom), (right, bottom)], fill="#444", width=2)
    low, high = min(values) * 0.8, max(values) * 1.1
    points = [
        (left + 20 + i * (right - left - 40) / (len(values) - 1), bottom - (bottom - top) * (v - low) / (high - low))
        for i, v in enumerate(values)
    ]
    d.line(points, fill="#c0392b", width=4)
    for (x, y), label, v in zip(points, labels, values):
        d.ellipse([x - 6, y - 6, x + 6, y + 6], fill="#c0392b")
        d.text((x - 18, bottom + 14), label, fill="black", font=font(20))
    # Only the first and last values are printed; the rest must be read from the line.
    for (x, y), v in (points[0], values[0]), (points[-1], values[-1]):
        d.text((x - 20, y - 36), f"{v:g}{unit}", fill="black", font=font(22))
    return png(img)


def pie_chart(title: str, parts: list[tuple[str, float]]) -> bytes:
    w, h = 900, 520
    img = Image.new("RGB", (w, h), "white")
    d = ImageDraw.Draw(img)
    d.text((40, 20), title, fill="black", font=font(30))
    colours = ["#3b6fb6", "#e67e22", "#27ae60", "#8e44ad"]
    start = -90.0
    for (label, share), colour in zip(parts, colours):
        end = start + 360 * share / 100
        d.pieslice([80, 100, 460, 480], start, end, fill=colour)
        start = end
    for i, ((label, share), colour) in enumerate(zip(parts, colours)):
        y = 150 + i * 70
        d.rectangle([520, y, 550, y + 30], fill=colour)
        d.text((565, y), f"{label} {share:g}%", fill="black", font=font(26))
    return png(img)


def architecture_diagram() -> bytes:
    w, h = 1000, 560
    img = Image.new("RGB", (w, h), "white")
    d = ImageDraw.Draw(img)
    d.text((40, 20), "Figure 1: CAN architecture", fill="black", font=font(30))

    def box(x, y, bw, bh, text, fill):
        d.rounded_rectangle([x, y, x + bw, y + bh], radius=14, fill=fill, outline="#333", width=2)
        for i, line in enumerate(text.split("\n")):
            d.text((x + 18, y + 18 + i * 30), line, fill="black", font=font(24))

    def arrow(x1, y1, x2, y2, label=""):
        d.line([(x1, y1), (x2, y2)], fill="#333", width=3)
        length = max(1.0, ((x2 - x1) ** 2 + (y2 - y1) ** 2) ** 0.5)
        ux, uy = (x2 - x1) / length, (y2 - y1) / length  # unit vector along the arrow
        d.polygon([(x2, y2), (x2 - 14 * ux - 8 * uy, y2 - 14 * uy + 8 * ux), (x2 - 14 * ux + 8 * uy, y2 - 14 * uy - 8 * ux)], fill="#333")
        if label:
            d.text((x1 + 12, y1 - 32), label, fill="#a33", font=font(20))

    box(30, 200, 200, 120, "Document\ntokens", "#eef3fb")
    box(290, 180, 240, 160, "Encoder\n6 layers\nsparse attention", "#dbe8f8")
    box(700, 180, 230, 160, "Decoder\n6 layers", "#fde9d9")
    arrow(230, 260, 290, 260)
    arrow(530, 240, 700, 240, "key / value")
    box(700, 410, 230, 90, "Memory bank\n512 slots", "#e3f4e1")
    arrow(815, 410, 815, 340)
    d.text((290, 380), "Cross-attention passes encoder\nkeys and values to the decoder", fill="#333", font=font(20))
    d.text((770, 100), "Answer", fill="black", font=font(26))
    arrow(815, 180, 815, 140)
    return png(img)


def scanned_invoice() -> bytes:
    """An invoice drawn as a photo-like image: slightly rotated, grey and noisy, with no text layer."""
    w, h = 1240, 1754
    img = Image.new("L", (w, h), 246)
    d = ImageDraw.Draw(img)
    d.text((90, 90), "TAX INVOICE", fill=20, font=font(54))
    d.text((90, 180), "Shree Ganesh Packaging Pvt Ltd, Bhosari MIDC, Pune 411026", fill=30, font=font(28))
    d.text((90, 225), "GSTIN 27AAACS1234F1Z5", fill=30, font=font(28))
    rows = [
        ("Invoice no", "INV-2026-0417"),
        ("Invoice date", "12 Nov 2026"),
        ("Due date", "12 Dec 2026"),
        ("Bill to", "Brightline Retail Ltd, Mumbai"),
    ]
    for i, (k, v) in enumerate(rows):
        d.text((90, 320 + i * 50), k, fill=40, font=font(30))
        d.text((420, 320 + i * 50), v, fill=20, font=font(30))
    y = 580
    d.line([(90, y), (1150, y)], fill=60, width=3)
    for x, head in [(90, "Item"), (620, "Qty"), (780, "Rate (Rs)"), (980, "Amount (Rs)")]:
        d.text((x, y + 15), head, fill=20, font=font(30))
    items = [("Corrugated boxes 5-ply", "2,000", "28.00", "56,000"), ("Bubble wrap rolls", "150", "120.00", "18,000"), ("Printed tape", "350", "30.00", "10,500")]
    for i, row in enumerate(items):
        yy = y + 80 + i * 60
        for x, cell in zip((90, 620, 780, 980), row):
            d.text((x, yy), cell, fill=30, font=font(28))
    y2 = y + 80 + len(items) * 60 + 30
    d.line([(90, y2), (1150, y2)], fill=60, width=3)
    for i, (k, v) in enumerate([("Subtotal", "84,500"), ("GST @ 18%", "15,210"), ("Total amount due", "Rs 99,710")]):
        d.text((620, y2 + 30 + i * 60), k, fill=20, font=font(32))
        d.text((980, y2 + 30 + i * 60), v, fill=10, font=font(32))
    d.text((90, h - 200), "Authorised signatory", fill=60, font=font(26))
    random.seed(7)
    noisy = img.rotate(0.8, fillcolor=235).filter(ImageFilter.GaussianBlur(0.6))
    pixels = noisy.load()
    for _ in range(40000):
        x, y = random.randrange(w), random.randrange(h)
        pixels[x, y] = min(255, max(0, pixels[x, y] + random.randint(-60, 60)))
    return png(noisy.convert("RGB"))


# ------------------------------------------------------------------ PDF helpers
class Writer:
    """Writes text top to bottom on a page, with real headings (bigger, bold) and grid tables."""

    def __init__(self, doc: pymupdf.Document):
        self.doc = doc
        self.page = None
        self.y = 0.0

    def new_page(self):
        self.page = self.doc.new_page(width=A4.width, height=A4.height)
        self.y = MARGIN

    def heading(self, text: str, size: int = 16):
        self.page.insert_text((MARGIN, self.y + size), text, fontsize=size, fontname="hebo")
        self.y += size + 14

    def para(self, text: str, size: int = 11):
        rect = pymupdf.Rect(MARGIN, self.y, A4.width - MARGIN, A4.height - MARGIN)
        lines = max(1, round(len(text) * size * 0.5 / rect.width + 0.5))
        self.page.insert_textbox(rect, text, fontsize=size, fontname="helv")
        self.y += lines * size * 1.25 + 12

    def table(self, rows: list[list[str]], widths: list[float], row_h: float = 22):
        x0, y0 = MARGIN, self.y
        total = sum(widths)
        for r, row in enumerate(rows):
            y = y0 + r * row_h
            x = x0
            for c, cell in enumerate(row):
                self.page.insert_text((x + 6, y + 15), cell, fontsize=10, fontname="hebo" if r == 0 else "helv")
                x += widths[c]
        for r in range(len(rows) + 1):
            self.page.draw_line((x0, y0 + r * row_h), (x0 + total, y0 + r * row_h), width=0.8)
        x = x0
        for wdt in [0, *widths]:
            x += wdt
            self.page.draw_line((x, y0), (x, y0 + len(rows) * row_h), width=0.8)
        self.y = y0 + len(rows) * row_h + 18

    def image(self, data: bytes, height: float = 280):
        rect = pymupdf.Rect(MARGIN, self.y, A4.width - MARGIN, self.y + height)
        self.page.insert_image(rect, stream=data, keep_proportion=True)
        self.y += height + 14


# ------------------------------------------------------------------ documents
def sales_report() -> pymupdf.Document:
    doc = pymupdf.open()
    w = Writer(doc)

    w.new_page()
    w.heading("Brightline Retail: FY2026 sales report", 20)
    w.heading("Summary")
    w.para("Revenue grew in every quarter of FY2026, with the strongest jump after the festive-season launch in October. "
           "Growth per quarter is shown in Figure 1 on page 2, and revenue per quarter in Table 1 on page 3. "
           "The board approved two new stores in Nagpur and Nashik for FY2027.")
    w.heading("Highlights")
    w.para("Full-year revenue was Rs 144.6 crore, up 12.4% on FY2025. Gross margin improved from 31% to 33% because of "
           "better supplier terms. Customer returns fell to 4.1% of orders after the new quality checks at the warehouse.")

    w.new_page()
    w.heading("Growth by quarter")
    w.para("Figure 1 compares revenue growth for each quarter of FY2026 against the same quarter last year.")
    w.image(bar_chart("Figure 1: Revenue growth by quarter", ["Q1", "Q2", "Q3", "Q4"], [6, 9, 18, 11], "%"))
    w.para("The festive launch and the new loyalty programme drove the peak quarter.")

    w.new_page()
    w.heading("Revenue by quarter")
    w.para("Table 1: Revenue by quarter, FY2026 (Rs crore).")
    w.table([["Quarter", "Revenue (Rs cr)", "Orders (lakh)", "Average order (Rs)"],
             ["Q1", "30.1", "4.6", "654"], ["Q2", "32.8", "4.9", "669"],
             ["Q3", "38.7", "5.6", "691"], ["Q4", "43.0", "6.0", "717"]], [110, 130, 120, 140])
    w.para("Average order value rose every quarter as customers bought more premium electronics.")

    w.new_page()
    w.heading("Regions and marketing")
    w.para("Marketing spend rose 12% year on year, mostly in digital channels. The West region remains the largest market.")
    w.para("Table 2: Share of revenue by region, FY2026.")
    w.table([["Region", "Share of revenue", "Stores"], ["West", "34%", "41"], ["South", "29%", "33"],
             ["North", "22%", "27"], ["East", "15%", "18"]], [120, 150, 100])

    w.new_page()
    w.heading("Online sales")
    w.para("Figure 2 shows the online share of total sales for each month of FY2026, from April to March.")
    w.image(line_chart("Figure 2: Online share of sales by month",
                       ["Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec", "Jan", "Feb", "Mar"],
                       [18, 19, 19, 21, 22, 23, 27, 28, 27, 29, 30, 31], "%"))
    w.para("The app relaunch in October lifted the online share by four points in one month.")

    w.new_page()
    w.heading("Category mix")
    w.image(pie_chart("Figure 3: Revenue by category", [("Electronics", 41), ("Apparel", 27), ("Home", 19), ("Grocery", 13)]))
    w.para("Electronics stays the core category. Grocery is a pilot in 12 stores.")
    return doc


def invoice() -> pymupdf.Document:
    doc = pymupdf.open()
    page = doc.new_page(width=A4.width, height=A4.height)
    page.insert_image(A4, stream=scanned_invoice())  # page 1: image only, no text layer
    w = Writer(doc)
    w.new_page()
    w.heading("Terms and payment details")
    w.para("Payment terms: 30 days from the invoice date. A late payment fee of 1.5% per month is charged on overdue amounts.")
    w.para("Bank: HDFC Bank, Pimpri branch. Account name: Shree Ganesh Packaging Pvt Ltd. IFSC: HDFC0001234.")
    w.para("Goods once dispatched will not be taken back. Disputes are subject to Pune jurisdiction.")
    return doc


def paper() -> pymupdf.Document:
    doc = pymupdf.open()
    w = Writer(doc)

    w.new_page()
    w.heading("Compact Attention Networks for Document Question Answering", 18)
    w.para("A. Rao, M. Kulkarni, S. Iyer. Preprint, 2026.")
    w.heading("Abstract")
    w.para("We present Compact Attention Networks (CAN), an encoder-decoder model for answering questions about long "
           "business documents. CAN uses sparse attention in the encoder and a small memory bank, so documents of up to "
           "16,000 tokens fit on a single 16 GB GPU. On our DocQA-Retail benchmark CAN-base reaches 79.3% accuracy, "
           "8.1 points above a dense-attention baseline of similar size.")
    w.heading("1. Introduction")
    w.para("Business documents mix paragraphs, tables and charts. Dense attention grows with the square of the input "
           "length, so most models cut documents into short windows and lose links between distant sections.")

    w.new_page()
    w.heading("2. Architecture")
    w.para("Figure 1 shows how the parts of CAN are connected.")
    w.image(architecture_diagram(), 300)
    w.para("The memory bank is trained end to end with the rest of the model.")

    w.new_page()
    w.heading("3. Results")
    w.para("Table 1: Accuracy on DocQA-Retail (higher is better).")
    w.table([["Model", "Parameters", "Accuracy (%)", "Max tokens"], ["Dense baseline", "110M", "71.2", "4,096"],
             ["CAN-small", "60M", "74.8", "16,000"], ["CAN-base", "140M", "79.3", "16,000"]], [130, 110, 110, 110])
    w.para("CAN-small beats the baseline with about half the parameters.")
    w.heading("4. Limitations")
    w.para("CAN was tested only on English documents. Scanned pages must go through OCR first, and errors in OCR reduce accuracy.")
    return doc


SAMPLES = {"sales": sales_report, "invoice": invoice, "paper": paper}


def main() -> None:
    OUT.mkdir(exist_ok=True)
    for name, build in SAMPLES.items():
        doc = build()
        doc.save(OUT / f"{name}.pdf", garbage=4, deflate=True)
        print(name, doc.page_count, "pages", (OUT / f"{name}.pdf").stat().st_size // 1024, "KB")


if __name__ == "__main__":
    main()
