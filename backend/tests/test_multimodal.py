"""Multimodal RAG Lab: parsing, chunking, indexes, config checks and a full run with a fake model.

No API key or model download is needed: embeddings are a word-hash, and the LLM is faked.
"""

import hashlib
import re

import numpy as np
import pytest

from app.multimodal import llm, pipeline
from app.multimodal.chunk import build_chunks
from app.multimodal.options import MMConfig, unavailable
from app.multimodal.parse import parse
from app.multimodal.vectors import VectorIndex

SALES = (pipeline.SAMPLES_DIR / "sales.pdf").read_bytes()
INVOICE = (pipeline.SAMPLES_DIR / "invoice.pdf").read_bytes()
DIM = 256


def fake_vectors(texts: list[str]) -> np.ndarray:
    """Bag of words hashed into 256 numbers: similar words -> similar vectors, good enough for tests."""
    out = np.zeros((len(texts), DIM), dtype="float32")
    for row, text in enumerate(texts):
        for word in re.findall(r"[a-z0-9]+", text.lower()):
            out[row, int(hashlib.md5(word.encode()).hexdigest(), 16) % DIM] += 1
    return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)


@pytest.fixture
def fake_models(monkeypatch, tmp_path):
    monkeypatch.setattr(pipeline, "embed_passages", lambda texts, model: fake_vectors(texts))
    monkeypatch.setattr(pipeline, "embed_query", lambda text, model: fake_vectors([text])[0])
    calls = []

    def fake_chat(model, system, text, images=(), max_tokens=700):
        calls.append({"model": model, "images": len(images), "text": text})
        if "claims" in text:
            return '{"claims": [{"claim": "Q3 grew 18%", "supported": true}]}', {"input": 100, "output": 20}
        return "Q3 had the highest growth, 18% [1].", {"input": 900, "output": 30}

    monkeypatch.setattr(llm, "chat", fake_chat)
    for cache in (pipeline._parsed, pipeline._embedded, pipeline._indexes):
        cache.clear()
    return calls


# ------------------------------------------------------------------ parsing
def test_pdfplumber_keeps_table_rows_and_pymupdf_finds_headings():
    doc = parse(SALES, ("pdfplumber", "pymupdf"), "ignore")
    tables = [e for e in doc.elements if e.kind == "table"]
    assert any("| Q3 | 38.7 | 5.6 | 691 |" in t.text for t in tables)
    assert {e.heading for e in doc.elements} >= {"Summary", "Revenue by quarter", "Online sales"}
    # The table's words are not indexed twice as loose text.
    assert not any(e.kind == "text" and "38.7" in e.text for e in doc.elements)


def test_text_layer_alone_misses_charts():
    doc = parse(SALES, ("pymupdf",), "ignore")
    assert not any(e.kind == "image" for e in doc.elements)
    assert not any("18%" in e.text for e in doc.elements)  # growth per quarter is only in the bar chart


def test_scanned_page_has_no_text_without_ocr():
    doc = parse(INVOICE, ("pymupdf",), "ignore")
    assert {e.page for e in doc.elements} == {2}


def test_sample_vision_outputs_are_shipped(monkeypatch):
    """The demo server must not pay for captions of the sample documents: they come from the cache."""
    def no_model(*args, **kwargs):
        raise AssertionError("the vision model was called for a sample document")

    monkeypatch.setattr(llm, "chat", no_model)
    for name in ("sales", "invoice", "paper"):
        data = (pipeline.SAMPLES_DIR / f"{name}.pdf").read_bytes()
        doc = parse(data, ("pymupdf", "vision_page"), "caption")
        assert doc.vision_calls == 0 and doc.vision_cached > 0
    captions = [e.text for e in parse(SALES, ("pymupdf",), "caption").elements if e.kind == "image"]
    assert any("18%" in c for c in captions)


# ------------------------------------------------------------------ chunking
@pytest.mark.parametrize("method", ["fixed", "fixed_overlap", "recursive", "sentence", "page", "heading", "semantic", "table", "parent_child"])
def test_every_chunking_method_keeps_pages(method):
    doc = parse(SALES, ("pdfplumber", "pymupdf"), "ignore")
    chunks = build_chunks(doc, method, 60, 10, embed=fake_vectors)
    assert chunks and all(1 <= c.page <= 6 for c in chunks)
    if method == "page":
        assert len(chunks) == 6
    if method == "table":
        assert any(c.kind == "table" and c.text.startswith("| Quarter |") and "| Q4 |" in c.text for c in chunks)
    if method == "parent_child":
        assert all(c.parent and len(c.parent) > len(c.text) for c in chunks if c.kind != "image")


# ------------------------------------------------------------------ indexes
@pytest.mark.parametrize(("db", "kind"), [("numpy", "flat"), ("faiss", "flat"), ("faiss", "hnsw"), ("faiss", "ivf"), ("faiss", "ivf_pq"), ("chroma", "hnsw")])
def test_every_index_finds_an_exact_copy(db, kind):
    rng = np.random.default_rng(0)
    vectors = rng.normal(size=(200, 32)).astype("float32")
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    index = VectorIndex(vectors, db, kind, ef_search=64, nprobe=64)  # nprobe = all clusters: no misses
    ids, scores = index.search(vectors[17], 5)
    assert ids[0] == 17 and len(ids) == 5
    if kind != "ivf_pq":  # PQ scores are approximate
        assert scores[0] == pytest.approx(1.0, abs=1e-3)


def test_ivf_with_one_probe_can_miss_neighbours():
    rng = np.random.default_rng(1)
    vectors = rng.normal(size=(400, 32)).astype("float32")
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    index = VectorIndex(vectors, "faiss", "ivf", nprobe=1)
    queries = rng.normal(size=(30, 32)).astype("float32")
    recall = np.mean([len(set(index.search(q, 10)[0]) & set(index.exact(q, 10))) / 10 for q in queries])
    assert recall < 1.0  # approximate search trades recall for speed


# ------------------------------------------------------------------ config
def test_config_checks_index_support_and_overlap():
    with pytest.raises(ValueError, match="does not support"):
        MMConfig(vector_db="chroma", index="ivf")
    with pytest.raises(ValueError, match="Overlap"):
        MMConfig(chunk_size=50, overlap=60)
    with pytest.raises(ValueError, match="Unknown"):
        MMConfig(generator="gpt-9")


def test_cloud_and_heavy_options_are_reported_not_hidden():
    off = unavailable()
    assert "Not connected" in off["vector_db"]["pinecone"]
    assert "Not connected" in off["generator"]["foundry-gpt-4o"]
    assert "numpy" not in off["vector_db"] and "faiss" not in off["vector_db"]
    reasons = MMConfig(vector_db="pinecone", index="managed").blocked()
    assert any("pinecone" in r for r in reasons)


# ------------------------------------------------------------------ full run
def test_text_only_setup_misses_the_chart_answer(fake_models):
    cfg = MMConfig(parsing=["pymupdf"], images="ignore", chunking="recursive", retrieval="hybrid", reranker="none")
    result = pipeline.run("sales", "Which quarter had the highest revenue growth, and by how much?", cfg)
    assert result["has_key"] and result["evidence_rank"] is None  # no chunk holds the chart
    assert [s["name"] for s in result["steps"]][:4] == ["Parse", "Chunk", "Embed chunks", "Build index"]
    again = pipeline.run("sales", "What was full-year revenue for FY2026?", cfg)
    assert all(s["cached"] for s in again["steps"][:4])  # indexing is done once per document and setup


def test_multimodal_setup_sends_the_chart_to_the_vision_model(fake_models):
    cfg = MMConfig(parsing=["pymupdf", "pdfplumber"], images="caption", chunking="table", retrieval="hybrid", reranker="none", top_k=5)
    result = pipeline.run("sales", "Which quarter had the highest revenue growth, and by how much?", cfg)
    assert result["correct"] is True and result["faithfulness"] == 1.0
    assert result["evidence_rank"] is not None and result["evidence_rank"] <= 5
    answer_call = next(c for c in fake_models if "Question:" in c["text"])
    assert answer_call["images"] >= 1  # the chart itself, not only its caption
    assert result["tokens"] > 0 and result["cost"] > 0


def test_long_pdf_upload_takes_a_page_range():
    import pymupdf

    doc = pymupdf.open()
    for n in range(1, 31):
        doc.new_page().insert_text((72, 72), f"This is page {n} of the book.")
    book = doc.tobytes()
    with pytest.raises(pipeline.PipelineError, match="30 pages"):
        pipeline.add_upload("book.pdf", book)
    with pytest.raises(pipeline.PipelineError, match="Up to 12"):
        pipeline.add_upload("book.pdf", book, 1, 20)
    up = pipeline.add_upload("book.pdf", book, 21, 24)
    assert up["pages"] == 4 and up["total_pages"] == 30 and "pages 21-24" in up["name"]
    _, pdf = pipeline.doc_bytes(up["id"])
    assert "page 21 of" in pymupdf.open(stream=pdf, filetype="pdf")[0].get_text()
    assert pipeline.page_offset(up["id"]) == 20  # answers cite page 21, not page 1


def test_answer_key_matching():
    key = pipeline.answer_key("invoice", "what is the total amount due including GST, and when is it due?")
    assert key and pipeline.is_correct("Rs 99,710, due on 12 Dec 2026.", key)
    assert not pipeline.is_correct("Rs 84,500.", key)
    assert pipeline.answer_key("sales", "a question that is not in the test set") is None
