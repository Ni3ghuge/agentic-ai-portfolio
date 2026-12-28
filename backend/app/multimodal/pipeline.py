"""Run one Multimodal RAG setup end to end and measure every step.

parse -> chunk -> embed -> index -> (rewrite) -> search -> fuse -> rerank -> answer (with images) -> judge

Interview points:
- Indexing (parse, chunk, embed, build) happens once per document and setup, so it is cached; the page
  shows it as "cached" on the next question. Query time is what a user waits for.
- Hybrid = vector ranking + BM25 ranking merged with Reciprocal Rank Fusion (ranks, not scores).
- CLIP image vectors are a second ranking fused the same way.
- The answer model gets the retrieved text, and the retrieved images themselves when it can see.
- The judge counts the answer's claims that the retrieved context supports: faithfulness.
- Answer accuracy and Recall@5 use the known answers of the 18 test questions (samples.json).
"""

import json
import math
import re
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

from app.config import get_settings
from app.multimodal import llm
from app.multimodal.chunk import Chunk, build_chunks, stats
from app.multimodal.options import RERANKERS, MMConfig, generators
from app.multimodal.parse import ParsedDoc, parse, to_pdf
from app.multimodal.vectors import VectorIndex, embed_clip_text, embed_images, embed_passages, embed_query
from app.rag.retriever import reciprocal_rank_fusion
from app.rag.store import tokenize

SAMPLES_DIR = Path(__file__).parent / "samples"
SAMPLES = json.loads((Path(__file__).parent / "samples.json").read_text(encoding="utf-8"))
HELPER_MODEL = "groq-oss-20b"  # small, fast model for query rewrites and document summaries
MAX_UPLOADS = 8
MAX_UPLOAD_PAGES = 12
MAX_ANSWER_IMAGES = 3
MMR_LAMBDA = 0.7  # 1 = only relevance, 0 = only variety
EVAL_DEPTH = 10  # MRR looks at the first 10 results


class PipelineError(ValueError):
    """A setup that cannot run (unavailable option, empty document, model failure)."""


class LRU(OrderedDict):
    def __init__(self, size: int):
        super().__init__()
        self.size = size

    def put(self, key, value):
        self[key] = value
        self.move_to_end(key)
        while len(self) > self.size:
            self.popitem(last=False)


_lock = threading.Lock()
_uploads: LRU = LRU(MAX_UPLOADS)
_parsed: LRU = LRU(24)
_embedded: LRU = LRU(24)
_indexes: LRU = LRU(24)


def ms(start: float) -> int:
    return round((time.perf_counter() - start) * 1000)


# ------------------------------------------------------------------ documents
def documents() -> list[dict]:
    import pymupdf

    out = []
    for d in SAMPLES["docs"]:
        pages = pymupdf.open(SAMPLES_DIR / d["file"]).page_count
        questions = [q for q in SAMPLES["questions"] if q["doc"] == d["id"]]
        out.append({**d, "pages": pages, "question": questions[0]["q"], "questions": [q["q"] for q in questions]})
    return out


_page_offsets: dict[str, int] = {}  # upload id -> pages skipped before the chosen range


def add_upload(filename: str, content: bytes, page_from: int | None = None, page_to: int | None = None) -> dict:
    """Keep an upload in memory. A long PDF is cut to the chosen pages (at most MAX_UPLOAD_PAGES), so a
    500-page book can still be studied a chapter at a time on a small server."""
    import pymupdf

    from app.multimodal.parse import sha

    doc = pymupdf.open(stream=to_pdf(filename, content), filetype="pdf")
    total = doc.page_count
    if page_from is None and page_to is None:
        if total > MAX_UPLOAD_PAGES:
            raise PipelineError(
                f"This file has {total} pages. Choose up to {MAX_UPLOAD_PAGES} of them in 'Pages from / to' "
                f"(for example 1 to {MAX_UPLOAD_PAGES}) and upload again."
            )
        page_from, page_to = 1, total
    page_from = page_from or 1
    page_to = min(page_to or page_from + MAX_UPLOAD_PAGES - 1, total)
    if not 1 <= page_from <= page_to:
        raise PipelineError(f"Pages must be between 1 and {total}, and 'from' must not be after 'to'.")
    if page_to - page_from + 1 > MAX_UPLOAD_PAGES:
        raise PipelineError(f"Up to {MAX_UPLOAD_PAGES} pages at a time: {page_from} to {page_to} is {page_to - page_from + 1}.")
    if (page_from, page_to) != (1, total):
        doc.select(list(range(page_from - 1, page_to)))
    pdf = doc.tobytes(garbage=3, deflate=True)
    name = Path(filename).name if (page_from, page_to) == (1, total) else f"{Path(filename).name} (pages {page_from}-{page_to})"
    doc_id = f"up-{sha(pdf)[:12]}"
    _uploads.put(doc_id, (name, pdf))
    _page_offsets[doc_id] = page_from - 1
    return {"id": doc_id, "name": name, "pages": page_to - page_from + 1, "total_pages": total, "first_page": page_from}


def page_offset(doc_id: str) -> int:
    """Uploads cut to a page range show the page numbers of the original file."""
    return _page_offsets.get(doc_id, 0)


def doc_bytes(doc_id: str) -> tuple[str, bytes]:
    for d in SAMPLES["docs"]:
        if d["id"] == doc_id:
            return d["name"], (SAMPLES_DIR / d["file"]).read_bytes()
    if doc_id in _uploads:
        return _uploads[doc_id]
    raise PipelineError("Document not found. Uploads are kept in memory only: upload it again.")


def doc_image(doc_id: str, key: str) -> bytes | None:
    for (d, *_), (parsed, _) in list(_parsed.items()):
        if d == doc_id and key in parsed.images:
            return parsed.images[key]
    return None


# ------------------------------------------------------------------ indexing (cached)
@dataclass
class Bundle:
    chunks: list[Chunk]
    vectors: np.ndarray
    index: VectorIndex
    bm25: BM25Okapi | None
    image_rows: list[int]
    image_index: VectorIndex | None
    parsed: ParsedDoc
    steps: list[dict] = field(default_factory=list)
    tokens: dict[str, int] = field(default_factory=lambda: {"input": 0, "output": 0})  # spent building it this time


def _step(name: str, took: int, cached: bool) -> dict:
    return {"name": name, "ms": 0 if cached else took, "cached": cached, "first_ms": took}


def _summary(name: str, parsed: ParsedDoc) -> tuple[str, dict]:
    """Contextual retrieval: one short LLM summary per document, added to every chunk before embedding."""
    text = " ".join(e.text for e in parsed.elements if e.kind != "image")[:6000]
    return llm.cached_text(HELPER_MODEL, "You write one-sentence summaries of documents.",
                           f"Document '{name}'. In one sentence of at most 30 words, say what this document is about.\n\n{text}", 120)


def build(doc_id: str, cfg: MMConfig) -> Bundle:
    name, data = doc_bytes(doc_id)
    steps, spent = [], {"input": 0, "output": 0}
    use_clip = cfg.images == "clip" or cfg.image_embedding == "clip-b32"

    pkey = (doc_id, tuple(cfg.parsing), cfg.images)
    with _lock:
        hit = _parsed.get(pkey)
    if hit is None:
        start = time.perf_counter()
        try:
            parsed = parse(data, tuple(cfg.parsing), cfg.images)
        except llm.ModelError as exc:
            raise PipelineError(f"Vision model: {exc}") from exc
        hit = (parsed, ms(start))
        with _lock:
            _parsed.put(pkey, hit)
        steps.append(_step("Parse", hit[1], False))
        _add(spent, parsed.tokens)
    else:
        steps.append(_step("Parse", hit[1], True))
    parsed = hit[0]

    ekey = (*pkey, cfg.chunking, cfg.chunk_size, cfg.overlap, cfg.contextual, cfg.embedding, use_clip)
    with _lock:
        embedded = _embedded.get(ekey)
    if embedded is None:
        start = time.perf_counter()
        chunks = build_chunks(parsed, cfg.chunking, cfg.chunk_size, cfg.overlap, embed=lambda texts: embed_passages(texts, cfg.embedding))
        if not chunks:
            raise PipelineError("No chunks: nothing was read from this document with these parsers. Add OCR or a vision parser for scans.")
        if cfg.contextual:
            try:
                summary, usage = _summary(name, parsed)
            except llm.ModelError as exc:
                raise PipelineError(f"Contextual retrieval: {exc}") from exc
            _add(spent, usage)
            for c in chunks:
                c.context = f"From '{name}': {summary} Section: {c.heading}, page {c.page}."
        chunk_ms = ms(start)
        start = time.perf_counter()
        texts = [c.search_text or f"Image on page {c.page}, section {c.heading}" for c in chunks]
        vectors = embed_passages(texts, cfg.embedding)
        image_rows = [c.id for c in chunks if c.images] if use_clip else []
        image_vectors = embed_images([parsed.images[chunks[i].images[0]] for i in image_rows]) if image_rows else None
        embedded = (chunks, vectors, image_rows, image_vectors, chunk_ms, ms(start))
        with _lock:
            _embedded.put(ekey, embedded)
        cached = False
    else:
        cached = True
    chunks, vectors, image_rows, image_vectors, chunk_ms, embed_ms = embedded
    steps += [_step("Chunk", chunk_ms, cached), _step("Embed chunks", embed_ms, cached)]

    ikey = (*ekey, cfg.vector_db, cfg.index, cfg.ef_search, cfg.nprobe)
    with _lock:
        built = _indexes.get(ikey)
    if built is None:
        start = time.perf_counter()
        index = VectorIndex(vectors, cfg.vector_db, cfg.index, cfg.ef_search, cfg.nprobe)
        bm25 = BM25Okapi([tokenize(c.search_text) or ["_"] for c in chunks])
        image_index = VectorIndex(image_vectors, "numpy", "flat") if image_vectors is not None else None
        built = (index, bm25, image_index, ms(start))
        with _lock:
            _indexes.put(ikey, built)
        cached = False
    else:
        cached = True
    index, bm25, image_index, index_ms = built
    steps.append(_step("Build index", index_ms, cached))
    return Bundle(chunks, vectors, index, bm25, image_rows, image_index, parsed, steps, spent)


# ------------------------------------------------------------------ retrieval
@dataclass
class Retrieved:
    order: list[int]  # chunk positions, best first (top K)
    scores: list[float]
    candidates: list[int]  # before the top-K cut, for Recall/MRR
    steps: list[dict]
    ann_recall: float | None = None
    rewrites: list[str] = field(default_factory=list)
    tokens: dict[str, int] = field(default_factory=lambda: {"input": 0, "output": 0})


def _add(tokens: dict, usage: dict) -> None:
    tokens["input"] += usage.get("input", 0)
    tokens["output"] += usage.get("output", 0)


def _mmr(pool: list[int], query: np.ndarray, vectors: np.ndarray, k: int) -> list[int]:
    """Maximal Marginal Relevance: each pick is relevant to the query but unlike the picks before it."""
    chosen: list[int] = []
    rest = list(pool)
    while rest and len(chosen) < k:
        def value(i: int) -> float:
            novelty = max((float(vectors[i] @ vectors[j]) for j in chosen), default=0.0)
            return MMR_LAMBDA * float(vectors[i] @ query) - (1 - MMR_LAMBDA) * novelty
        best = max(rest, key=value)
        chosen.append(best)
        rest.remove(best)
    return chosen


def retrieve(b: Bundle, question: str, cfg: MMConfig) -> Retrieved:
    tokens = {"input": 0, "output": 0}
    allowed = {c.id for c in b.chunks if c.contains(cfg.types)}
    if not allowed:
        raise PipelineError("No chunks of the selected types: allow more chunk types.")
    keep = lambda ids: [i for i in ids if i in allowed]  # noqa: E731
    depth = len(b.chunks)
    rewrites: list[str] = []

    start = time.perf_counter()
    query = embed_query(question, cfg.embedding)
    queries = [(question, query)]
    if cfg.retrieval == "multi_query":
        try:
            reply, usage = llm.cached_text(HELPER_MODEL, "You rewrite search queries.",
                                           f"Write 3 different search queries that would find the answer to this question in a business document. "
                                           f"Reply with a JSON list of 3 strings only.\n\nQuestion: {question}", 200)
            rewrites = [str(q) for q in llm.parse_json(reply)][:3]
        except (llm.ModelError, ValueError) as exc:
            raise PipelineError(f"Multi-query rewrite failed: {exc}") from exc
        _add(tokens, usage)
        queries += [(q, embed_query(q, cfg.embedding)) for q in rewrites]
    elif cfg.retrieval == "hyde":
        try:
            guess, usage = llm.cached_text(HELPER_MODEL, "You write short passages.",
                                           f"Write a 2-sentence passage from a business document that answers: {question}", 150)
        except llm.ModelError as exc:
            raise PipelineError(f"HyDE failed: {exc}") from exc
        _add(tokens, usage)
        rewrites = [guess]
        queries = [(question, embed_passages([guess], cfg.embedding)[0])]
    embed_ms = ms(start)

    start = time.perf_counter()
    rankings: list[list[int]] = []
    ann = []
    for text, vector in queries:
        if cfg.retrieval != "bm25":
            ids, _ = b.index.search(vector, depth)
            if cfg.index not in ("flat",):
                k = min(10, depth)
                ann.append(len(set(ids[:k]) & set(b.index.exact(vector, k))) / k)
            dense = keep(ids)
            if cfg.retrieval == "mmr":
                dense = _mmr(dense[: cfg.candidates * 3], vector, b.vectors, cfg.candidates) + [i for i in dense if i not in dense[: cfg.candidates * 3]]
            rankings.append(dense)
        if cfg.retrieval in ("bm25", "hybrid", "multi_query", "hyde"):
            scores = np.array(b.bm25.get_scores(tokenize(text)))
            rankings.append(keep([int(i) for i in np.argsort(-scores, kind="stable") if scores[i] > 0]))
    if b.image_index is not None:
        ids, _ = b.image_index.search(embed_clip_text(question), len(b.image_rows))
        rankings.append(keep([b.image_rows[i] for i in ids]))
    fused = rankings[0] if len(rankings) == 1 else list(reciprocal_rank_fusion([r for r in rankings if r]))
    candidates = fused[: max(cfg.candidates, EVAL_DEPTH)] if cfg.reranker == "none" else fused[: cfg.candidates]
    search_ms = ms(start)
    steps = [{"name": "Embed query", "ms": embed_ms, "cached": False}, {"name": "Search", "ms": search_ms, "cached": False}]

    # Scores shown on the page: cosine for a single vector ranking, otherwise rank-based (1.0 = first).
    scores = {i: 1 / (1 + r * 0.25) for r, i in enumerate(candidates)}
    if cfg.retrieval in ("vector", "mmr") and b.image_index is None:
        scores = {i: float(b.vectors[i] @ query) for i in candidates}

    start = time.perf_counter()
    if cfg.reranker in RERANKERS and candidates:
        model = _reranker(RERANKERS[cfg.reranker])
        texts = [b.chunks[i].search_text or f"Image on page {b.chunks[i].page}" for i in candidates]
        logits = [float(x) for x in model.rerank(question, texts)]
        scores = {i: 1 / (1 + math.exp(-s)) for i, s in zip(candidates, logits)}
        candidates = [i for _, i in sorted(zip(logits, candidates), key=lambda p: -p[0])]
    elif cfg.reranker == "llm" and candidates:
        listing = "\n".join(f"[{n}] {b.chunks[i].search_text[:400] or 'image'}" for n, i in enumerate(candidates))
        try:
            reply, usage = llm.chat(HELPER_MODEL, "You rank search results.",
                                    f"Question: {question}\n\nResults:\n{listing}\n\nReply with a JSON list of the result numbers, most useful first.", max_tokens=200)
            picked = [int(n) for n in llm.parse_json(reply) if 0 <= int(n) < len(candidates)]
        except (llm.ModelError, ValueError, TypeError) as exc:
            raise PipelineError(f"LLM reranker failed: {exc}") from exc
        _add(tokens, usage)
        order = list(dict.fromkeys(picked)) + [n for n in range(len(candidates)) if n not in picked]
        candidates = [candidates[n] for n in order]
        scores = {i: 1 - r / len(candidates) for r, i in enumerate(candidates)}
    if cfg.reranker != "none":
        steps.append({"name": "Rerank", "ms": ms(start), "cached": False})

    top = candidates[: cfg.top_k]
    return Retrieved(top, [scores[i] for i in top], candidates, steps,
                     ann_recall=round(sum(ann) / len(ann), 2) if ann else None, rewrites=rewrites, tokens=tokens)


_rerankers: dict = {}


def _reranker(model_id: str):
    from fastembed.rerank.cross_encoder import TextCrossEncoder

    with _lock:
        if model_id not in _rerankers:
            _rerankers[model_id] = TextCrossEncoder(model_id, cache_dir=str(get_settings().model_cache_dir))
        return _rerankers[model_id]


# ------------------------------------------------------------------ answer and judge
ANSWER_SYSTEM = (
    "You answer questions about one document using only the numbered context below, which may include pictures. "
    "Cite the context you use like [1]. Copy numbers exactly. If the context does not contain the answer, say "
    "that you cannot tell from the retrieved parts of the document. Answer in 1 to 3 sentences."
)
JUDGE_SYSTEM = "You check whether an answer is supported by its sources. Reply with JSON only."


def _context(b: Bundle, order: list[int], vision: bool) -> tuple[str, list[bytes]]:
    blocks, images, parents = [], [], set()
    for n, i in enumerate(order, start=1):
        c = b.chunks[i]
        text = c.text
        if c.parent:  # parent-child: send the whole section once
            text = c.parent if c.parent not in parents else "(same section as above)"
            parents.add(c.parent)
        if c.images and vision and len(images) < MAX_ANSWER_IMAGES:
            images.append(b.parsed.images[c.images[0]])
            text = f"{text}\n(picture {len(images)} is this image)".strip()
        elif not text:
            text = "(an image that this model cannot see)"
        blocks.append(f"[{n}] {c.kind}, page {c.page}, section '{c.heading}':\n{text}")
    return "\n\n".join(blocks), images


def norm(text: str) -> str:
    return re.sub(r"[,*]", "", text.lower())


def answer_key(doc_id: str, question: str) -> dict | None:
    q = " ".join(question.lower().split())
    return next((x for x in SAMPLES["questions"] if x["doc"] == doc_id and " ".join(x["q"].lower().split()) == q), None)


def is_correct(answer: str, key: dict) -> bool:
    text = norm(answer)
    return all(any(norm(alt) in text for alt in group) for group in key["answer"])


def evidence_rank(b: Bundle, ranked: list[int], key: dict) -> int | None:
    """1-based rank of the first retrieved chunk that holds the answer (right page, right kind)."""
    ev = key["evidence"]
    return next((r for r, i in enumerate(ranked, 1) if b.chunks[i].page == ev["page"] and b.chunks[i].contains(ev["kinds"])), None)


def cost_usd(tokens: dict) -> float:
    s = get_settings()
    return round((tokens["input"] * s.llm_price_input + tokens["output"] * s.llm_price_output) / 1_000_000, 6)


def run(doc_id: str, question: str, cfg: MMConfig) -> dict:
    if blocked := cfg.blocked():
        raise PipelineError("This setup uses options that cannot run here: " + "; ".join(blocked))
    b = build(doc_id, cfg)
    r = retrieve(b, question, cfg)
    tokens = dict(b.tokens)
    _add(tokens, r.tokens)
    vision = generators(get_settings())[cfg.generator][2]
    context, images = _context(b, r.order, vision)

    start = time.perf_counter()
    try:
        answer, usage = llm.chat(cfg.generator, ANSWER_SYSTEM, f"Context:\n{context}\n\nQuestion: {question}", images, max_tokens=500)
    except llm.ModelError as exc:
        raise PipelineError(f"Answer model: {exc}") from exc
    _add(tokens, usage)
    steps = [*b.steps, *r.steps, {"name": "Generate", "ms": ms(start), "cached": False}]

    start = time.perf_counter()
    faithfulness, claims = None, []
    judge_vision = generators(get_settings())[cfg.judge][2]
    try:
        reply, usage = llm.chat(
            cfg.judge, JUDGE_SYSTEM,
            f"Sources:\n{context}\n\nAnswer: {answer}\n\nList every factual claim in the answer and whether the sources support it. "
            'Reply as {"claims": [{"claim": "...", "supported": true}]}. A statement that the answer cannot be found is not a claim.',
            images if judge_vision else [], max_tokens=600)
        _add(tokens, usage)
        claims = llm.parse_json(reply).get("claims", [])
        faithfulness = round(sum(bool(c.get("supported")) for c in claims) / len(claims), 2) if claims else 1.0
    except (llm.ModelError, ValueError, AttributeError) as exc:
        claims = [{"claim": f"Judge failed: {exc}", "supported": False}]
    steps.append({"name": "Judge", "ms": ms(start), "cached": False})

    key = answer_key(doc_id, question)
    rank = evidence_rank(b, r.order, key) if key else None
    st = stats(b.chunks)
    notes = list(b.parsed.notes)
    if b.index.note:
        notes.append(b.index.note)
    if images:
        notes.append(f"{len(images)} retrieved image(s) were sent to the answer model as pictures.")
    elif any(b.chunks[i].images for i in r.order) and not vision:
        notes.append("Images were retrieved, but this answer model is text only: it saw their captions, not the pictures.")
    return {
        "answer": answer,
        "correct": is_correct(answer, key) if key else None,
        "evidence_rank": rank,
        "has_key": key is not None,
        "hits": [
            {"type": b.chunks[i].kind, "page": b.chunks[i].page + page_offset(doc_id), "heading": b.chunks[i].heading, "score": round(s, 3),
             "text": (b.chunks[i].text or "(image only: found by its CLIP vector)")[:700], "parser": b.chunks[i].parser,
             "image": b.chunks[i].images[0] if b.chunks[i].images else None}
            for i, s in zip(r.order, r.scores)
        ],
        "steps": steps,
        "tokens": tokens["input"] + tokens["output"],
        "usage": tokens,
        "cost": cost_usd(tokens),
        "faithfulness": faithfulness,
        "claims": claims,
        "rewrites": r.rewrites,
        "ann_recall": r.ann_recall,
        "index": {"chunks": st.count, "by_kind": st.by_kind, "avg_words": st.avg_words, "dim": int(b.vectors.shape[1])},
        "vision": {"calls": b.parsed.vision_calls, "cached": b.parsed.vision_cached},
        "notes": notes,
    }


# ------------------------------------------------------------------ leaderboard (retrieval only, no LLM cost)
LEADERBOARD_SETUPS = [
    ("Text only: PyMuPDF · fixed · vector", {"parsing": ["pymupdf"], "images": "ignore", "chunking": "fixed", "retrieval": "vector", "reranker": "none"}),
    ("+ pdfplumber tables · table chunks", {"parsing": ["pymupdf", "pdfplumber"], "images": "ignore", "chunking": "table", "retrieval": "vector", "reranker": "none"}),
    ("+ OCR for scans · hybrid search", {"parsing": ["pymupdf", "pdfplumber", "ocr"], "images": "ignore", "chunking": "table", "retrieval": "hybrid", "reranker": "none"}),
    ("+ vision captions for charts", {"parsing": ["pymupdf", "pdfplumber", "ocr"], "images": "caption", "chunking": "table", "retrieval": "hybrid", "reranker": "none"}),
    ("+ MiniLM reranker", {"parsing": ["pymupdf", "pdfplumber", "ocr"], "images": "caption", "chunking": "table", "retrieval": "hybrid", "reranker": "minilm"}),
    ("Same, FAISS IVF-PQ index, nprobe 1", {"parsing": ["pymupdf", "pdfplumber", "ocr"], "images": "caption", "chunking": "table", "retrieval": "vector", "reranker": "minilm", "vector_db": "faiss", "index": "ivf_pq", "nprobe": 1}),
]
_board: dict = {}


def _board_path() -> Path:
    return get_settings().data_dir / "mm_leaderboard.json"


def _board_version(top_k: int) -> str:
    """Changes when the setups, the test questions or the vision model change, so old results are not reused."""
    return llm.cache_key(json.dumps(LEADERBOARD_SETUPS), json.dumps(SAMPLES), get_settings().mm_vision_model, str(top_k))


def cached_leaderboard(top_k: int = 5) -> dict | None:
    with _lock:
        if _board.get("version") == _board_version(top_k):
            return _board
    path = _board_path()
    if path.exists():
        saved = json.loads(path.read_text(encoding="utf-8"))
        if saved.get("version") == _board_version(top_k):
            with _lock:
                _board.update(saved)
            return saved
    return None


def leaderboard(top_k: int = 5) -> dict:
    """Recall@K and MRR of fixed setups on all test questions. Retrieval only, so it costs no tokens.
    Takes about a minute the first time (OCR, captions from the cache, embeddings), then it is saved."""
    if saved := cached_leaderboard(top_k):
        return saved
    rows = []
    for label, overrides in LEADERBOARD_SETUPS:
        cfg = MMConfig(**{"top_k": top_k, **overrides})
        if blocked := cfg.blocked():
            rows.append({"setup": label, "skipped": "; ".join(blocked)})
            continue
        found, rr, times, chunks = [], [], [], 0
        for doc in SAMPLES["docs"]:
            b = build(doc["id"], cfg)
            chunks += len(b.chunks)
            for key in (q for q in SAMPLES["questions"] if q["doc"] == doc["id"]):
                start = time.perf_counter()
                r = retrieve(b, key["q"], cfg)
                times.append(ms(start))
                rank = evidence_rank(b, r.candidates[:EVAL_DEPTH], key)
                found.append(rank is not None and rank <= top_k)
                rr.append(1 / rank if rank else 0.0)
        rows.append({"setup": label, "config": cfg.model_dump(), "recall": round(sum(found) / len(found), 2),
                     "mrr": round(sum(rr) / len(rr), 2), "ms": round(sum(times) / len(times)), "chunks": chunks})
    result = {"version": _board_version(top_k), "rows": rows, "questions": len(SAMPLES["questions"]), "top_k": top_k,
              "computed_at": time.strftime("%Y-%m-%d %H:%M")}
    path = _board_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=1), encoding="utf-8")
    with _lock:
        _board.clear()
        _board.update(result)
    return result
