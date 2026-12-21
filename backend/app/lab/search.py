"""Configurable retrieval for the experiment lab.

Interview points:
- dense: one vector per chunk, compares meaning. keyword: BM25, compares exact words.
- multivector (ColBERT): one vector per TOKEN. Each query token finds its best match in the
  chunk (MaxSim). More precise than one vector, but needs far more storage.
- Vectors are compared exactly (a "flat" index). With millions of chunks you would use HNSW.
"""

from functools import lru_cache
from typing import Literal

import numpy as np
from fastembed import LateInteractionTextEmbedding, TextEmbedding
from pydantic import BaseModel, ConfigDict, Field, model_validator
from rank_bm25 import BM25Okapi

from app.config import get_settings
from app.lab.chunkers import LabChunk, chunk
from app.lab.data import DOCS, agentic_starts, query_variants
from app.rag.models import rerank_scores
from app.rag.retriever import reciprocal_rank_fusion
from app.rag.store import tokenize

EMBEDDING_MODELS = {"small": "BAAI/bge-small-en-v1.5", "base": "BAAI/bge-base-en-v1.5"}
COLBERT_MODEL = "answerdotai/answerai-colbert-small-v1"


class LabConfig(BaseModel):
    model_config = ConfigDict(frozen=True)  # hashable, so indexes can be cached

    chunking: Literal["fixed", "sentence", "recursive", "heading", "semantic", "agentic"] = "fixed"
    chunk_size: int = Field(default=120, ge=40, le=300)
    overlap: int = Field(default=20, ge=0, le=100)
    add_heading: bool = False
    embedding: Literal["small", "base"] = "small"
    query: Literal["original", "rewrite", "multi", "hyde"] = "original"
    retrieval: Literal["keyword", "dense", "hybrid", "multivector"] = "dense"
    fusion: Literal["rrf", "weighted"] = "rrf"
    dense_weight: float = Field(default=0.5, ge=0, le=1)
    filter_document: bool = False
    rerank: bool = False
    candidates: int = Field(default=10, ge=5, le=30)
    top_k: int = Field(default=4, ge=1, le=10)

    @model_validator(mode="after")
    def check(self):
        if self.overlap >= self.chunk_size:
            raise ValueError("Overlap must be smaller than chunk size")
        return self


# ------------------------------------------------------------------ models
@lru_cache
def _dense_model(name: str) -> TextEmbedding:
    return TextEmbedding(EMBEDDING_MODELS[name], cache_dir=str(get_settings().model_cache_dir))


@lru_cache
def _colbert() -> LateInteractionTextEmbedding:
    return LateInteractionTextEmbedding(COLBERT_MODEL, cache_dir=str(get_settings().model_cache_dir))


def _unit(vectors) -> np.ndarray:
    matrix = np.array(list(vectors))
    return matrix / np.linalg.norm(matrix, axis=-1, keepdims=True)


def embed_passages(texts: list[str], model: str = "small") -> np.ndarray:
    return _unit(_dense_model(model).passage_embed(texts))


# ------------------------------------------------------------------ indexes (cached between runs)
@lru_cache(maxsize=32)
def build_chunks(method: str, size: int, overlap: int) -> tuple[LabChunk, ...]:
    return tuple(
        c
        for source, doc in DOCS.items()
        for c in chunk(
            source, doc, method, size, overlap,
            embed=embed_passages,
            llm_starts=agentic_starts(source) if method == "agentic" else None,
        )
    )


def _texts(chunks: tuple[LabChunk, ...], add_heading: bool) -> list[str]:
    return [f"{c.heading}\n{c.text}" if add_heading else c.text for c in chunks]


@lru_cache(maxsize=32)
def _dense_index(chunks: tuple[LabChunk, ...], add_heading: bool, model: str) -> np.ndarray:
    return embed_passages(_texts(chunks, add_heading), model)


@lru_cache(maxsize=32)
def _keyword_index(chunks: tuple[LabChunk, ...], add_heading: bool) -> BM25Okapi:
    return BM25Okapi([tokenize(t) for t in _texts(chunks, add_heading)])


@lru_cache(maxsize=8)
def _token_index(chunks: tuple[LabChunk, ...], add_heading: bool) -> list[np.ndarray]:
    return list(_colbert().passage_embed(_texts(chunks, add_heading)))


def chunks_for(cfg: LabConfig) -> tuple[LabChunk, ...]:
    return build_chunks(cfg.chunking, cfg.chunk_size, cfg.overlap)


def warm_up(cfg: LabConfig) -> None:
    """Build indexes and load models first, so the reported time is search time only."""
    chunks = chunks_for(cfg)
    if cfg.retrieval in ("dense", "hybrid"):
        _dense_index(chunks, cfg.add_heading, cfg.embedding)
        next(iter(_dense_model(cfg.embedding).query_embed("warm up")))
    if cfg.retrieval in ("keyword", "hybrid"):
        _keyword_index(chunks, cfg.add_heading)
    if cfg.retrieval == "multivector":
        _token_index(chunks, cfg.add_heading)
        next(iter(_colbert().query_embed("warm up")))
    if cfg.rerank:
        rerank_scores("warm up", ["warm up"])


# ------------------------------------------------------------------ search
def _scale(scores: np.ndarray) -> np.ndarray:
    """Min-max scaling to 0..1, so cosine and BM25 scores can be added."""
    spread = scores.max() - scores.min()
    return (scores - scores.min()) / spread if spread else np.zeros_like(scores)


def _queries(question: str, mode: str) -> list[tuple[str, str]]:
    """(text for keyword search, text for vector search) pairs."""
    if mode == "original":
        return [(question, question)]
    variants = query_variants(question)
    if mode == "rewrite":
        return [(variants["rewrite"], variants["rewrite"])]
    if mode == "multi":
        return [(q, q) for q in (question, *variants["multi"])]
    return [(question, variants["hyde"])]  # HyDE: search with a made-up answer instead of the question


def search(cfg: LabConfig, question: str, source: str | None = None) -> list[int]:
    """Return chunk positions, best first. `source` limits the search to one document."""
    chunks = chunks_for(cfg)
    allowed = np.array([source is None or c.source == source for c in chunks])

    def ranked(scores: np.ndarray, minimum: float = -np.inf) -> list[int]:
        order = np.argsort(-scores, kind="stable")
        return [int(i) for i in order if allowed[i] and scores[i] > minimum][: cfg.candidates]

    rankings: list[list[int]] = []
    for keyword_text, vector_text in _queries(question, cfg.query):
        if cfg.retrieval == "multivector":
            query = next(iter(_colbert().query_embed(vector_text)))
            scores = np.array([(query @ tokens.T).max(axis=1).sum() for tokens in _token_index(chunks, cfg.add_heading)])
            rankings.append(ranked(scores))
            continue
        if cfg.retrieval != "dense":
            keyword = np.array(_keyword_index(chunks, cfg.add_heading).get_scores(tokenize(keyword_text)))
        if cfg.retrieval != "keyword":
            model = _dense_model(cfg.embedding)
            vector = model.passage_embed([vector_text]) if cfg.query == "hyde" else model.query_embed(vector_text)
            dense = _dense_index(chunks, cfg.add_heading, cfg.embedding) @ _unit(vector)[0]
        if cfg.retrieval == "keyword":
            rankings.append(ranked(keyword, minimum=0))
        elif cfg.retrieval == "dense":
            rankings.append(ranked(dense))
        elif cfg.fusion == "weighted":
            rankings.append(ranked(cfg.dense_weight * _scale(dense) + (1 - cfg.dense_weight) * _scale(keyword)))
        else:
            rankings += [ranked(dense), ranked(keyword, minimum=0)]

    result = rankings[0] if len(rankings) == 1 else list(reciprocal_rank_fusion(rankings))[: cfg.candidates]
    if cfg.rerank and result:
        texts = _texts(chunks, cfg.add_heading)
        scores = rerank_scores(question, [texts[i] for i in result])
        if scores is None:
            raise RuntimeError("The reranker is not available, so this experiment cannot run.")
        result = [i for _, i in sorted(zip(scores, result), key=lambda pair: -pair[0])]
    return result
