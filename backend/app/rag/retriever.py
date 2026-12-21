"""Hybrid retrieval: vector search + BM25, merged with Reciprocal Rank Fusion, then reranked.

Interview points:
- RRF uses ranks, not raw scores, because cosine similarity (0..1) and BM25
  (0..20+) are on different scales and can't be added directly.
- score(doc) = sum over result lists of 1 / (k + rank), k = 60 by convention.
"""

import time
from dataclasses import dataclass, field

from app.rag.models import embed_query, rerank_scores
from app.rag.store import DocumentStore, Hit


def reciprocal_rank_fusion(rankings: list[list[str]], k: int = 60) -> dict[str, float]:
    fused: dict[str, float] = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            fused[doc_id] = fused.get(doc_id, 0.0) + 1.0 / (k + rank)
    return dict(sorted(fused.items(), key=lambda item: item[1], reverse=True))


@dataclass
class RetrievalResult:
    query_vector: list[float]
    vector_hits: list[Hit]
    keyword_hits: list[Hit]
    fused_hits: list[Hit]
    final_hits: list[Hit]
    reranked: bool
    timings_ms: dict[str, int] = field(default_factory=dict)


def _ms(start: float) -> int:
    return round((time.perf_counter() - start) * 1000)


def hybrid_search(store: DocumentStore, query: str, top_k: int = 4, candidates: int = 8) -> RetrievalResult:
    timings: dict[str, int] = {}

    t = time.perf_counter()
    query_vector = embed_query(query)
    timings["embed"] = _ms(t)

    t = time.perf_counter()
    vector_hits = store.vector_search(query_vector, candidates)
    timings["vector"] = _ms(t)

    t = time.perf_counter()
    keyword_hits = store.keyword_search(query, candidates)
    timings["keyword"] = _ms(t)

    t = time.perf_counter()
    by_id = {h.id: h for h in keyword_hits} | {h.id: h for h in vector_hits}
    fused = reciprocal_rank_fusion([[h.id for h in vector_hits], [h.id for h in keyword_hits]])
    fused_hits = [
        Hit(id=i, text=by_id[i].text, source=by_id[i].source, heading=by_id[i].heading, score=s)
        for i, s in fused.items()
    ][:candidates]
    timings["fusion"] = _ms(t)

    t = time.perf_counter()
    scores = rerank_scores(query, [h.text for h in fused_hits])
    if scores is not None:
        reranked = sorted(
            (Hit(id=h.id, text=h.text, source=h.source, heading=h.heading, score=s) for h, s in zip(fused_hits, scores)),
            key=lambda h: h.score,
            reverse=True,
        )
        final_hits = reranked[:top_k]
    else:
        final_hits = fused_hits[:top_k]
    timings["rerank"] = _ms(t)

    return RetrievalResult(
        query_vector=query_vector,
        vector_hits=vector_hits,
        keyword_hits=keyword_hits,
        fused_hits=fused_hits,
        final_hits=final_hits,
        reranked=scores is not None,
        timings_ms=timings,
    )


def format_context(hits: list[Hit]) -> str:
    return "\n\n".join(f"[{n}] ({h.source} > {h.heading})\n{h.text}" for n, h in enumerate(hits, start=1))
