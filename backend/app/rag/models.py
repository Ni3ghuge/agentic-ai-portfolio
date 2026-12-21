"""Embedding and reranking models (local ONNX models via fastembed).

Interview points:
- Documents and queries MUST be embedded by the same model (same vector space).
- bge models are asymmetric: query_embed() adds a query instruction, passage_embed()
  does not. Same model, trained as a pair, so the vectors are comparable.
- The reranker is a cross-encoder: it reads query + chunk together, which is more
  accurate than comparing two separate vectors, but slower, so we only rerank the top hits.
"""

import logging
from functools import lru_cache

from fastembed import TextEmbedding

from app.config import get_settings

log = logging.getLogger(__name__)


@lru_cache
def get_embedder() -> TextEmbedding:
    s = get_settings()
    return TextEmbedding(model_name=s.embedding_model, cache_dir=str(s.model_cache_dir))


def embed_documents(texts: list[str]) -> list[list[float]]:
    return [vector.tolist() for vector in get_embedder().passage_embed(texts)]


def embed_query(text: str) -> list[float]:
    return next(iter(get_embedder().query_embed(text))).tolist()


@lru_cache
def _get_reranker():
    from fastembed.rerank.cross_encoder import TextCrossEncoder

    s = get_settings()
    return TextCrossEncoder(model_name=s.reranker_model, cache_dir=str(s.model_cache_dir))


def rerank_scores(query: str, documents: list[str]) -> list[float] | None:
    """Relevance score per document, or None if reranking is disabled/unavailable."""
    if not get_settings().enable_reranker or not documents:
        return None
    try:
        return [float(score) for score in _get_reranker().rerank(query, documents)]
    except Exception:  # keep the pipeline working without the reranker
        log.exception("Reranker failed; falling back to fused ranking")
        return None
