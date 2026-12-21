"""RAG query pipeline that streams every step to the UI as Server-Sent Events."""

import asyncio
import time
from collections.abc import AsyncIterator

from langchain_core.messages import HumanMessage, SystemMessage

from app.deps import get_store
from app.llm import LLMNotConfigured, get_llm
from app.rag.retriever import format_context, hybrid_search
from app.rag.store import Hit

SYSTEM_PROMPT = (
    "You are a helpful company assistant. Answer ONLY from the numbered context. "
    "Cite every fact with its source number like [1] or [2]. "
    "If the context does not contain the answer, reply exactly: "
    "\"I don't know based on the provided documents.\""
)


def build_messages(question: str, hits: list[Hit]) -> list:
    """The grounded prompt. Shared with app/eval, so we evaluate exactly what users get."""
    return [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=f"Context:\n{format_context(hits)}\n\nQuestion: {question}"),
    ]


async def rag_events(question: str, top_k: int = 4) -> AsyncIterator[dict]:
    started = time.perf_counter()
    store = get_store()
    if store.count() == 0:
        yield {"type": "error", "message": "No documents indexed yet. Load the sample documents or upload a file."}
        return

    # CPU-bound model calls run in a thread so the async server stays responsive.
    result = await asyncio.to_thread(hybrid_search, store, question, top_k)
    t = result.timings_ms

    yield {
        "type": "step",
        "step": "embed",
        "ms": t["embed"],
        "data": {"dimensions": len(result.query_vector), "preview": [round(v, 4) for v in result.query_vector[:8]]},
    }
    yield {"type": "step", "step": "vector", "ms": t["vector"], "data": [h.to_dict() for h in result.vector_hits]}
    yield {"type": "step", "step": "keyword", "ms": t["keyword"], "data": [h.to_dict() for h in result.keyword_hits]}
    yield {"type": "step", "step": "fusion", "ms": t["fusion"], "data": [h.to_dict() for h in result.fused_hits]}
    yield {
        "type": "step",
        "step": "rerank",
        "ms": t["rerank"],
        "data": {"applied": result.reranked, "hits": [h.to_dict() for h in result.final_hits]},
    }

    context = format_context(result.final_hits)
    messages = build_messages(question, result.final_hits)
    yield {"type": "step", "step": "prompt", "ms": 0, "data": {"approx_tokens": round(len(context.split()) / 0.75)}}

    try:
        llm = get_llm()
    except LLMNotConfigured as exc:
        yield {"type": "error", "message": str(exc)}
        return

    gen_start = time.perf_counter()
    usage: dict = {}
    async for chunk in llm.astream(messages):
        if chunk.content:
            yield {"type": "token", "text": chunk.content}
        if getattr(chunk, "usage_metadata", None):
            usage = chunk.usage_metadata

    yield {
        "type": "done",
        "generation_ms": round((time.perf_counter() - gen_start) * 1000),
        "total_ms": round((time.perf_counter() - started) * 1000),
        "usage": usage,
        "citations": [
            {"n": n, "source": h.source, "heading": h.heading} for n, h in enumerate(result.final_hits, start=1)
        ],
    }
