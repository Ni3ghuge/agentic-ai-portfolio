"""Run one configuration on every lab question and measure it.

Interview points (the first four need no LLM, because each question has a known evidence sentence):
- recall_at_1:       is the first chunk useful?
- context_recall:    how much of the needed evidence is in the top K? (this is Recall@K)
- context_precision: are the useful chunks ranked above the useless ones?
- mrr:               how high is the first useful chunk?
- faithfulness:      share of claims in the ANSWER that the retrieved text supports. Needs an LLM judge.
  Low recall = fix retrieval. Good recall but low faithfulness = fix the prompt or the model.
"""

import asyncio
import statistics
import time
from collections.abc import AsyncIterator

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from app.lab.data import QUESTIONS
from app.lab.search import LabConfig, chunks_for, search, warm_up
from app.llm import get_llm, retry_rate_limit
from app.rag.pipeline import build_messages
from app.rag.retriever import format_context
from app.rag.store import Hit


def score_ranking(texts: list[str], evidence: list[str], top_k: int) -> dict:
    """`texts` are the retrieved chunks, best first. A chunk is useful if it holds a whole evidence sentence."""
    useful = [any(e in t for e in evidence) for t in texts]
    top = useful[:top_k]
    precisions = [sum(top[: i + 1]) / (i + 1) for i, ok in enumerate(top) if ok]
    first = next((i for i, ok in enumerate(useful, 1) if ok), None)
    return {
        "recall_at_1": float(bool(useful) and useful[0]),
        "context_recall": sum(any(e in t for t in texts[:top_k]) for e in evidence) / len(evidence),
        "context_precision": sum(precisions) / len(precisions) if precisions else 0.0,
        "mrr": 1 / first if first else 0.0,
    }


async def run_experiment(cfg: LabConfig) -> AsyncIterator[dict]:
    yield {"type": "start", "total": len(QUESTIONS)}
    await asyncio.to_thread(warm_up, cfg)
    chunks = chunks_for(cfg)
    results, times = [], []
    for item in QUESTIONS:
        start = time.perf_counter()
        found = await asyncio.to_thread(search, cfg, item["q"], item["source"] if cfg.filter_document else None)
        times.append((time.perf_counter() - start) * 1000)
        scores = score_ranking([chunks[i].text for i in found], item["evidence"], cfg.top_k)
        results.append(scores)
        yield {
            "type": "case",
            "id": item["id"],
            "question": item["q"],
            "evidence": item["evidence"],
            "recall": scores["context_recall"],
            "top": [{"source": chunks[i].source, "text": chunks[i].text} for i in found[: cfg.top_k]],
        }
    words = [len(c.text.split()) for c in chunks]
    yield {
        "type": "done",
        "metrics": {name: statistics.mean(r[name] for r in results) for name in results[0]},
        "ms": round(statistics.median(times)),
        "context_words": round(statistics.mean(words) * cfg.top_k),
        "chunk_count": len(chunks),
        "avg_words": round(statistics.mean(words)),
        "chunks": [{"source": c.source, "heading": c.heading, "text": c.text} for c in chunks],
    }


# ------------------------------------------------------------------ faithfulness (LLM)
class Claim(BaseModel):
    claim: str
    supported: bool = Field(description="True only if the context directly supports this claim")


class Claims(BaseModel):
    claims: list[Claim]


JUDGE_PROMPT = (
    "Split the answer into short factual claims, then check each claim against the context only. "
    "Do not use outside knowledge. Ignore citation numbers."
)


def answered(text: str) -> bool:
    return "know based on the provided documents" not in " ".join(text.split())


async def run_faithfulness(cfg: LabConfig) -> AsyncIterator[dict]:
    """Answer a small fixed sample of questions, then let an LLM judge check every claim."""
    get_llm()  # fail early with a clear message if no API key is set
    sample = [q for q in QUESTIONS if q.get("judge")]
    yield {"type": "start", "total": len(sample)}
    await asyncio.to_thread(warm_up, cfg)
    chunks = chunks_for(cfg)
    scores, tokens = [], []
    for item in sample:
        found = await asyncio.to_thread(search, cfg, item["q"], item["source"] if cfg.filter_document else None)
        hits = [Hit(str(i), chunks[i].text, chunks[i].source, chunks[i].heading, 0.0) for i in found[: cfg.top_k]]
        messages = build_messages(item["q"], hits)
        reply = await retry_rate_limit(lambda: get_llm().ainvoke(messages))
        tokens.append((reply.usage_metadata or {}).get("total_tokens", 0))
        claims: list[Claim] = []
        if answered(str(reply.content)):
            judge = [
                SystemMessage(content=JUDGE_PROMPT),
                HumanMessage(content=f"Context:\n{format_context(hits)}\n\nAnswer: {reply.content}"),
            ]
            claims = (await retry_rate_limit(lambda: get_llm().with_structured_output(Claims).ainvoke(judge))).claims
        score = sum(c.supported for c in claims) / len(claims) if claims else None  # None: it declined to answer
        if score is not None:
            scores.append(score)
        yield {
            "type": "answer",
            "question": item["q"],
            "answer": str(reply.content),
            "score": score,
            "claims": [c.model_dump() for c in claims],
        }
    yield {
        "type": "done",
        "faithfulness": statistics.mean(scores) if scores else None,
        "answered": len(scores),
        "total": len(sample),
        "tokens": round(statistics.mean(tokens)),
    }
