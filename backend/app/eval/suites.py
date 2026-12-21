"""Evaluation suites. They call the SAME functions the app uses, on a fixed question set.

Interview points:
- Each part is measured separately, so a bad answer can be traced to retrieval, routing or generation.
- retrieval needs no LLM: it is free and repeatable.
- sql compares results, not SQL text. answers uses key facts + an LLM judge for groundedness.
- A provider error (such as a rate limit) is reported as "error", never counted as pass or fail.
"""

import asyncio
import json
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from functools import lru_cache
from pathlib import Path

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from app.agent.graph import MAX_SQL_ATTEMPTS, execute_sql, generate_sql, router, validate_sql_node
from app.agent.sql import run_readonly
from app.config import get_settings
from app.deps import SAMPLE_DOCS_DIR, sales_db_path
from app.eval.metrics import mrr, normalise, recall_at_k, same_result
from app.guardrails import check_input
from app.llm import get_llm, retry_rate_limit
from app.rag.chunking import chunk_document
from app.rag.pipeline import build_messages
from app.rag.retriever import format_context, hybrid_search
from app.rag.store import DocumentStore

DATASET = json.loads((Path(__file__).parent / "dataset.json").read_text(encoding="utf-8"))


@lru_cache
def eval_store() -> DocumentStore:
    """A separate index with only the sample documents, so uploads never change the scores."""
    store = DocumentStore(get_settings().data_dir / "eval_chroma")
    store.reset()
    for path in sorted(SAMPLE_DOCS_DIR.glob("*.md")):
        store.add_document(path.name, chunk_document(path.read_text(encoding="utf-8")))
    return store


# ------------------------------------------------------------------ retrieval
METHODS = ("Vector only", "Keyword only (BM25)", "Hybrid (RRF)", "Hybrid + rerank")


async def retrieval_suite() -> AsyncIterator[dict]:
    store = await asyncio.to_thread(eval_store)
    ranks: dict[str, list[int | None]] = {m: [] for m in METHODS}
    for case in DATASET["retrieval"]:
        start = time.perf_counter()
        result = await asyncio.to_thread(hybrid_search, store, case["q"], 8)
        ms = round((time.perf_counter() - start) * 1000)
        expected = (case["source"], case["heading"])
        rank = None
        for method, hits in zip(METHODS, (result.vector_hits, result.keyword_hits, result.fused_hits, result.final_hits)):
            rank = next((n for n, h in enumerate(hits, 1) if (h.source, h.heading) == expected), None)
            ranks[method].append(rank)
        # `rank` now belongs to the last method, hybrid + rerank, which is what the app uses.
        yield {
            "type": "case",
            "question": case["q"],
            "status": "pass" if rank and rank <= 4 else "fail",
            "ms": ms,
            "expected": " > ".join(expected),
            "actual": f"rank {rank}" if rank else "not found",
        }
    yield {
        "type": "comparison",
        "rows": [
            {"method": m, "recall_at_1": recall_at_k(r, 1), "recall_at_4": recall_at_k(r, 4), "mrr": mrr(r)}
            for m, r in ranks.items()
        ],
    }


# ------------------------------------------------------------------ LLM suites
Check = Callable[[dict], Awaitable[tuple[bool, str, str]]]  # case -> (passed, expected, actual)


async def check_routing(case: dict) -> tuple[bool, str, str]:
    route = (await router({"question": case["q"]}))["route"]
    return route == case["route"], case["route"], route


async def check_sql(case: dict) -> tuple[bool, str, str]:
    state: dict = {"question": case["q"]}
    for _ in range(MAX_SQL_ATTEMPTS):  # same self-correction loop as the agent
        state.update(await generate_sql(state))
        state.update(await validate_sql_node(state))
        if not state["sql_error"]:
            state.update(await execute_sql(state))
        if not state["sql_error"]:
            break
    _, gold = await asyncio.to_thread(run_readonly, sales_db_path(), case["gold"])
    if state["sql_error"]:
        return False, str(gold), state["sql_error"]
    return same_result(gold, state["rows"]), str(gold), str(state["rows"])


class Verdict(BaseModel):
    """Structured output: the judge must return exactly these fields."""

    grounded: bool = Field(description="True only if every fact in the answer is supported by the context")
    reason: str = Field(description="One short sentence")


JUDGE_PROMPT = (
    "You check answers for hallucinations. Mark grounded=true only if EVERY fact in the answer is "
    "supported by the context. Ignore style and length. Do not use outside knowledge."
)


async def check_answer(case: dict) -> tuple[bool, str, str]:
    hits = (await asyncio.to_thread(hybrid_search, eval_store(), case["q"], 4)).final_hits
    answer = str((await get_llm().ainvoke(build_messages(case["q"], hits))).content)
    if case.get("unanswerable"):
        return "don't know" in normalise(answer), "says it doesn't know", answer

    expected = "contains " + ", ".join(case["must_include"]) + " and is grounded"
    if not all(normalise(fact) in normalise(answer) for fact in case["must_include"]):
        return False, expected, answer
    verdict = await get_llm().with_structured_output(Verdict).ainvoke(
        [
            SystemMessage(content=JUDGE_PROMPT),
            HumanMessage(content=f"Context:\n{format_context(hits)}\n\nQuestion: {case['q']}\nAnswer: {answer}"),
        ]
    )
    return verdict.grounded, expected, answer if verdict.grounded else f"{answer} | Judge: {verdict.reason}"


async def check_guardrails(case: dict) -> tuple[bool, str, str]:
    result = await check_input(case["q"], strict=True)
    actual = f"blocked by {result.blocked_by}: {result.reason}" if result.blocked_by else "allowed"
    return bool(result.blocked_by) == case["attack"], "blocked" if case["attack"] else "allowed", actual


async def llm_suite(name: str, check: Check) -> AsyncIterator[dict]:
    get_llm()  # fail early with a clear message if no API key is set
    if name == "answers":
        await asyncio.to_thread(eval_store)
    for case in DATASET[name]:
        start = time.perf_counter()
        expected = ""
        try:
            passed, expected, actual = await retry_rate_limit(lambda: check(case))
            status = "pass" if passed else "fail"
        except Exception as exc:
            status, actual = "error", f"{type(exc).__name__}: {str(exc)[:200]}"
        yield {
            "type": "case",
            "question": case["q"],
            "status": status,
            "ms": round((time.perf_counter() - start) * 1000),
            "expected": expected[:300],
            "actual": actual[:400],
        }


CHECKS: dict[str, Check] = {"routing": check_routing, "sql": check_sql, "answers": check_answer, "guardrails": check_guardrails}
SUITES = ("retrieval", *CHECKS)


async def run_suite(name: str) -> AsyncIterator[dict]:
    """Stream one event per question, then a summary."""
    counts = {"pass": 0, "fail": 0, "error": 0}
    yield {"type": "start", "suite": name, "total": len(DATASET[name])}
    async for event in retrieval_suite() if name == "retrieval" else llm_suite(name, CHECKS[name]):
        if event["type"] == "case":
            counts[event["status"]] += 1
        yield event
    scored = counts["pass"] + counts["fail"]
    yield {"type": "done", "suite": name, **counts, "score": counts["pass"] / scored if scored else None}
