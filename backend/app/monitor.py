"""Simple monitoring: time, tokens, estimated cost and status of every request.

Interview points:
- A LangChain callback sees every LLM call, so the agents need no extra code.
- A context variable links each LLM call to the request that caused it, even with parallel users.
- Questions are not stored, because they can contain private information.
- Kept in memory for this demo. In production, send the same data to LangSmith, Langfuse or
  Azure Application Insights, and set alerts on errors, p95 time and daily cost.
"""

import math
import time
from collections import deque
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone

from langchain_core.callbacks import AsyncCallbackHandler


@dataclass
class LLMCall:
    model: str
    ms: int
    tokens_in: int = 0
    tokens_out: int = 0
    cost_usd: float = 0.0
    error: str = ""


@dataclass
class RequestRecord:
    route: str
    time: str
    status: str = "cancelled"  # replaced by ok | blocked | error, unless the user leaves early
    ms: int = 0
    calls: list[LLMCall] = field(default_factory=list)


HISTORY: deque[RequestRecord] = deque(maxlen=200)
_current: ContextVar[RequestRecord | None] = ContextVar("current_request", default=None)


@contextmanager
def record_request(route: str) -> Iterator[RequestRecord]:
    record = RequestRecord(route, datetime.now(timezone.utc).isoformat(timespec="seconds"))
    start = time.perf_counter()
    _current.set(record)
    try:
        yield record
    finally:
        record.ms = round((time.perf_counter() - start) * 1000)
        HISTORY.append(record)


class LLMMonitor(AsyncCallbackHandler):
    """Attached to each model in app/llm.py. Prices are in US dollars per million tokens."""

    def __init__(self, model: str, price_in: float, price_out: float):
        self.model, self.price_in, self.price_out = model, price_in, price_out
        self._started: dict = {}

    async def on_chat_model_start(self, serialized, messages, *, run_id, **kwargs) -> None:
        self._started[run_id] = time.perf_counter()

    def _add(self, run_id, **details) -> None:
        start = self._started.pop(run_id, None)
        if start is not None and (record := _current.get()):
            record.calls.append(LLMCall(self.model, round((time.perf_counter() - start) * 1000), **details))

    async def on_llm_end(self, response, *, run_id, **kwargs) -> None:
        usage = getattr(response.generations[0][0].message, "usage_metadata", None) or {}
        tokens_in, tokens_out = usage.get("input_tokens", 0), usage.get("output_tokens", 0)
        cost = (tokens_in * self.price_in + tokens_out * self.price_out) / 1_000_000
        self._add(run_id, tokens_in=tokens_in, tokens_out=tokens_out, cost_usd=cost)

    async def on_llm_error(self, error, *, run_id, **kwargs) -> None:
        self._add(run_id, error=type(error).__name__)


def percentile(values: list[int], p: float) -> int:
    """Nearest-rank percentile: p95 means 95% of requests were this fast or faster."""
    return sorted(values)[max(0, math.ceil(p / 100 * len(values)) - 1)] if values else 0


def report() -> dict:
    records = list(HISTORY)
    times = [r.ms for r in records if r.status == "ok"]
    calls = [c for r in records for c in r.calls]
    return {
        "summary": {
            "requests": len(records),
            "errors": sum(r.status == "error" for r in records),
            "blocked": sum(r.status == "blocked" for r in records),
            "p50_ms": percentile(times, 50),
            "p95_ms": percentile(times, 95),
            "tokens": sum(c.tokens_in + c.tokens_out for c in calls),
            "cost_usd": sum(c.cost_usd for c in calls),
        },
        "requests": [asdict(r) for r in reversed(records)],
    }
