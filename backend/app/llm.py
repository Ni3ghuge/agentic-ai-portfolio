"""LLM factory with automatic provider fallback.

Interview point: the primary provider (e.g. Groq, very fast) is wrapped with
fallbacks (OpenAI / Azure OpenAI). If the primary call fails (outage, rate
limit, timeout) LangChain retries the same request on the next provider, so
the agent stays available.
"""

import asyncio
from collections.abc import Awaitable, Callable
from functools import lru_cache
from typing import TypeVar

from langchain_core.runnables import Runnable
from langchain_openai import AzureChatOpenAI, ChatOpenAI
from openai import RateLimitError

from app.config import Settings, get_settings
from app.monitor import LLMMonitor

GROQ_BASE_URL = "https://api.groq.com/openai/v1"
PROVIDERS = ("groq", "openai", "azure")
RATE_LIMIT_WAIT_S = 15
T = TypeVar("T")


class LLMNotConfigured(RuntimeError):
    """Raised when no LLM API key is set."""


def _is_configured(provider: str, s: Settings) -> bool:
    if provider == "groq":
        return bool(s.groq_api_key)
    if provider == "openai":
        return bool(s.openai_api_key)
    if provider == "azure":
        return bool(s.azure_openai_api_key and s.azure_openai_endpoint and s.azure_openai_deployment)
    return False


def _build(provider: str, s: Settings):
    # temperature=0 -> deterministic, best for SQL, routing and grounded answers.
    model = {"groq": s.groq_model, "openai": s.openai_model, "azure": s.azure_openai_deployment}[provider]
    common = {
        "temperature": 0,
        "timeout": 30,
        "max_retries": 3,  # short network drops should not reach the user
        "stream_usage": True,  # report tokens for streamed answers too
        "callbacks": [LLMMonitor(model, s.llm_price_input, s.llm_price_output)],
    }
    if provider == "groq":
        return ChatOpenAI(model=s.groq_model, api_key=s.groq_api_key, base_url=GROQ_BASE_URL, **common)
    if provider == "openai":
        return ChatOpenAI(model=s.openai_model, api_key=s.openai_api_key, **common)
    return AzureChatOpenAI(
        azure_endpoint=s.azure_openai_endpoint,
        api_key=s.azure_openai_api_key,
        azure_deployment=s.azure_openai_deployment,
        api_version=s.azure_openai_api_version,
        **common,
    )


def provider_order(s: Settings) -> list[str]:
    """Configured providers, preferred one first."""
    preferred = s.llm_provider if s.llm_provider in PROVIDERS else "groq"
    order = [preferred] + [p for p in PROVIDERS if p != preferred]
    return [p for p in order if _is_configured(p, s)]


@lru_cache
def get_llm() -> Runnable:
    s = get_settings()
    order = provider_order(s)
    if not order:
        raise LLMNotConfigured(
            "No LLM configured. Add GROQ_API_KEY (free at console.groq.com) or "
            "OPENAI_API_KEY / AZURE_OPENAI_* to backend/.env and restart."
        )
    primary, *fallbacks = [_build(p, s) for p in order]
    return primary.with_fallbacks(fallbacks) if fallbacks else primary


def llm_status() -> dict:
    s = get_settings()
    order = provider_order(s)
    return {"configured": bool(order), "primary": order[0] if order else None, "fallbacks": order[1:]}


async def retry_rate_limit(call: Callable[[], Awaitable[T]], retries: int = 1) -> T:
    """Free tiers allow few tokens per minute, so evaluations wait and try again."""
    for _ in range(retries):
        try:
            return await call()
        except RateLimitError:
            await asyncio.sleep(RATE_LIMIT_WAIT_S)
    return await call()
