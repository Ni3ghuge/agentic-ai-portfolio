"""Chat calls for the Multimodal RAG Lab, with images, through OpenAI-compatible APIs.

Interview points:
- Groq, OpenAI and Gemini all speak the OpenAI chat format, so one client works for all three;
  only the base URL, key and model name change.
- An image is sent as a base64 data URL inside the message. A vision model reads it like text.
- Vision outputs for documents (captions, page transcripts) never change for the same image, so they
  are cached by a hash of model + prompt + image. The sample documents ship with their cache, so
  the demo does not pay for them again.
"""

import base64
import hashlib
import io
import json
import re
import threading
from functools import lru_cache
from pathlib import Path

from openai import OpenAI
from PIL import Image

from app.config import get_settings
from app.multimodal.options import generators, provider_key

BASE_URLS = {
    "groq": "https://api.groq.com/openai/v1",
    "openai": None,
    "gemini": "https://generativelanguage.googleapis.com/v1beta/openai/",
}
SHIPPED_CACHE = Path(__file__).parent / "vision_cache.json"
MAX_IMAGE_SIDE = 1280  # bigger images cost more tokens and are not read better
REASONING_ROOM = 1024  # extra output tokens for a reasoning model's hidden thinking
THINK_RE = re.compile(r"<think>.*?</think>", re.S)
_lock = threading.Lock()


class ModelError(RuntimeError):
    """The model could not be called (no key, no credits, rate limit, outage)."""


@lru_cache
def _client(provider: str) -> OpenAI:
    key = provider_key(provider, get_settings())
    if not key:
        raise ModelError(f"No API key for {provider}.")
    return OpenAI(api_key=key, base_url=BASE_URLS[provider], timeout=60, max_retries=2)


def image_url(data: bytes) -> str:
    """PNG data URL, resized so the longest side is at most MAX_IMAGE_SIDE."""
    img = Image.open(io.BytesIO(data)).convert("RGB")
    img.thumbnail((MAX_IMAGE_SIDE, MAX_IMAGE_SIDE))
    buffer = io.BytesIO()
    img.save(buffer, "PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()


def chat(model_value: str, system: str, text: str, images: list[bytes] = (), max_tokens: int = 700) -> tuple[str, dict]:
    """Returns (reply, usage). `model_value` is a generator option, e.g. "groq-qwen"."""
    provider, model, vision = generators(get_settings())[model_value]
    content: list[dict] = [{"type": "text", "text": text}]
    if vision:
        content += [{"type": "image_url", "image_url": {"url": image_url(img)}} for img in images]
    extra = {}
    if "gpt-oss" in model:  # reasoning models spend tokens thinking first: keep it short and leave room
        extra = {"reasoning_effort": "low"}
        max_tokens += REASONING_ROOM
    try:
        reply = _client(provider).chat.completions.create(
            model=model,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": content}],
            temperature=0,
            max_tokens=max_tokens,
            **extra,
        )
    except ModelError:
        raise
    except Exception as exc:  # rate limit, no credits, model removed: show the reason on the page
        raise ModelError(f"{model} failed: {type(exc).__name__}: {str(exc)[:200]}") from exc
    usage = reply.usage
    tokens = {"input": usage.prompt_tokens if usage else 0, "output": usage.completion_tokens if usage else 0}
    text = THINK_RE.sub("", reply.choices[0].message.content or "").strip()
    if not text:
        raise ModelError(f"{model} returned an empty reply (finish reason: {reply.choices[0].finish_reason}).")
    return text, tokens


# ------------------------------------------------------------------ cache for document vision outputs
def _runtime_cache_path() -> Path:
    return get_settings().data_dir / "mm_vision_cache.json"


@lru_cache
def _cache() -> dict[str, str]:
    data: dict[str, str] = {}
    for path in (SHIPPED_CACHE, _runtime_cache_path()):
        if path.exists():
            data.update(json.loads(path.read_text(encoding="utf-8")))
    return data


def cache_key(*parts: str | bytes) -> str:
    h = hashlib.sha256()
    for part in parts:
        h.update(part if isinstance(part, bytes) else part.encode())
        h.update(b"\0")
    return h.hexdigest()[:24]


def cached_vision(model_value: str, prompt: str, image: bytes, max_tokens: int = 700) -> tuple[str, dict, bool]:
    """Describe an image once and remember it. Returns (text, usage, was_cached)."""
    _, model, _ = generators(get_settings())[model_value]
    key = cache_key(model, prompt, image)
    if key in _cache():
        return _cache()[key], {"input": 0, "output": 0}, True
    text, usage = chat(model_value, "You read documents for a search index. Be exact with numbers and labels.", prompt, [image], max_tokens)
    with _lock:
        _cache()[key] = text
        path = _runtime_cache_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        saved = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        saved[key] = text
        path.write_text(json.dumps(saved, indent=1, ensure_ascii=False), encoding="utf-8")
    return text, usage, False


def cached_text(model_value: str, system: str, prompt: str, max_tokens: int = 400) -> tuple[str, dict]:
    """Same idea for text prompts whose answer does not change (query rewrites, document summaries)."""
    _, model, _ = generators(get_settings())[model_value]
    key = cache_key("text", model, system, prompt)
    if key in _cache():
        return _cache()[key], {"input": 0, "output": 0}
    text, usage = chat(model_value, system, prompt, max_tokens=max_tokens)
    with _lock:
        _cache()[key] = text
    return text, usage


def parse_json(text: str):
    """Models sometimes wrap JSON in ``` fences or add a sentence; take the first JSON value."""
    match = re.search(r"[\[{].*[\]}]", text, re.S)
    if not match:
        raise ValueError(f"No JSON in the reply: {text[:120]}")
    return json.loads(match.group(0))
