"""Lab documents, questions, and saved LLM outputs.

Agentic chunking and query rewriting need an LLM. Their outputs are created once by
`python -m app.lab.prepare` and saved in llm_cache.json, so experiments are repeatable,
fast and free. Interview point: change one thing at a time, and keep everything else fixed.
"""

import hashlib
import json
from functools import lru_cache
from pathlib import Path

LAB_DIR = Path(__file__).parent
CACHE_PATH = LAB_DIR / "llm_cache.json"

DOCS = {p.name: p.read_text(encoding="utf-8") for p in sorted((LAB_DIR / "corpus").glob("*.md"))}
QUESTIONS: list[dict] = json.loads((LAB_DIR / "questions.json").read_text(encoding="utf-8"))


class CacheOutdated(RuntimeError):
    pass


def digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:16]


@lru_cache
def _cache() -> dict:
    return json.loads(CACHE_PATH.read_text(encoding="utf-8")) if CACHE_PATH.exists() else {"chunks": {}, "queries": {}}


def _lookup(section: str, key: str) -> dict:
    entry = _cache()[section].get(digest(key))
    if entry is None:
        raise CacheOutdated("The documents or questions changed. Run: python -m app.lab.prepare")
    return entry


def agentic_starts(source: str) -> list[int]:
    return _lookup("chunks", DOCS[source])["starts"]


def query_variants(question: str) -> dict:
    """{"rewrite": str, "multi": [str, ...], "hyde": str}"""
    return _lookup("queries", question)
