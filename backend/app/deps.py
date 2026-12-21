"""Shared singletons (document store, database paths)."""

from functools import lru_cache
from pathlib import Path

from app.config import get_settings
from app.rag.store import DocumentStore

SAMPLE_DOCS_DIR = Path(__file__).parent / "data" / "sample_docs"


@lru_cache
def get_store() -> DocumentStore:
    return DocumentStore(get_settings().data_dir / "chroma")


def sales_db_path() -> Path:
    return get_settings().data_dir / "sales.db"
