"""Document store: ChromaDB for vectors + an in-memory BM25 index for keywords.

Interview points:
- Chroma stores each chunk's embedding (float32 array, 384 dims for bge-small),
  its text, and metadata (source file, heading) used for citations and filtering.
- The collection uses cosine distance with an HNSW index (approximate nearest
  neighbour search, so we don't compare the query with every vector).
- BM25 catches exact terms (codes like SOP-4521) that embeddings blur.
"""

import re
import threading
from dataclasses import asdict, dataclass
from pathlib import Path

import chromadb
from chromadb.config import Settings as ChromaSettings
from rank_bm25 import BM25Okapi

from app.rag.chunking import Chunk
from app.rag.models import embed_documents

COLLECTION = "documents"
TOKEN_RE = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


@dataclass
class Hit:
    id: str
    text: str
    source: str
    heading: str
    score: float

    def to_dict(self) -> dict:
        data = asdict(self)
        data["score"] = round(self.score, 4)
        return data


class DocumentStore:
    def __init__(self, path: Path):
        self._client = chromadb.PersistentClient(
            path=str(path), settings=ChromaSettings(anonymized_telemetry=False)
        )
        self._lock = threading.Lock()
        self._collection = self._open_collection()
        self._refresh_keyword_index()

    def _open_collection(self):
        return self._client.get_or_create_collection(COLLECTION, metadata={"hnsw:space": "cosine"})

    def _refresh_keyword_index(self) -> None:
        data = self._collection.get(include=["documents", "metadatas"])
        self._ids: list[str] = data["ids"]
        self._docs: list[str] = data["documents"] or []
        self._metas: list[dict] = data["metadatas"] or []
        self._bm25 = BM25Okapi([tokenize(d) for d in self._docs]) if self._docs else None

    # ---------- writes ----------
    def add_document(self, source: str, chunks: list[Chunk]) -> int:
        if not chunks:
            return 0
        # Prefixing the heading gives each chunk context ("contextual chunk header").
        embeddings = embed_documents([f"{c.heading}\n{c.text}" for c in chunks])
        with self._lock:
            self._collection.delete(where={"source": source})  # re-upload replaces old version
            self._collection.add(
                ids=[f"{source}::{c.index}" for c in chunks],
                embeddings=embeddings,
                documents=[c.text for c in chunks],
                metadatas=[{"source": source, "heading": c.heading, "chunk": c.index} for c in chunks],
            )
            self._refresh_keyword_index()
        return len(chunks)

    def reset(self) -> None:
        with self._lock:
            self._client.delete_collection(COLLECTION)
            self._collection = self._open_collection()
            self._refresh_keyword_index()

    # ---------- reads ----------
    def count(self) -> int:
        return len(self._ids)

    def sources(self) -> list[dict]:
        counts: dict[str, int] = {}
        for meta in self._metas:
            counts[meta["source"]] = counts.get(meta["source"], 0) + 1
        return [{"source": s, "chunks": n} for s, n in sorted(counts.items())]

    def vector_search(self, query_vector: list[float], k: int) -> list[Hit]:
        n = min(k, self.count())
        if n == 0:
            return []
        res = self._collection.query(
            query_embeddings=[query_vector],
            n_results=n,
            include=["documents", "metadatas", "distances"],
        )
        return [
            Hit(id=i, text=d, source=m["source"], heading=m["heading"], score=1 - dist)  # cosine similarity
            for i, d, m, dist in zip(res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0])
        ]

    def keyword_search(self, query: str, k: int) -> list[Hit]:
        if self._bm25 is None:
            return []
        scores = self._bm25.get_scores(tokenize(query))
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
        return [
            Hit(
                id=self._ids[i],
                text=self._docs[i],
                source=self._metas[i]["source"],
                heading=self._metas[i]["heading"],
                score=float(scores[i]),
            )
            for i in ranked
            if scores[i] > 0
        ]
