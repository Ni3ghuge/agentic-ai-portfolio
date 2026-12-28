"""Embedding models and vector indexes for the Multimodal RAG Lab.

Interview points:
- All vectors are normalised, so the dot product is the cosine similarity.
- Flat: compare the query with every vector. Exact (100% recall), cost grows with the number of chunks.
- HNSW: a layered graph of neighbours; the search walks it. efSearch = neighbours checked per query:
  higher = better recall, slower. Default index in most vector databases.
- IVF: k-means clusters (nlist ~ sqrt(N)); only the nprobe nearest clusters are searched. Needs training.
- IVF-PQ: IVF plus product quantization: each vector is cut into m pieces and each piece is stored as
  one byte (a code book id). Much less memory, slightly lower recall.
- "ANN recall" on the page compares the index's top results with exact search on the same vectors,
  so you can see what an approximate index loses.
- CLIP puts images and text in one vector space, so a text question can find a picture directly.
"""

import io
import math
import uuid
from functools import lru_cache

import numpy as np
from PIL import Image

from app.config import get_settings
from app.multimodal.options import CLIP_TEXT, CLIP_VISION, TEXT_EMBEDDINGS

HNSW_M = 32  # links per node in the graph
HNSW_EF_CONSTRUCTION = 64


def _unit(vectors) -> np.ndarray:
    matrix = np.array(list(vectors), dtype="float32")
    if matrix.size == 0:
        return matrix.reshape(0, 0)
    return matrix / np.maximum(np.linalg.norm(matrix, axis=-1, keepdims=True), 1e-12)


# ------------------------------------------------------------------ embedding models
@lru_cache
def _text_model(model_id: str):
    from fastembed import TextEmbedding

    return TextEmbedding(model_id, cache_dir=str(get_settings().model_cache_dir))


def embed_passages(texts: list[str], embedding: str) -> np.ndarray:
    return _unit(_text_model(TEXT_EMBEDDINGS[embedding]).passage_embed(texts))


def embed_query(text: str, embedding: str) -> np.ndarray:
    return _unit(_text_model(TEXT_EMBEDDINGS[embedding]).query_embed(text))[0]


@lru_cache
def _clip_image_model():
    from fastembed import ImageEmbedding

    return ImageEmbedding(CLIP_VISION, cache_dir=str(get_settings().model_cache_dir))


def embed_images(images: list[bytes]) -> np.ndarray:
    pictures = [Image.open(io.BytesIO(b)).convert("RGB") for b in images]
    return _unit(_clip_image_model().embed(pictures))


def embed_clip_text(text: str) -> np.ndarray:
    return _unit(_text_model(CLIP_TEXT).embed([text]))[0]


# ------------------------------------------------------------------ indexes
class VectorIndex:
    """Same interface for every backend: build once, then search(query, k) -> (positions, scores)."""

    def __init__(self, vectors: np.ndarray, db: str, kind: str, ef_search: int = 64, nprobe: int = 8):
        self.vectors, self.db, self.kind = vectors, db, kind
        self.ef_search, self.nprobe = ef_search, nprobe
        self.note = ""
        n, dim = vectors.shape if vectors.size else (0, 0)
        self.size = n
        if n == 0:
            return
        if db == "numpy":
            return
        if db == "chroma":
            import chromadb

            self._col = chromadb.EphemeralClient().create_collection(
                f"mm-{uuid.uuid4().hex[:12]}",
                configuration={"hnsw": {"space": "ip", "ef_search": ef_search, "ef_construction": HNSW_EF_CONSTRUCTION}},
                embedding_function=None,
            )
            self._col.add(ids=[str(i) for i in range(n)], embeddings=vectors.tolist())
            return
        import faiss

        metric = faiss.METRIC_INNER_PRODUCT
        if kind == "flat":
            index = faiss.IndexFlatIP(dim)
        elif kind == "hnsw":
            index = faiss.IndexHNSWFlat(dim, HNSW_M, metric)
            index.hnsw.efConstruction = HNSW_EF_CONSTRUCTION
            index.hnsw.efSearch = ef_search
        else:
            nlist = max(1, int(math.sqrt(n)))
            quantizer = faiss.IndexFlatIP(dim)
            if kind == "ivf":
                index = faiss.IndexIVFFlat(quantizer, dim, nlist, metric)
            else:  # ivf_pq: m pieces per vector, 2^bits code words per piece (fewer bits on small data)
                m = next(m for m in (48, 32, 24, 16, 12, 8, 6, 4, 2, 1) if dim % m == 0)
                bits = max(1, min(8, int(math.log2(max(n, 2))) - 1))
                index = faiss.IndexIVFPQ(quantizer, dim, nlist, m, bits, metric)
                self.note = f"IVF-PQ: {nlist} clusters, {m} pieces of {bits} bits = {m * bits // 8 or 1} bytes per vector instead of {dim * 4}."
            index.train(vectors)
            index.nprobe = min(nprobe, nlist)
            if kind == "ivf":
                self.note = f"IVF: {nlist} clusters, searching {index.nprobe} of them per query."
        index.add(vectors)
        self._faiss = index

    def search(self, query: np.ndarray, k: int) -> tuple[list[int], list[float]]:
        k = min(k, self.size)
        if k == 0:
            return [], []
        if self.db == "numpy":
            scores = self.vectors @ query
            order = np.argsort(-scores, kind="stable")[:k]
            return [int(i) for i in order], [float(scores[i]) for i in order]
        if self.db == "chroma":
            result = self._col.query(query_embeddings=[query.tolist()], n_results=k)
            return [int(i) for i in result["ids"][0]], [1.0 - float(d) for d in result["distances"][0]]
        scores, ids = self._faiss.search(query.reshape(1, -1).astype("float32"), k)
        pairs = [(int(i), float(s)) for i, s in zip(ids[0], scores[0]) if i >= 0]
        return [i for i, _ in pairs], [s for _, s in pairs]

    def exact(self, query: np.ndarray, k: int) -> list[int]:
        scores = self.vectors @ query
        return [int(i) for i in np.argsort(-scores, kind="stable")[: min(k, self.size)]]
