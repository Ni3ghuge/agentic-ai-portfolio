"""Every choice in the Multimodal RAG Lab, what it maps to on the server, and whether it can run here.

The frontend lists the same values (frontend/src/lib/multimodal.ts). Options that are planned but not
connected yet (most cloud services) are reported as unavailable with a reason, so the page can grey
them out instead of failing at run time.
"""

from pydantic import BaseModel, Field, field_validator, model_validator

from app.config import Settings, get_settings

NOT_CONNECTED = "Not connected yet: planned for the cloud phase (Azure / AWS keys)."
HEAVY = "Large model (0.5-1 GB RAM): off on the 2 GB demo server. Set MM_ALLOW_HEAVY=true to try it locally."

PARSING = {"pymupdf", "pdfplumber", "ocr", "vision_page", "azure_docintel", "textract"}
IMAGES = {"caption", "ocr", "clip", "ignore"}
CHUNKING = {"fixed", "fixed_overlap", "recursive", "sentence", "page", "heading", "semantic", "table", "parent_child"}

# value -> fastembed model id
TEXT_EMBEDDINGS = {
    "bge-small": "BAAI/bge-small-en-v1.5",
    "bge-base": "BAAI/bge-base-en-v1.5",
    "minilm": "sentence-transformers/all-MiniLM-L6-v2",
    "nomic": "nomic-ai/nomic-embed-text-v1.5",
    "multi-minilm": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
}
CLOUD_EMBEDDINGS = {"openai-3-small", "gemini", "azure-3-small", "titan-text-v2", "cohere-bedrock"}
CLIP_VISION, CLIP_TEXT = "Qdrant/clip-ViT-B-32-vision", "Qdrant/clip-ViT-B-32-text"
IMAGE_EMBEDDINGS = {"none", "clip-b32", "titan-mm", "azure-vision"}

LOCAL_DBS = {"numpy", "faiss", "chroma"}
VECTOR_DBS = LOCAL_DBS | {"scann", "qdrant", "lancedb", "pinecone", "weaviate", "azure-search", "cosmos", "opensearch", "bedrock-kb"}
# Which index types each database supports; the first one is its default. Same table as the frontend.
INDEX_SUPPORT = {
    "numpy": ["flat"],
    "faiss": ["flat", "hnsw", "ivf", "ivf_pq"],
    "scann": ["scann"],
    "chroma": ["hnsw"],
    "qdrant": ["hnsw", "flat"],
    "lancedb": ["flat", "ivf_pq", "hnsw"],
    "pinecone": ["managed"],
    "weaviate": ["hnsw", "flat"],
    "azure-search": ["hnsw", "flat"],
    "cosmos": ["diskann", "flat"],
    "opensearch": ["hnsw"],
    "bedrock-kb": ["managed"],
}

RETRIEVAL = {"vector", "bm25", "hybrid", "mmr", "multi_query", "hyde"}
LLM_RETRIEVAL = {"multi_query", "hyde"}

# value -> fastembed cross-encoder id
RERANKERS = {
    "minilm": "Xenova/ms-marco-MiniLM-L-6-v2",
    "bge-reranker": "BAAI/bge-reranker-base",
    "jina-tiny": "jinaai/jina-reranker-v1-tiny-en",
}
OTHER_RERANKERS = {"none", "llm", "cohere", "azure-semantic", "bedrock-rerank"}

# value -> (provider, model, can it see images?)
def generators(s: Settings) -> dict[str, tuple[str, str, bool]]:
    return {
        "groq-qwen": ("groq", s.mm_vision_model, True),
        "groq-oss": ("groq", "openai/gpt-oss-120b", False),
        "groq-oss-20b": ("groq", "openai/gpt-oss-20b", False),
        "gpt-4o-mini": ("openai", "gpt-4o-mini", True),
        "gpt-4.1-mini": ("openai", "gpt-4.1-mini", True),
        "gemini-flash": ("gemini", s.gemini_model, True),
    }


CLOUD_GENERATORS = {"foundry-gpt-4o", "foundry-gpt-4.1-mini", "foundry-phi-4-mm", "foundry-llama-4", "bedrock-claude", "bedrock-nova", "bedrock-llama-4"}
HEAVY_VALUES = {"nomic", "multi-minilm", "clip-b32", "bge-reranker"}
TYPES = {"text", "table", "image"}


def provider_key(provider: str, s: Settings) -> str:
    return {"groq": s.groq_api_key, "openai": s.openai_api_key, "gemini": s.gemini_api_key}.get(provider, "")


def _ocr_installed() -> bool:
    try:
        import rapidocr_onnxruntime  # noqa: F401
    except ImportError:
        return False
    return True


def unavailable(s: Settings | None = None) -> dict[str, dict[str, str]]:
    """Setting -> {value: reason} for every value that cannot run on this server right now."""
    s = s or get_settings()
    gens = generators(s)
    key_names = {"groq": "GROQ_API_KEY", "openai": "OPENAI_API_KEY", "gemini": "GEMINI_API_KEY"}
    no_vision = "" if s.groq_api_key else "Needs GROQ_API_KEY for the vision model."
    no_llm = "" if s.groq_api_key else "Needs GROQ_API_KEY."
    out: dict[str, dict[str, str]] = {k: {} for k in ("parsing", "images", "embedding", "image_embedding", "vector_db", "retrieval", "reranker", "generator", "judge")}

    for v in ("azure_docintel", "textract"):
        out["parsing"][v] = NOT_CONNECTED
    if not _ocr_installed():
        out["parsing"]["ocr"] = out["images"]["ocr"] = "RapidOCR is not installed on this server."
    if no_vision:
        out["parsing"]["vision_page"] = out["images"]["caption"] = no_vision
    for v in CLOUD_EMBEDDINGS:
        out["embedding"][v] = NOT_CONNECTED
    for v in ("titan-mm", "azure-vision"):
        out["image_embedding"][v] = NOT_CONNECTED
    for v in VECTOR_DBS - LOCAL_DBS:
        out["vector_db"][v] = NOT_CONNECTED
    if no_llm:
        for v in LLM_RETRIEVAL:
            out["retrieval"][v] = no_llm
        out["reranker"]["llm"] = no_llm
    for v in ("cohere", "azure-semantic", "bedrock-rerank"):
        out["reranker"][v] = NOT_CONNECTED
    for value, (provider, _, _) in gens.items():
        if not provider_key(provider, s):
            out["generator"][value] = out["judge"][value] = f"Needs {key_names[provider]} in backend/.env."
    for v in CLOUD_GENERATORS:
        out["generator"][v] = out["judge"][v] = NOT_CONNECTED
    if not s.mm_allow_heavy:
        for setting, value in (("embedding", "nomic"), ("embedding", "multi-minilm"), ("images", "clip"), ("image_embedding", "clip-b32"), ("reranker", "bge-reranker")):
            out[setting][value] = HEAVY
    return out


class MMConfig(BaseModel):
    """One pipeline setup. Field names match the frontend's MMConfig."""

    parsing: list[str] = Field(default=["pymupdf", "pdfplumber"], min_length=1)
    images: str = "caption"
    chunking: str = "recursive"
    chunk_size: int = Field(default=200, ge=50, le=600)
    overlap: int = Field(default=30, ge=0, le=150)
    contextual: bool = False
    embedding: str = "bge-small"
    image_embedding: str = "none"
    vector_db: str = "faiss"
    index: str = "flat"
    ef_search: int = Field(default=64, ge=16, le=256)
    nprobe: int = Field(default=8, ge=1, le=64)
    retrieval: str = "hybrid"
    reranker: str = "minilm"
    candidates: int = Field(default=20, ge=5, le=50)
    top_k: int = Field(default=5, ge=1, le=10)
    generator: str = "groq-qwen"
    judge: str = "groq-oss"
    types: list[str] = Field(default=["text", "table", "image"], min_length=1)

    @field_validator("parsing")
    @classmethod
    def _parsing(cls, v: list[str]) -> list[str]:
        if bad := set(v) - PARSING:
            raise ValueError(f"Unknown parser: {', '.join(sorted(bad))}")
        return sorted(set(v))

    @field_validator("types")
    @classmethod
    def _types(cls, v: list[str]) -> list[str]:
        if bad := set(v) - TYPES:
            raise ValueError(f"Unknown chunk type: {', '.join(sorted(bad))}")
        return sorted(set(v))

    @model_validator(mode="after")
    def _check(self):
        s = get_settings()
        known = {
            "images": IMAGES, "chunking": CHUNKING, "embedding": set(TEXT_EMBEDDINGS) | CLOUD_EMBEDDINGS,
            "image_embedding": IMAGE_EMBEDDINGS, "vector_db": VECTOR_DBS, "retrieval": RETRIEVAL,
            "reranker": set(RERANKERS) | OTHER_RERANKERS, "generator": set(generators(s)) | CLOUD_GENERATORS,
            "judge": set(generators(s)) | CLOUD_GENERATORS,
        }
        for name, values in known.items():
            if getattr(self, name) not in values:
                raise ValueError(f"Unknown {name}: {getattr(self, name)}")
        if self.index not in INDEX_SUPPORT[self.vector_db]:
            raise ValueError(f"{self.vector_db} does not support the {self.index} index. Use: {', '.join(INDEX_SUPPORT[self.vector_db])}")
        if self.overlap >= self.chunk_size:
            raise ValueError("Overlap must be smaller than the chunk size")
        return self

    def blocked(self) -> list[str]:
        """Reasons this setup cannot run here (unavailable options it uses)."""
        off = unavailable()
        picked = {
            "images": [self.images], "embedding": [self.embedding], "image_embedding": [self.image_embedding],
            "vector_db": [self.vector_db], "retrieval": [self.retrieval], "reranker": [self.reranker],
            "generator": [self.generator], "judge": [self.judge], "parsing": self.parsing,
        }
        return [f"{name} '{v}': {off[name][v]}" for name, values in picked.items() for v in values if v in off[name]]
