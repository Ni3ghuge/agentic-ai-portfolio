"""FastAPI entry point: REST + Server-Sent Events (SSE) streaming endpoints."""

import asyncio
import json
import logging
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from langgraph.types import Command
from pydantic import BaseModel, Field

from app.agent.graph import agent_graph
from app.agent.seed import create_sales_db
from app.agent.sql import SCHEMA
from app.agent.tool_agent import TOOLS, tool_agent_events
from app.config import get_settings
from app.deps import SAMPLE_DOCS_DIR, get_store, sales_db_path
from app.eval.suites import run_suite
from app.llm import LLMNotConfigured, llm_status
from app.rag.chunking import chunk_document
from app.rag.loaders import UnsupportedFile, load_text
from app.rag.pipeline import rag_events

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("api")

MAX_UPLOAD_BYTES = 10 * 1024 * 1024


def load_sample_documents(chunk_size: int = 120, overlap: int = 20) -> list[dict]:
    store = get_store()
    loaded = []
    for path in sorted(SAMPLE_DOCS_DIR.glob("*.md")):
        chunks = chunk_document(path.read_text(encoding="utf-8"), chunk_size, overlap)
        loaded.append({"source": path.name, "chunks": store.add_document(path.name, chunks)})
    return loaded


@asynccontextmanager
async def lifespan(_: FastAPI):
    settings = get_settings()
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    create_sales_db(sales_db_path())
    store = await asyncio.to_thread(get_store)
    if store.count() == 0:  # containers start empty: index the demo documents
        await asyncio.to_thread(load_sample_documents)
    log.info("Ready: %s chunks indexed, LLM %s", store.count(), llm_status())
    yield


app = FastAPI(title="Agentic AI Portfolio API", version="1.0.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in get_settings().cors_origins.split(",") if o.strip()],
    allow_methods=["*"],
    allow_headers=["*"],
)


def sse(event: dict) -> str:
    return f"data: {json.dumps(event, default=str)}\n\n"


def sse_response(events: AsyncIterator[dict]) -> StreamingResponse:
    async def body():
        try:
            async for event in events:
                yield sse(event)
        except LLMNotConfigured as exc:
            yield sse({"type": "error", "message": str(exc)})
        except Exception as exc:  # surface errors to the UI instead of a dropped stream
            log.exception("Stream failed")
            yield sse({"type": "error", "message": f"{type(exc).__name__}: {exc}"})

    return StreamingResponse(
        body(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# ---------------------------------------------------------------- health
@app.get("/health")
def health() -> dict:
    return {"status": "ok", "llm": llm_status(), "chunks_indexed": get_store().count()}


# ---------------------------------------------------------------- RAG
class QueryRequest(BaseModel):
    question: str = Field(min_length=2, max_length=1000)
    top_k: int = Field(default=4, ge=1, le=8)


@app.get("/rag/documents")
def list_documents() -> dict:
    store = get_store()
    return {"documents": store.sources(), "total_chunks": store.count()}


@app.post("/rag/upload")
async def upload_document(
    file: UploadFile = File(...),
    chunk_size: int = Form(120, ge=20, le=1000),
    overlap: int = Form(20, ge=0, le=500),
) -> dict:
    if overlap >= chunk_size:
        raise HTTPException(400, "Overlap must be smaller than chunk size")
    content = await file.read()
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "File too large (max 10 MB)")
    source = Path(file.filename or "upload.txt").name
    try:
        text = load_text(source, content)
    except UnsupportedFile as exc:
        raise HTTPException(400, str(exc)) from exc
    chunks = chunk_document(text, chunk_size, overlap)
    if not chunks:
        raise HTTPException(400, "No text found in the file (is it a scanned PDF?)")
    count = await asyncio.to_thread(get_store().add_document, source, chunks)
    return {
        "source": source,
        "chunks": count,
        "preview": [{"heading": c.heading, "text": c.text} for c in chunks[:3]],
    }


@app.post("/rag/load-samples")
async def load_samples() -> dict:
    return {"loaded": await asyncio.to_thread(load_sample_documents)}


@app.delete("/rag/documents")
def reset_documents() -> dict:
    get_store().reset()
    return {"status": "cleared"}


@app.post("/rag/query")
async def rag_query(req: QueryRequest) -> StreamingResponse:
    return sse_response(rag_events(req.question, req.top_k))


# ---------------------------------------------------------------- Agent
class AgentRunRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000)


class AgentResumeRequest(BaseModel):
    thread_id: str
    approved: bool
    edits: dict | None = None


def _preview(update: dict) -> dict:
    keys = ("route", "sql", "sql_error", "columns", "action", "approved", "action_result", "answer")
    out = {k: update[k] for k in keys if k in update}
    if "rows" in update:
        out["rows"] = update["rows"][:20]
        out["row_count"] = len(update["rows"])
    if "context" in update:
        out["context"] = [{"source": h["source"], "heading": h["heading"], "score": h["score"]} for h in update["context"]]
    return out


async def agent_events(graph_input, thread_id: str) -> AsyncIterator[dict]:
    config = {"configurable": {"thread_id": thread_id}}
    yield {"type": "start", "thread_id": thread_id}
    async for chunk in agent_graph.astream(graph_input, config, stream_mode="updates"):
        for node, update in chunk.items():
            if node == "__interrupt__":
                yield {"type": "interrupt", "thread_id": thread_id, "payload": update[0].value}
                continue
            update = update or {}
            trace = (update.get("trace") or [None])[0]
            yield {"type": "node", "node": node, "trace": trace, "update": _preview(update)}
    state = await agent_graph.aget_state(config)
    if not state.next:  # finished (not paused for approval)
        yield {"type": "done", "answer": state.values.get("answer", ""), "trace": state.values.get("trace", [])}


@app.post("/agent/run")
async def agent_run(req: AgentRunRequest) -> StreamingResponse:
    return sse_response(agent_events({"question": req.question}, str(uuid.uuid4())))


@app.post("/agent/resume")
async def agent_resume(req: AgentResumeRequest) -> StreamingResponse:
    resume = Command(resume={"approved": req.approved, "edits": req.edits or {}})
    return sse_response(agent_events(resume, req.thread_id))


@app.get("/agent/mermaid")
def agent_mermaid() -> dict:
    """The graph diagram generated from the code itself."""
    return {"mermaid": agent_graph.get_graph().draw_mermaid()}


# ---------------------------------------------------------------- Tool-calling agent
class ToolChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=1000)
    thread_id: str | None = Field(default=None, max_length=64)  # send it back to continue the chat


@app.get("/tools")
def list_tools() -> dict:
    """What the LLM sees: tool names, descriptions and argument types."""
    return {"tools": [{"name": t.name, "description": t.description, "args": t.args} for t in TOOLS]}


@app.post("/tools/chat")
async def tools_chat(req: ToolChatRequest) -> StreamingResponse:
    return sse_response(tool_agent_events(req.message, req.thread_id))


# ---------------------------------------------------------------- Evaluation
class EvalRequest(BaseModel):
    suite: Literal["retrieval", "routing", "sql", "answers"]


@app.post("/eval/run")
async def eval_run(req: EvalRequest) -> StreamingResponse:
    return sse_response(run_suite(req.suite))


@app.get("/sql/schema")
def sql_schema() -> dict:
    return {"schema": SCHEMA}
