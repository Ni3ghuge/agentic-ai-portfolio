"""FastAPI entry point: REST + Server-Sent Events (SSE) streaming endpoints."""

import asyncio
import hmac
import json
import logging
import time
import uuid
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Literal

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response, StreamingResponse
from langgraph.types import Command
from pydantic import BaseModel, Field

from app.agent.graph import agent_graph
from app.agent.seed import create_sales_db
from app.agent.sql import SCHEMA
from app.agent.tool_agent import TOOLS, tool_agent_events
from app.config import get_settings
from app.copilot import daily
from app.copilot import store as jobs_store
from app.copilot.graph import analyze_jd, copilot_db_path, copilot_graph, load_profile
from app.deps import SAMPLE_DOCS_DIR, get_store, sales_db_path
from app.eval.suites import run_suite
from app.guardrails import check_input, mask_personal_data, matching_rule
from app.lab.experiment import run_experiment, run_faithfulness
from app.lab.search import LabConfig
from app.llm import LLMNotConfigured, llm_status, retry_rate_limit
from app.monitor import LLMCall, record_request, report
from app.multimodal import pipeline as mm
from app.multimodal.options import INDEX_SUPPORT, MMConfig, unavailable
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
    daily_task = None
    if settings.daily_run_at and settings.copilot_key:
        try:
            daily.seconds_until(settings.daily_run_at)  # fail fast on a bad time like "8am"
            daily_task = asyncio.create_task(daily.daily_loop())
        except ValueError:
            log.error("DAILY_RUN_AT must look like 08:00, got %r: daily run is off", settings.daily_run_at)
    yield
    if daily_task:
        daily_task.cancel()


app = FastAPI(title="Agentic AI Portfolio API", version="1.0.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in get_settings().cors_origins.split(",") if o.strip()],
    allow_methods=["*"],
    allow_headers=["*"],
)


def sse(event: dict) -> str:
    return f"data: {json.dumps(event, default=str)}\n\n"


async def guarded(text: str, run: Callable[[str], AsyncIterator[dict]]) -> AsyncIterator[dict]:
    """Check the input first; the agent only ever sees the text with personal data masked."""
    result = await check_input(text)
    if result.blocked_by:
        yield {"type": "error", "status": "blocked", "message": f"Blocked by the guardrails: {result.reason}"}
        return
    async for event in run(result.text):
        yield event


def sse_response(route: str, events: AsyncIterator[dict]) -> StreamingResponse:
    async def body():
        with record_request(route) as record:
            status = "ok"
            try:
                async for event in events:
                    if event["type"] == "error":
                        status = event.get("status", "error")
                    yield sse(event)
            except LLMNotConfigured as exc:
                status = "error"
                yield sse({"type": "error", "message": str(exc)})
            except Exception as exc:  # surface errors to the UI instead of a dropped stream
                status = "error"
                log.exception("Stream failed")
                yield sse({"type": "error", "message": f"{type(exc).__name__}: {exc}"})
            record.status = status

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
    return sse_response("RAG Lab", guarded(req.question, lambda q: rag_events(q, req.top_k)))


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
    return sse_response("Agent Studio", guarded(req.question, lambda q: agent_events({"question": q}, str(uuid.uuid4()))))


@app.post("/agent/resume")
async def agent_resume(req: AgentResumeRequest) -> StreamingResponse:
    resume = Command(resume={"approved": req.approved, "edits": req.edits or {}})
    return sse_response("Agent Studio (approval)", agent_events(resume, req.thread_id))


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
    return sse_response("Tool Calling", guarded(req.message, lambda q: tool_agent_events(q, req.thread_id)))


# ---------------------------------------------------------------- Evaluation
class EvalRequest(BaseModel):
    suite: Literal["retrieval", "routing", "sql", "answers", "guardrails"]


@app.post("/eval/run")
async def eval_run(req: EvalRequest) -> StreamingResponse:
    return sse_response(f"Evaluation: {req.suite}", run_suite(req.suite))


# ---------------------------------------------------------------- Experiment lab
@app.post("/lab/run")
async def lab_run(cfg: LabConfig) -> StreamingResponse:
    return sse_response("Experiment Lab", run_experiment(cfg))


@app.post("/lab/faithfulness")
async def lab_faithfulness(cfg: LabConfig) -> StreamingResponse:
    return sse_response("Experiment Lab: faithfulness", run_faithfulness(cfg))


# ---------------------------------------------------------------- Multimodal RAG Lab
MM_CONCURRENCY = asyncio.Semaphore(2)  # parsing, OCR and embedding are CPU work on a small server
_mm_board_task: asyncio.Task | None = None


class MultimodalRunRequest(BaseModel):
    doc_id: str = Field(min_length=1, max_length=40)
    question: str = Field(min_length=2, max_length=500)
    config: MMConfig


@app.get("/multimodal/docs")
def multimodal_docs() -> dict:
    return {"docs": mm.documents()}


@app.get("/multimodal/options")
def multimodal_options() -> dict:
    """Which choices can run on this server, and why the others cannot (no key, not connected yet, too heavy)."""
    return {"unavailable": unavailable(), "index_support": INDEX_SUPPORT, "vision_model": get_settings().mm_vision_model}


@app.post("/multimodal/run")
async def multimodal_run(req: MultimodalRunRequest) -> dict:
    question, _ = mask_personal_data(req.question)
    if rule := matching_rule(question):
        raise HTTPException(400, f"Blocked by the guardrails: {rule}")
    with record_request("Multimodal RAG") as record:
        try:
            async with MM_CONCURRENCY:
                result = await asyncio.to_thread(mm.run, req.doc_id, question, req.config)
        except mm.PipelineError as exc:
            record.status = "error"
            raise HTTPException(400, str(exc)) from exc
        # The lab calls models directly (not through LangChain), so its usage is added here for /monitor.
        model_ms = sum(s["ms"] for s in result["steps"] if s["name"] in ("Generate", "Judge"))
        record.calls.append(LLMCall(f"multimodal: {req.config.generator}", model_ms, result["usage"]["input"], result["usage"]["output"], result["cost"]))
        record.status = "ok"
        return result


@app.post("/multimodal/upload")
async def multimodal_upload(
    file: UploadFile = File(...),
    page_from: int | None = Form(None, ge=1),
    page_to: int | None = Form(None, ge=1),
) -> dict:
    name = Path(file.filename or "upload.pdf").name
    if not name.lower().endswith((".pdf", ".png", ".jpg", ".jpeg")):
        raise HTTPException(400, "Use a PDF, PNG or JPG file.")
    content = await file.read()
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "File too large (max 10 MB)")
    try:
        return await asyncio.to_thread(mm.add_upload, name, content, page_from, page_to)
    except mm.PipelineError as exc:
        raise HTTPException(400, str(exc)) from exc
    except Exception as exc:  # a broken or encrypted PDF
        raise HTTPException(400, f"Could not open this file: {type(exc).__name__}") from exc


@app.get("/multimodal/image/{doc_id}/{key}")
def multimodal_image(doc_id: str, key: str) -> Response:
    data = mm.doc_image(doc_id, key)
    if data is None:
        raise HTTPException(404, "Image not found (run the document first)")
    return Response(data, media_type="image/png", headers={"Cache-Control": "max-age=86400"})


@app.get("/multimodal/leaderboard")
async def multimodal_leaderboard() -> dict:
    """Ready results, or start computing them in the background (about a minute) and say so."""
    global _mm_board_task
    if saved := await asyncio.to_thread(mm.cached_leaderboard):
        return {"status": "ready", **saved}
    if _mm_board_task is None or _mm_board_task.done():
        if _mm_board_task is not None and _mm_board_task.exception():
            error = _mm_board_task.exception()
            _mm_board_task = None
            return {"status": "error", "message": f"{type(error).__name__}: {error}"}
        _mm_board_task = asyncio.create_task(asyncio.to_thread(mm.leaderboard))
    return {"status": "computing"}


# ---------------------------------------------------------------- Guardrails and monitoring
class GuardRequest(BaseModel):
    text: str = Field(min_length=1, max_length=1000)


@app.post("/guard/check")
async def guard_check(req: GuardRequest) -> dict:
    with record_request("Guardrails") as record:
        start = time.perf_counter()
        result = await check_input(req.text)
        record.status = "blocked" if result.blocked_by else "ok"
    return {**asdict(result), "ms": round((time.perf_counter() - start) * 1000)}


@app.get("/monitor")
def monitor() -> dict:
    return report()


@app.get("/sql/schema")
def sql_schema() -> dict:
    return {"schema": SCHEMA}


# ---------------------------------------------------------------- Job Copilot (multi-agent, private)
class CopilotRunRequest(BaseModel):
    task: str = Field(default="", max_length=1000)
    jd: str = Field(default="", max_length=20000)
    source: Literal["naukri", "indeed", "other"] = "naukri"


class CopilotResumeRequest(BaseModel):
    thread_id: str
    approved: bool
    edits: dict | None = None


class JobIn(BaseModel):
    company: str | None = Field(default=None, max_length=200)
    role: str | None = Field(default=None, max_length=200)
    source: str | None = Field(default=None, max_length=100)
    link: str | None = Field(default=None, max_length=1000)
    jd: str | None = Field(default=None, max_length=20000)
    match_score: int | None = Field(default=None, ge=0, le=100)
    missing_skills: str | None = Field(default=None, max_length=1000)
    status: str | None = None
    recruiter: str | None = Field(default=None, max_length=200)
    phone: str | None = Field(default=None, max_length=40)
    notes: str | None = Field(default=None, max_length=5000)
    questions: str | None = Field(default=None, max_length=10000)
    message: str | None = Field(default=None, max_length=5000)
    follow_up: str | None = Field(default=None, max_length=10)


def require_copilot_key(x_copilot_key: str = Header(default="")) -> None:
    """The Copilot holds personal data (phone numbers, salary notes), so it needs a key."""
    expected = get_settings().copilot_key
    if not expected:
        raise HTTPException(403, "Job Copilot is off. Set COPILOT_KEY in backend/.env and restart the API.")
    if not hmac.compare_digest(x_copilot_key.encode(), expected.encode()):
        raise HTTPException(401, "Wrong Copilot key.")


def _copilot_preview(update: dict) -> dict:
    keys = ("plan", "analysis", "prep", "outreach", "approved", "saved", "mentor", "answer")
    return {k: update[k] for k in keys if k in update}


async def copilot_events(graph_input, thread_id: str) -> AsyncIterator[dict]:
    config = {"configurable": {"thread_id": thread_id}}
    yield {"type": "start", "thread_id": thread_id}
    async for chunk in copilot_graph.astream(graph_input, config, stream_mode="updates"):
        for node, update in chunk.items():
            if node == "__interrupt__":
                yield {"type": "interrupt", "thread_id": thread_id, "payload": update[0].value}
                continue
            update = update or {}
            trace = (update.get("trace") or [None])[0]
            yield {"type": "node", "node": node, "trace": trace, "update": _copilot_preview(update)}
    state = await copilot_graph.aget_state(config)
    if not state.next:
        yield {"type": "done", "answer": state.values.get("answer", ""), "trace": state.values.get("trace", [])}


async def copilot_guarded(req: CopilotRunRequest) -> AsyncIterator[dict]:
    # A JD is text from outside, so it gets the same prompt-injection rules as user input.
    # Rules only: the LLM safety check is tuned for the retail demo and would cost a call per JD.
    task, _ = mask_personal_data(req.task)
    jd, _ = mask_personal_data(req.jd)
    if rule := matching_rule(f"{task}\n{jd}"):
        yield {"type": "error", "status": "blocked", "message": f"Blocked by the guardrails: {rule}"}
        return
    async for event in copilot_events({"task": task, "jd": jd, "source": req.source}, str(uuid.uuid4())):
        yield event


@app.post("/copilot/run", dependencies=[Depends(require_copilot_key)])
async def copilot_run(req: CopilotRunRequest) -> StreamingResponse:
    if not req.task.strip() and not req.jd.strip():
        raise HTTPException(422, "Give a task or paste a job description.")
    return sse_response("Job Copilot", copilot_guarded(req))


@app.post("/copilot/resume", dependencies=[Depends(require_copilot_key)])
async def copilot_resume(req: CopilotResumeRequest) -> StreamingResponse:
    resume = Command(resume={"approved": req.approved, "edits": req.edits or {}})
    return sse_response("Job Copilot (approval)", copilot_events(resume, req.thread_id))


MIN_JD_CHARS = 150  # shorter text is a title or a placeholder, not a job description


class BatchJob(BaseModel):
    jd: str = Field(min_length=MIN_JD_CHARS, max_length=20000)
    link: str = Field(default="", max_length=1000)


class CopilotBatchRequest(BaseModel):
    jobs: list[BatchJob] = Field(min_length=1, max_length=15)
    source: Literal["naukri", "indeed", "other"] = "naukri"


BATCH_CONCURRENCY = 2  # free LLM tiers allow few tokens per minute


async def batch_events(req: CopilotBatchRequest) -> AsyncIterator[dict]:
    """Bulk scoring: every JD is scored by the analyst and saved to the pipeline, best first in the UI."""
    profile = await asyncio.to_thread(load_profile)
    limit = asyncio.Semaphore(BATCH_CONCURRENCY)

    async def score(index: int, job: BatchJob) -> dict:
        jd, _ = mask_personal_data(job.jd)
        if rule := matching_rule(jd):
            return {"index": index, "error": f"blocked by the guardrails: {rule}"}
        link = job.link.strip() if job.link.strip().lower().startswith(("https://", "http://")) else ""
        try:
            async with limit:
                analysis, tokens = await retry_rate_limit(lambda: analyze_jd(profile, jd))
        except LLMNotConfigured:
            raise
        except Exception as exc:  # one bad JD must not stop the others
            return {"index": index, "error": f"{type(exc).__name__}: {exc}"}
        row = {
            "company": analysis["company"], "role": analysis["role"], "source": req.source, "link": link,
            "jd": jd, "match_score": analysis["match_score"], "missing_skills": ", ".join(analysis["missing_skills"]),
            "status": "saved" if analysis["verdict"] == "apply" else "skipped",
        }
        saved = await asyncio.to_thread(jobs_store.add_job, copilot_db_path(), row)
        return {"index": index, "job_id": saved["id"], "link": link, "tokens": tokens, **analysis}

    tasks = [asyncio.create_task(score(i, job)) for i, job in enumerate(req.jobs)]
    yield {"type": "start", "total": len(tasks)}
    try:
        for finished in asyncio.as_completed(tasks):
            yield {"type": "scored", "result": await finished}
    finally:
        for t in tasks:
            t.cancel()
    yield {"type": "done"}


@app.post("/copilot/batch", dependencies=[Depends(require_copilot_key)])
async def copilot_batch(req: CopilotBatchRequest) -> StreamingResponse:
    return sse_response("Job Copilot (bulk scoring)", batch_events(req))


@app.post("/copilot/daily", dependencies=[Depends(require_copilot_key)])
async def copilot_daily_now() -> dict:
    """Run the daily autopilot now (same as the 8 AM run) and send the digest to Telegram."""
    try:
        return await daily.run_daily_once()
    except LLMNotConfigured as exc:
        raise HTTPException(503, str(exc)) from exc
    except OSError as exc:  # Telegram or Gmail unreachable / wrong token
        raise HTTPException(502, f"Could not reach Telegram or Gmail: {exc}") from exc


@app.get("/copilot/telegram/chats", dependencies=[Depends(require_copilot_key)])
async def copilot_telegram_chats() -> dict:
    """After you send 'hi' to your bot, this shows your chat id for TELEGRAM_CHAT_ID."""
    token = get_settings().telegram_bot_token
    if not token:
        raise HTTPException(400, "Set TELEGRAM_BOT_TOKEN in backend/.env and restart the API first.")
    try:
        return {"chats": await asyncio.to_thread(daily.telegram_chat_ids, token)}
    except OSError as exc:
        raise HTTPException(502, f"Telegram did not answer: {exc}") from exc


@app.get("/copilot/mermaid")
def copilot_mermaid() -> dict:
    return {"mermaid": copilot_graph.get_graph().draw_mermaid()}


@app.get("/copilot/jobs", dependencies=[Depends(require_copilot_key)])
def copilot_jobs() -> dict:
    return {"jobs": jobs_store.list_jobs(copilot_db_path()), "statuses": jobs_store.STATUSES}


@app.get("/copilot/stats", dependencies=[Depends(require_copilot_key)])
def copilot_stats() -> dict:
    return jobs_store.stats(copilot_db_path())


@app.post("/copilot/jobs", dependencies=[Depends(require_copilot_key)])
def copilot_add_job(job: JobIn) -> dict:
    try:
        return jobs_store.add_job(copilot_db_path(), job.model_dump(exclude_none=True))
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@app.post("/copilot/jobs/{job_id}", dependencies=[Depends(require_copilot_key)])
def copilot_update_job(job_id: int, job: JobIn) -> dict:
    try:
        return jobs_store.update_job(copilot_db_path(), job_id, job.model_dump(exclude_none=True))
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    except KeyError as exc:
        raise HTTPException(404, "Job not found") from exc


@app.delete("/copilot/jobs/{job_id}", dependencies=[Depends(require_copilot_key)])
def copilot_delete_job(job_id: int) -> dict:
    jobs_store.delete_job(copilot_db_path(), job_id)
    return {"deleted": job_id}
