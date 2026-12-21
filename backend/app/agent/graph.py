"""Multi-route agent built with LangGraph.

Flow:
    START -> router --docs-->   retrieve_docs ------------------------------> respond -> END
                    --data-->   generate_sql -> validate_sql -> execute_sql -> respond
                                     ^______ self-correct on error ______|
                    --action--> plan_action -> human_approval -> execute_action -> respond
                    --chat-->   respond

Interview points:
- Router = routing pattern (one cheap LLM call picks the path).
- generate/validate/execute with a retry loop = self-correcting tool use (max 3 attempts).
- human_approval uses interrupt(): the graph pauses, state is saved by the
  checkpointer, and resumes only after a person approves or rejects.
- Every node records latency and tokens into `trace` (simple observability).
"""

import asyncio
import json
import operator
import re
import time
from functools import wraps
from typing import Annotated, Any, TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from app.agent.sql import SCHEMA, SQLValidationError, run_readonly, validate_sql
from app.agent.tools import create_ticket
from app.deps import get_store, sales_db_path
from app.llm import get_llm
from app.rag.retriever import format_context, hybrid_search
from app.rag.store import Hit

MAX_SQL_ATTEMPTS = 3
ROUTES = ("docs", "data", "action", "chat")


class AgentState(TypedDict, total=False):
    question: str
    route: str
    context: list[dict]
    sql: str
    sql_error: str
    attempts: int
    columns: list[str]
    rows: list[list]
    action: dict
    approved: bool
    action_result: str
    answer: str
    trace: Annotated[list[dict], operator.add]  # reducer: each node appends its entry


def traced(name: str):
    """Measure each node and append a trace entry (node, latency, tokens, detail)."""

    def decorator(fn):
        @wraps(fn)
        async def wrapper(state: AgentState) -> dict:
            start = time.perf_counter()
            update = dict(await fn(state) or {})
            update["trace"] = [
                {
                    "node": name,
                    "ms": round((time.perf_counter() - start) * 1000),
                    "tokens": update.pop("_tokens", 0),
                    "detail": update.pop("_detail", ""),
                }
            ]
            return update

        return wrapper

    return decorator


async def ask_llm(system: str, user: str) -> tuple[str, int]:
    message = await get_llm().ainvoke([SystemMessage(content=system), HumanMessage(content=user)])
    usage = getattr(message, "usage_metadata", None) or {}
    return str(message.content).strip(), int(usage.get("total_tokens", 0))


# ------------------------------------------------------------------ nodes
ROUTER_PROMPT = """Classify the user's request into exactly one route:
- docs: questions about company policies (refunds, shipping, leave, security, SOPs) or any internal document
- data: questions that need numbers from the sales database (revenue, orders, customers, products, cities, tickets, counts, trends)
- action: requests to DO something, such as create/raise/open a support ticket
- chat: greetings or anything else
Reply with only one word: docs, data, action or chat."""


@traced("router")
async def router(state: AgentState) -> dict:
    text, tokens = await ask_llm(ROUTER_PROMPT, state["question"])
    route = next((r for r in ROUTES if r in text.lower()), "chat")
    return {"route": route, "attempts": 0, "_tokens": tokens, "_detail": f"route = {route}"}


@traced("retrieve_docs")
async def retrieve_docs(state: AgentState) -> dict:
    result = await asyncio.to_thread(hybrid_search, get_store(), state["question"], 4)
    context = [h.to_dict() for h in result.final_hits]
    sources = ", ".join(sorted({h["source"] for h in context})) or "nothing found"
    return {"context": context, "_detail": f"{len(context)} chunks from {sources}"}


SQL_PROMPT = f"""You write SQLite queries for this schema:
{SCHEMA}

Rules:
- Return ONLY the SQL query, no explanation, no markdown.
- Only SELECT statements. Use strftime('%Y', order_date) for years and strftime('%Y-%m', order_date) for months.
- Use readable column aliases and ORDER BY for rankings.

Example: "Revenue by city in 2026" ->
SELECT c.city, ROUND(SUM(o.quantity * p.price), 2) AS revenue
FROM orders o JOIN customers c ON c.id = o.customer_id JOIN products p ON p.id = o.product_id
WHERE strftime('%Y', o.order_date) = '2026' GROUP BY c.city ORDER BY revenue DESC"""


@traced("generate_sql")
async def generate_sql(state: AgentState) -> dict:
    attempts = state.get("attempts", 0) + 1
    user = f"Question: {state['question']}"
    if state.get("sql_error"):
        user += (
            f"\n\nYour previous query failed.\nQuery: {state.get('sql', '')}\n"
            f"Error: {state['sql_error']}\nFix the query."
        )
    sql, tokens = await ask_llm(SQL_PROMPT, user)
    return {"sql": sql, "attempts": attempts, "_tokens": tokens, "_detail": f"attempt {attempts}"}


@traced("validate_sql")
async def validate_sql_node(state: AgentState) -> dict:
    try:
        safe_sql = validate_sql(state["sql"])
        return {"sql": safe_sql, "sql_error": "", "_detail": "passed: read-only, allowed tables, LIMIT"}
    except SQLValidationError as exc:
        return {"sql_error": str(exc), "_detail": f"blocked: {exc}"}


@traced("execute_sql")
async def execute_sql(state: AgentState) -> dict:
    try:
        columns, rows = await asyncio.to_thread(run_readonly, sales_db_path(), state["sql"])
        return {"columns": columns, "rows": rows, "sql_error": "", "_detail": f"{len(rows)} rows"}
    except Exception as exc:  # SQL errors are fed back to the LLM to self-correct
        return {"sql_error": str(exc), "_detail": f"error: {exc}"}


ACTION_PROMPT = """Turn the user's request into a support ticket.
Return ONLY JSON: {"title": "...", "priority": "low|medium|high", "description": "..."}"""


@traced("plan_action")
async def plan_action(state: AgentState) -> dict:
    text, tokens = await ask_llm(ACTION_PROMPT, state["question"])
    match = re.search(r"\{.*\}", text, re.DOTALL)
    try:
        action = json.loads(match.group(0)) if match else {}
    except json.JSONDecodeError:
        action = {}
    action = {
        "tool": "create_ticket",
        "title": str(action.get("title") or state["question"])[:200],
        "priority": str(action.get("priority") or "medium").lower(),
        "description": str(action.get("description") or state["question"]),
    }
    return {"action": action, "_tokens": tokens, "_detail": f"proposed ticket: {action['title']}"}


@traced("human_approval")
async def human_approval(state: AgentState) -> dict:
    # Pauses the graph here. The value is sent to the UI; the UI resumes with a decision.
    decision: Any = interrupt(
        {"message": "The agent wants to create this support ticket. Approve?", "action": state["action"]}
    )
    decision = decision if isinstance(decision, dict) else {}
    action = {**state["action"], **(decision.get("edits") or {})}
    approved = bool(decision.get("approved"))
    return {"action": action, "approved": approved, "_detail": "approved" if approved else "rejected"}


@traced("execute_action")
async def execute_action(state: AgentState) -> dict:
    if not state.get("approved"):
        return {"action_result": "Rejected by the human reviewer. Nothing was changed.", "_detail": "skipped"}
    a = state["action"]
    ticket_id = await asyncio.to_thread(create_ticket, sales_db_path(), a["title"], a["priority"], a["description"])
    return {"action_result": f"Created ticket #{ticket_id} ({a['priority']} priority): {a['title']}", "_detail": f"ticket #{ticket_id}"}


@traced("respond")
async def respond(state: AgentState) -> dict:
    route = state.get("route", "chat")
    question = state["question"]
    if route == "docs":
        hits = state.get("context") or []
        system = (
            "Answer ONLY from the numbered context and cite sources like [1]. "
            "If the answer is not in the context, say you don't know."
        )
        user = f"Context:\n{format_context_dicts(hits)}\n\nQuestion: {question}"
    elif route == "data":
        if state.get("sql_error"):
            return {
                "answer": f"I couldn't answer this from the database after {state.get('attempts', 0)} attempts. "
                f"Last error: {state['sql_error']}. Could you rephrase the question?",
                "_detail": "failed gracefully",
            }
        system = (
            "Summarise the SQL result for a business user in 2-4 sentences. Mention key numbers. "
            "All money amounts are in Indian rupees (Rs), never dollars. Do not invent data."
        )
        user = (
            f"Question: {question}\nSQL: {state.get('sql')}\nColumns: {state.get('columns')}\n"
            f"Rows (first 30): {json.dumps((state.get('rows') or [])[:30], default=str)}"
        )
    elif route == "action":
        system = "Confirm the outcome of the action to the user in one or two friendly sentences."
        user = f"Request: {question}\nOutcome: {state.get('action_result')}"
    else:
        system = (
            "You are a concise assistant in an agentic AI demo. You can answer questions about company "
            "policy documents, analyse the sales database, and create support tickets with human approval."
        )
        user = question
    answer, tokens = await ask_llm(system, user)
    return {"answer": answer, "_tokens": tokens, "_detail": f"{len(answer.split())} words"}


def format_context_dicts(hits: list[dict]) -> str:
    return format_context([Hit(**{k: h[k] for k in ("id", "text", "source", "heading", "score")}) for h in hits])


# ------------------------------------------------------------------ edges
def after_router(state: AgentState) -> str:
    return {"docs": "retrieve_docs", "data": "generate_sql", "action": "plan_action"}.get(state["route"], "respond")


def after_validate(state: AgentState) -> str:
    if not state.get("sql_error"):
        return "execute_sql"
    return "generate_sql" if state.get("attempts", 0) < MAX_SQL_ATTEMPTS else "respond"


def after_execute(state: AgentState) -> str:
    if state.get("sql_error") and state.get("attempts", 0) < MAX_SQL_ATTEMPTS:
        return "generate_sql"
    return "respond"


def build_graph():
    g = StateGraph(AgentState)
    g.add_node("router", router)
    g.add_node("retrieve_docs", retrieve_docs)
    g.add_node("generate_sql", generate_sql)
    g.add_node("validate_sql", validate_sql_node)
    g.add_node("execute_sql", execute_sql)
    g.add_node("plan_action", plan_action)
    g.add_node("human_approval", human_approval)
    g.add_node("execute_action", execute_action)
    g.add_node("respond", respond)

    g.add_edge(START, "router")
    g.add_conditional_edges("router", after_router, ["retrieve_docs", "generate_sql", "plan_action", "respond"])
    g.add_edge("retrieve_docs", "respond")
    g.add_edge("generate_sql", "validate_sql")
    g.add_conditional_edges("validate_sql", after_validate, ["execute_sql", "generate_sql", "respond"])
    g.add_conditional_edges("execute_sql", after_execute, ["generate_sql", "respond"])
    g.add_edge("plan_action", "human_approval")
    g.add_edge("human_approval", "execute_action")
    g.add_edge("execute_action", "respond")
    g.add_edge("respond", END)

    # MemorySaver keeps paused runs in memory. In production use a persistent
    # checkpointer (Postgres/Redis) so approvals survive restarts and scale-out.
    return g.compile(checkpointer=MemorySaver())


agent_graph = build_graph()
