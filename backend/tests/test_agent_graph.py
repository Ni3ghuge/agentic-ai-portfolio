"""Agent workflow tests with a fake LLM: no API key or network needed.

Interview point: agent logic (routing, retries, approvals) is tested deterministically
by scripting the LLM's replies, separately from evaluating the real model's quality.
"""

import asyncio
import sqlite3

import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langgraph.types import Command

import app.agent.graph as graph_module
from app.agent.seed import create_sales_db


@pytest.fixture
def db(tmp_path, monkeypatch):
    path = tmp_path / "sales.db"
    create_sales_db(path)
    monkeypatch.setattr(graph_module, "sales_db_path", lambda: path)
    return path


def use_fake_llm(monkeypatch, replies: list[str]) -> None:
    fake = FakeListChatModel(responses=replies)
    monkeypatch.setattr(graph_module, "get_llm", lambda: fake)


def run(coro):
    return asyncio.run(coro)


def test_data_route_self_corrects_bad_sql(db, monkeypatch):
    use_fake_llm(
        monkeypatch,
        [
            "data",                                   # router
            "DELETE FROM orders",                     # 1st attempt: blocked by the validator
            "SELECT name FROM products ORDER BY price DESC LIMIT 3",  # 2nd attempt: fixed
            "The three most expensive products are listed.",          # respond
        ],
    )
    graph = graph_module.build_graph()
    result = run(graph.ainvoke({"question": "most expensive products"}, {"configurable": {"thread_id": "t1"}}))

    assert result["route"] == "data"
    assert result["attempts"] == 2
    assert result["rows"][0] == ["Laptop Pro 14"]
    nodes = [t["node"] for t in result["trace"]]
    assert nodes == ["router", "generate_sql", "validate_sql", "generate_sql", "validate_sql", "execute_sql", "respond"]


def test_action_waits_for_human_then_creates_ticket(db, monkeypatch):
    use_fake_llm(
        monkeypatch,
        [
            "action",
            '{"title": "Order 1042 delayed", "priority": "high", "description": "Mumbai delivery late"}',
            "Done! Ticket created.",
        ],
    )
    graph = graph_module.build_graph()
    config = {"configurable": {"thread_id": "t2"}}

    run(graph.ainvoke({"question": "raise a ticket for order 1042"}, config))
    paused = run(graph.aget_state(config))
    assert paused.next == ("human_approval",)  # graph is paused, nothing written yet
    assert sqlite3.connect(db).execute("SELECT COUNT(*) FROM tickets").fetchone()[0] == 0

    result = run(graph.ainvoke(Command(resume={"approved": True}), config))
    assert result["approved"] is True
    assert "Created ticket #1" in result["action_result"]
    assert sqlite3.connect(db).execute("SELECT priority FROM tickets").fetchone()[0] == "high"


def test_rejected_action_changes_nothing(db, monkeypatch):
    use_fake_llm(monkeypatch, ["action", '{"title": "x", "priority": "low", "description": "y"}', "Cancelled."])
    graph = graph_module.build_graph()
    config = {"configurable": {"thread_id": "t3"}}

    run(graph.ainvoke({"question": "open a ticket"}, config))
    result = run(graph.ainvoke(Command(resume={"approved": False}), config))

    assert result["approved"] is False
    assert sqlite3.connect(db).execute("SELECT COUNT(*) FROM tickets").fetchone()[0] == 0
