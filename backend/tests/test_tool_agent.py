"""Tool-calling loop tests with a scripted LLM: no API key needed."""

import asyncio

import pytest
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage

import app.agent.tool_agent as ta
from app.agent.seed import create_sales_db


class FakeToolLLM(FakeMessagesListChatModel):
    def bind_tools(self, tools, **kwargs):
        return self


def call(name: str, args: dict, call_id: str = "c1") -> AIMessage:
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": call_id}])


@pytest.fixture
def run_agent(tmp_path, monkeypatch):
    path = tmp_path / "sales.db"
    create_sales_db(path)
    monkeypatch.setattr(ta, "sales_db_path", lambda: path)
    monkeypatch.setattr(ta, "tool_agent", ta.build_tool_agent())

    def run(replies: list[AIMessage], message: str = "hi", thread_id: str | None = None) -> list[dict]:
        llm = FakeToolLLM(responses=replies)
        monkeypatch.setattr(ta, "get_llm", lambda: llm)

        async def collect():
            return [e async for e in ta.tool_agent_events(message, thread_id)]

        return asyncio.run(collect())

    return run


def test_calls_tool_then_answers(run_agent):
    events = run_agent([call("get_order", {"order_id": 5}), AIMessage(content="Here it is.")])
    assert [e["type"] for e in events] == ["start", "tool_call", "tool_result", "done"]
    assert '"order_id": 5' in events[2]["output"]
    assert events[-1]["answer"] == "Here it is."


def test_blocked_sql_is_returned_to_the_llm(run_agent):
    events = run_agent(
        [
            call("query_sales_db", {"sql": "DELETE FROM orders"}, "c1"),
            call("query_sales_db", {"sql": "SELECT COUNT(*) FROM orders"}, "c2"),
            AIMessage(content="2000 orders."),
        ]
    )
    results = [e for e in events if e["type"] == "tool_result"]
    assert [r["ok"] for r in results] == [False, True]
    assert "2000" in results[1]["output"]


def test_endless_tool_calls_are_stopped(run_agent):
    events = run_agent([call("get_order", {"order_id": n}, f"c{n}") for n in range(1, 20)])
    assert len([e for e in events if e["type"] == "tool_result"]) == ta.MAX_STEPS - 1
    assert "step limit" in events[-1]["answer"]


def test_memory_is_kept_per_thread(run_agent):
    run_agent([AIMessage(content="Hello")], "My name is Asha", "t1")
    run_agent([AIMessage(content="Asha")], "What is my name?", "t1")
    run_agent([AIMessage(content="No idea")], "What is my name?", "t2")

    def history(thread: str) -> int:
        return len(ta.tool_agent.get_state({"configurable": {"thread_id": thread}}).values["messages"])

    assert (history("t1"), history("t2")) == (4, 2)
