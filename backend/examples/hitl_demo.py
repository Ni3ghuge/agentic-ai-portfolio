"""Human-in-the-loop in LangGraph: the smallest possible example (no LLM needed).

Run:  python examples/hitl_demo.py
"""

from typing import TypedDict

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt


# 1. STATE: the data that flows through the graph (and gets saved by the checkpointer)
class State(TypedDict, total=False):
    request: str
    ticket: str
    approved: bool
    result: str


# 2. NODES: plain functions that read the state and return updates
def plan(state: State) -> dict:
    print("  [plan]     agent drafts a ticket")
    return {"ticket": f"Ticket: {state['request']}"}


def approval(state: State) -> dict:
    print("  [approval] pausing, waiting for a human...")
    decision = interrupt({"please_review": state["ticket"]})  # <-- graph STOPS here
    print(f"  [approval] resumed with decision = {decision}")
    return {"approved": decision["approved"]}


def execute(state: State) -> dict:
    if state["approved"]:
        print("  [execute]  writing ticket to the database")
        return {"result": "ticket created"}
    print("  [execute]  rejected, nothing written")
    return {"result": "cancelled"}


# 3. GRAPH: plan -> approval -> execute
builder = StateGraph(State)
builder.add_node("plan", plan)
builder.add_node("approval", approval)
builder.add_node("execute", execute)
builder.add_edge(START, "plan")
builder.add_edge("plan", "approval")
builder.add_edge("approval", "execute")
builder.add_edge("execute", END)

graph = builder.compile(checkpointer=MemorySaver())  # checkpointer = memory that saves state


print("\n=== RUN 1: start the graph with thread_id='user-42' ===")
config = {"configurable": {"thread_id": "user-42"}}
out = graph.invoke({"request": "Order 1042 is delayed"}, config)
print("  returned:", out.get("__interrupt__"))

saved = graph.get_state(config)
print("  paused before node:", saved.next)
print("  saved state:", saved.values)

print("\n=== RUN 2: human clicks APPROVE, resume the SAME thread_id ===")
out = graph.invoke(Command(resume={"approved": True}), config)
print("  final state:", out)

print("\n=== RUN 3: a different thread_id has its own separate memory ===")
other = {"configurable": {"thread_id": "user-99"}}
print("  user-99 state:", graph.get_state(other).values, "(empty: never started)")

print("\n=== RUN 4: what if there is NO thread_id? ===")
try:
    graph.invoke({"request": "Refund customer"})
except Exception as exc:
    print(f"  ERROR -> {type(exc).__name__}: {exc}")

print("\n=== RUN 5: what if there is NO checkpointer? ===")
no_memory = builder.compile()
out = no_memory.invoke({"request": "Refund customer"}, config)
print("  paused, returned:", list(out.keys()))
print("  now the human approves and we try to resume...")
try:
    out = no_memory.invoke(Command(resume={"approved": True}), config)
    print("  resume result:", out, "(nothing was saved, so there is nothing to resume)")
except Exception as exc:
    print(f"  ERROR -> {type(exc).__name__}: {exc}")
