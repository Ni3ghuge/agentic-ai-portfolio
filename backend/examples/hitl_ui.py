"""Clickable human-in-the-loop demo: one file, FastAPI + a plain HTML page.

Run (from the backend folder):
    .venv\\Scripts\\python.exe -m uvicorn examples.hitl_ui:app --port 8010
Open: http://127.0.0.1:8010
"""

from typing import TypedDict

from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from pydantic import BaseModel

LOG: list[str] = []  # what each node did during the last request (shown in the UI)


# ---------------------------------------------------------------- graph
class State(TypedDict, total=False):
    request: str
    ticket: str
    approved: bool
    result: str


def plan(state: State) -> dict:
    LOG.append("plan: agent drafted a ticket")
    return {"ticket": f"Ticket: {state['request']}"}


def approval(state: State) -> dict:
    LOG.append("approval: node runs from the top -> calls interrupt()")
    # 1st time: interrupt() PAUSES the graph here.
    # On resume: the node re-runs from the top and interrupt() RETURNS the human's decision.
    decision = interrupt({"please_review": state["ticket"]})
    LOG.append(f"approval: interrupt() returned {decision} (resumed)")
    return {"approved": decision["approved"]}


def execute(state: State) -> dict:
    if state["approved"]:
        LOG.append("execute: ticket written to the database")
        return {"result": "ticket created"}
    LOG.append("execute: rejected, nothing written")
    return {"result": "cancelled"}


builder = StateGraph(State)
builder.add_node("plan", plan)
builder.add_node("approval", approval)
builder.add_node("execute", execute)
builder.add_edge(START, "plan")
builder.add_edge("plan", "approval")
builder.add_edge("approval", "execute")
builder.add_edge("execute", END)

graph = builder.compile(checkpointer=MemorySaver())
graph_without_memory = builder.compile()


# ---------------------------------------------------------------- API
app = FastAPI(title="HITL demo")


class StartReq(BaseModel):
    thread_id: str = ""
    request: str
    use_checkpointer: bool = True


class ResumeReq(BaseModel):
    thread_id: str = ""
    approved: bool
    use_checkpointer: bool = True


def snapshot(thread_id: str) -> dict:
    """What the checkpointer has saved for this thread."""
    if not thread_id:
        return {"next": [], "values": {}}
    s = graph.get_state({"configurable": {"thread_id": thread_id}})
    return {"next": list(s.next), "values": s.values}


def run(graph_input, thread_id: str, use_checkpointer: bool) -> dict:
    LOG.clear()
    g = graph if use_checkpointer else graph_without_memory
    config = {"configurable": {"thread_id": thread_id}} if thread_id else {}
    try:
        out = g.invoke(graph_input, config)
        interrupts = [i.value for i in out.get("__interrupt__", [])]
        return {"ok": True, "log": LOG[:], "paused_for": interrupts, "saved": snapshot(thread_id) if use_checkpointer else None}
    except Exception as exc:
        return {"ok": False, "log": LOG[:], "error": f"{type(exc).__name__}: {exc}", "saved": snapshot(thread_id) if use_checkpointer else None}


@app.post("/start")
def start(req: StartReq) -> dict:
    return run({"request": req.request}, req.thread_id.strip(), req.use_checkpointer)


@app.post("/resume")
def resume(req: ResumeReq) -> dict:
    return run(Command(resume={"approved": req.approved}), req.thread_id.strip(), req.use_checkpointer)


@app.get("/state/{thread_id}")
def state(thread_id: str) -> dict:
    return snapshot(thread_id)


@app.get("/", response_class=HTMLResponse)
def page() -> str:
    return PAGE


# ---------------------------------------------------------------- page
PAGE = """<!doctype html>
<html><head><meta charset="utf-8"><title>Human-in-the-loop demo</title>
<style>
 body{font-family:system-ui,sans-serif;background:#0f172a;color:#e2e8f0;max-width:1000px;margin:30px auto;padding:0 16px}
 h1{font-size:22px} .muted{color:#94a3b8;font-size:13px}
 .card{background:#111827;border:1px solid #334155;border-radius:12px;padding:16px;margin:14px 0}
 input{background:#020617;color:#e2e8f0;border:1px solid #475569;border-radius:8px;padding:8px;width:100%;box-sizing:border-box}
 button{border:0;border-radius:8px;padding:9px 14px;font-weight:600;cursor:pointer;margin-right:6px}
 button:disabled{opacity:.35;cursor:not-allowed}
 .blue{background:#4f46e5;color:#fff}.green{background:#059669;color:#fff}.red{background:#e11d48;color:#fff}.gray{background:#334155;color:#e2e8f0}
 .row{display:grid;grid-template-columns:1fr 1fr;gap:14px}
 .flow{display:flex;gap:8px;align-items:center;flex-wrap:wrap}
 .node{padding:8px 14px;border-radius:8px;border:2px solid #334155;font-family:monospace}
 .done{border-color:#10b981;color:#a7f3d0}.wait{border-color:#f59e0b;color:#fde68a;animation:pulse 1s infinite}
 .skip{border-color:#f43f5e;color:#fecdd3}
 @keyframes pulse{50%{opacity:.4}}
 pre{background:#020617;border-radius:8px;padding:10px;font-size:12px;white-space:pre-wrap;color:#6ee7b7;margin:6px 0 0}
 .err{color:#fda4af} label{font-size:13px;color:#94a3b8}
</style></head><body>
<h1>Human-in-the-loop with LangGraph</h1>
<p class="muted">plan → <b>approval (interrupt)</b> → execute. The checkpointer saves state per <b>thread_id</b> while the graph waits for you.</p>

<div class="card">
 <div class="row">
  <div><label>thread_id (leave empty to see the error)</label><input id="tid" value="user-42"></div>
  <div><label>request</label><input id="req" value="Order 1042 is delayed"></div>
 </div>
 <p><label><input type="checkbox" id="mem" checked style="width:auto"> use checkpointer (MemorySaver)</label></p>
 <button class="blue" onclick="start()">1. Start agent</button>
 <button class="gray" onclick="peek()">Show saved state for this thread_id</button>
</div>

<div class="card">
 <div class="flow">
  <span class="node" id="n-plan">plan</span> →
  <span class="node" id="n-approval">approval</span> →
  <span class="node" id="n-execute">execute</span>
 </div>
</div>

<div class="card" id="review" style="display:none;border-color:#f59e0b">
 <b style="color:#fcd34d">Paused: human review needed</b>
 <pre id="proposal"></pre><br>
 <button class="green" onclick="resume(true)">2. Approve</button>
 <button class="red" onclick="resume(false)">2. Reject</button>
</div>

<div class="row">
 <div class="card"><b>What happened (node log)</b><pre id="log">-</pre><div id="error" class="err"></div></div>
 <div class="card"><b>Checkpointer memory</b><pre id="saved">-</pre></div>
</div>

<script>
const $ = id => document.getElementById(id);
function body(extra){ return JSON.stringify({thread_id:$('tid').value, use_checkpointer:$('mem').checked, ...extra}); }
async function call(path, payload){
  const r = await fetch(path,{method:'POST',headers:{'Content-Type':'application/json'},body:payload});
  show(await r.json());
}
function start(){ ['plan','approval','execute'].forEach(n=>$('n-'+n).className='node'); call('/start', body({request:$('req').value})); }
function resume(ok){ call('/resume', body({approved:ok})); }
async function peek(){ const t=$('tid').value.trim(); if(!t){$('saved').textContent='(no thread_id)';return;}
  $('saved').textContent = JSON.stringify(await (await fetch('/state/'+encodeURIComponent(t))).json(), null, 2); }
function show(d){
  $('log').textContent = d.log.length ? d.log.map((l,i)=>(i+1)+'. '+l).join('\\n') : '-';
  $('error').textContent = d.error ? 'ERROR: '+d.error : '';
  $('saved').textContent = d.saved ? JSON.stringify(d.saved, null, 2) : '(no checkpointer: nothing is saved)';
  const log = d.log.join(' ');
  if (log.includes('plan:')) $('n-plan').className='node done';
  const paused = d.paused_for && d.paused_for.length;
  $('n-approval').className = 'node ' + (paused ? 'wait' : log.includes('resumed') ? 'done' : '');
  if (log.includes('written to')) $('n-execute').className='node done';
  if (log.includes('rejected')) $('n-execute').className='node skip';
  $('review').style.display = paused ? 'block' : 'none';
  if (paused) $('proposal').textContent = JSON.stringify(d.paused_for[0], null, 2);
}
</script></body></html>"""
