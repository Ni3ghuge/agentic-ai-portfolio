"use client";

import { useState } from "react";
import { Check, Loader2, Play, ShieldAlert, X } from "lucide-react";
import AgentGraph, { type NodeStatus } from "@/components/AgentGraph";
import { streamSSE } from "@/lib/sse";

type Trace = { node: string; ms: number; tokens: number; detail: string };
type Action = { tool: string; title: string; priority: string; description: string };
type Update = {
  route?: string;
  sql?: string;
  sql_error?: string;
  columns?: string[];
  rows?: unknown[][];
  row_count?: number;
  context?: { source: string; heading: string; score: number }[];
  action?: Action;
  action_result?: string;
  answer?: string;
};
type AgentEvent =
  | { type: "start"; thread_id: string }
  | { type: "node"; node: string; trace: Trace | null; update: Update }
  | { type: "interrupt"; thread_id: string; payload: { message: string; action: Action } }
  | { type: "done"; answer: string }
  | { type: "error"; message: string };

const EXAMPLES = [
  { label: "Docs", q: "What should support do when a shipment is delayed?" },
  { label: "Data", q: "Top 5 products by revenue in 2026" },
  { label: "Data", q: "Monthly revenue trend for Pune in 2025" },
  { label: "Action", q: "Create a high priority ticket: order 1042 to Mumbai is delayed by 5 days" },
  { label: "Chat", q: "Hi! What can you do?" },
];

export default function AgentStudio() {
  const [question, setQuestion] = useState(EXAMPLES[1].q);
  const [running, setRunning] = useState(false);
  const [path, setPath] = useState<string[]>([]);
  const [status, setStatus] = useState<Record<string, NodeStatus>>({});
  const [trace, setTrace] = useState<Trace[]>([]);
  const [state, setState] = useState<Update>({});
  const [approval, setApproval] = useState<{ threadId: string; action: Action; message: string } | null>(null);
  const [answer, setAnswer] = useState("");
  const [error, setError] = useState("");

  function handle(ev: AgentEvent) {
    if (ev.type === "node") {
      setPath((p) => [...(p.length ? p : ["__start__"]), ev.node]);
      setStatus((s) => {
        const next: Record<string, NodeStatus> = {};
        for (const [k, v] of Object.entries(s)) next[k] = v === "current" ? "done" : v;
        next[ev.node] = "current";
        return next;
      });
      if (ev.trace) setTrace((t) => [...t, ev.trace as Trace]);
      setState((s) => ({ ...s, ...ev.update }));
    } else if (ev.type === "interrupt") {
      setStatus((s) => ({ ...s, human_approval: "waiting" }));
      setApproval({ threadId: ev.thread_id, action: ev.payload.action, message: ev.payload.message });
    } else if (ev.type === "done") {
      setAnswer(ev.answer);
      setPath((p) => [...p, "__end__"]);
      setStatus((s) => Object.fromEntries(Object.entries(s).map(([k, v]) => [k, v === "current" ? "done" : v])));
    } else if (ev.type === "error") {
      setError(ev.message);
    }
  }

  async function run(body: unknown, endpoint: string) {
    setRunning(true);
    setError("");
    try {
      await streamSSE<AgentEvent>(endpoint, body, handle);
    } catch (e) {
      setError(String(e instanceof Error ? e.message : e));
    } finally {
      setRunning(false);
    }
  }

  function start() {
    setPath([]);
    setStatus({});
    setTrace([]);
    setState({});
    setApproval(null);
    setAnswer("");
    run({ question }, "/agent/run");
  }

  function decide(approved: boolean) {
    if (!approval) return;
    const { threadId, action } = approval;
    setApproval(null);
    setStatus((s) => ({ ...s, human_approval: approved ? "done" : "error" }));
    run({ thread_id: threadId, approved, edits: { title: action.title, priority: action.priority } }, "/agent/resume");
  }

  const totalMs = trace.reduce((a, t) => a + t.ms, 0);
  const totalTokens = trace.reduce((a, t) => a + (t.tokens || 0), 0);

  return (
    <div className="mx-auto max-w-7xl space-y-6">
      <header>
        <p className="label">Project 2</p>
        <h1 className="mt-1 text-2xl font-bold text-white">Agent Studio: LangGraph workflow, live</h1>
        <p className="mt-1 max-w-3xl text-sm text-slate-400">
          A router picks a path: document RAG, self-correcting Text-to-SQL, or a write action that pauses for human approval. Every node streams its result, latency and tokens.
        </p>
      </header>

      <div className="card space-y-3">
        <div className="flex gap-2">
          <input className="input" value={question} onChange={(e) => setQuestion(e.target.value)} onKeyDown={(e) => e.key === "Enter" && !running && start()} />
          <button className="btn-primary shrink-0" onClick={start} disabled={running || !question.trim()}>
            {running ? <Loader2 size={16} className="animate-spin" /> : <Play size={16} />} Run agent
          </button>
        </div>
        <div className="flex flex-wrap gap-2">
          {EXAMPLES.map((e) => (
            <button key={e.q} className="chip hover:border-indigo-500" onClick={() => setQuestion(e.q)}>
              <b className="mr-1 text-indigo-300">{e.label}</b> {e.q}
            </button>
          ))}
        </div>
      </div>

      {error && <div className="rounded-lg border border-rose-500/40 bg-rose-500/10 p-3 text-sm text-rose-300">{error}</div>}

      <div className="grid gap-6 xl:grid-cols-[1.1fr_1fr]">
        <div className="card">
          <div className="flex items-center justify-between">
            <h2 className="font-semibold text-white">Execution graph</h2>
            {state.route && <span className="chip">route: {state.route}</span>}
          </div>
          <AgentGraph path={path} status={status} />
        </div>

        <div className="space-y-4">
          {approval && (
            <div className="card border-amber-500/50 bg-amber-500/5">
              <div className="flex items-center gap-2 font-semibold text-amber-300">
                <ShieldAlert size={18} /> Human-in-the-loop approval
              </div>
              <p className="mt-1 text-sm text-slate-400">{approval.message} The graph is paused and its state is saved by the checkpointer.</p>
              <div className="mt-3 space-y-2">
                <label className="block text-xs text-slate-400">
                  Title
                  <input className="input mt-1" value={approval.action.title} onChange={(e) => setApproval({ ...approval, action: { ...approval.action, title: e.target.value } })} />
                </label>
                <label className="block text-xs text-slate-400">
                  Priority
                  <select className="input mt-1" value={approval.action.priority} onChange={(e) => setApproval({ ...approval, action: { ...approval.action, priority: e.target.value } })}>
                    <option value="low">low</option>
                    <option value="medium">medium</option>
                    <option value="high">high</option>
                  </select>
                </label>
                <p className="text-xs text-slate-500">{approval.action.description}</p>
              </div>
              <div className="mt-4 flex gap-2">
                <button className="btn bg-emerald-600 text-white hover:bg-emerald-500" onClick={() => decide(true)}>
                  <Check size={16} /> Approve
                </button>
                <button className="btn bg-rose-600 text-white hover:bg-rose-500" onClick={() => decide(false)}>
                  <X size={16} /> Reject
                </button>
              </div>
            </div>
          )}

          {answer && (
            <div className="card border-indigo-500/40">
              <div className="label">Final answer</div>
              <p className="mt-2 whitespace-pre-wrap leading-relaxed text-slate-200">{answer}</p>
            </div>
          )}

          {state.sql && (
            <div className="card space-y-3">
              <div className="label">Generated SQL {state.sql_error ? <span className="text-rose-400">· {state.sql_error}</span> : <span className="text-emerald-400">· validated</span>}</div>
              <pre className="code whitespace-pre-wrap">{state.sql}</pre>
              {state.columns && state.rows && state.rows.length > 0 && (
                <div className="max-h-64 overflow-auto rounded-lg border border-slate-800">
                  <table className="w-full text-left text-xs">
                    <thead className="sticky top-0 bg-slate-900 text-slate-400">
                      <tr>{state.columns.map((c) => <th key={c} className="px-3 py-2 font-medium">{c}</th>)}</tr>
                    </thead>
                    <tbody>
                      {state.rows.map((r, i) => (
                        <tr key={i} className="border-t border-slate-800 text-slate-300">
                          {r.map((v, j) => <td key={j} className="px-3 py-1.5">{String(v)}</td>)}
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </div>
          )}

          {state.context && (
            <div className="card">
              <div className="label">Retrieved context</div>
              <ul className="mt-2 space-y-1 text-xs text-slate-400">
                {state.context.map((c, i) => (
                  <li key={i}>[{i + 1}] {c.source} › {c.heading} <span className="text-slate-600">(rel {c.score.toFixed(2)})</span></li>
                ))}
              </ul>
            </div>
          )}

          {state.action_result && (
            <div className="card">
              <div className="label">Tool result</div>
              <p className="mt-2 text-sm text-slate-300">{state.action_result}</p>
            </div>
          )}

          <div className="card">
            <div className="flex items-center justify-between">
              <div className="label">Trace</div>
              {trace.length > 0 && <span className="text-xs text-slate-500">{totalMs} ms · {totalTokens} tokens</span>}
            </div>
            {trace.length === 0 ? (
              <p className="mt-2 text-xs text-slate-500">Run the agent to see each step.</p>
            ) : (
              <table className="mt-2 w-full text-left text-xs">
                <tbody>
                  {trace.map((t, i) => (
                    <tr key={i} className="border-t border-slate-800">
                      <td className="py-1.5 pr-2 text-slate-500">{i + 1}</td>
                      <td className="py-1.5 pr-2 font-mono text-indigo-300">{t.node}</td>
                      <td className="py-1.5 pr-2 text-right text-slate-400">{t.ms} ms</td>
                      <td className="py-1.5 pr-2 text-right text-slate-500">{t.tokens || "–"}</td>
                      <td className="py-1.5 text-slate-400">{t.detail}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
