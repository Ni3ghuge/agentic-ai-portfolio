"use client";

import { useEffect, useState } from "react";
import { Loader2, RotateCcw, Send, Wrench } from "lucide-react";
import { getJSON, streamSSE } from "@/lib/sse";

type Tool = { name: string; description: string; args: Record<string, { type?: string }> };
type Call = { id: string; name: string; args: Record<string, unknown>; ok?: boolean; ms?: number; output?: string };
type Turn = { question: string; calls: Call[]; answer?: string; tokens?: number; error?: string };
type ToolEvent =
  | { type: "start"; thread_id: string }
  | { type: "tool_call"; id: string; name: string; args: Record<string, unknown> }
  | { type: "tool_result"; id: string; ok: boolean; ms: number; output: string }
  | { type: "done"; answer: string; tokens: number }
  | { type: "error"; message: string };

const EXAMPLES = [
  "Order 1042: what is its status, and can the customer still return it?",
  "Which city had the highest revenue in 2026?",
  "What did I just ask you?",
];

export default function ToolCalling() {
  const [tools, setTools] = useState<Tool[]>([]);
  const [turns, setTurns] = useState<Turn[]>([]);
  const [threadId, setThreadId] = useState<string | null>(null);
  const [message, setMessage] = useState(EXAMPLES[0]);
  const [running, setRunning] = useState(false);

  useEffect(() => {
    getJSON<{ tools: Tool[] }>("/tools").then((r) => setTools(r.tools)).catch(() => setTools([]));
  }, []);

  async function send() {
    const updateLast = (change: (t: Turn) => Turn) => setTurns((all) => [...all.slice(0, -1), change(all[all.length - 1])]);

    setTurns((all) => [...all, { question: message, calls: [] }]);
    setMessage("");
    setRunning(true);
    try {
      await streamSSE<ToolEvent>("/tools/chat", { message, thread_id: threadId }, (ev) => {
        if (ev.type === "start") setThreadId(ev.thread_id);
        else if (ev.type === "tool_call") updateLast((t) => ({ ...t, calls: [...t.calls, { id: ev.id, name: ev.name, args: ev.args }] }));
        else if (ev.type === "tool_result")
          updateLast((t) => ({ ...t, calls: t.calls.map((c) => (c.id === ev.id ? { ...c, ok: ev.ok, ms: ev.ms, output: ev.output } : c)) }));
        else if (ev.type === "done") updateLast((t) => ({ ...t, answer: ev.answer, tokens: ev.tokens }));
        else updateLast((t) => ({ ...t, error: ev.message }));
      });
    } catch (e) {
      updateLast((t) => ({ ...t, error: String(e instanceof Error ? e.message : e) }));
    } finally {
      setRunning(false);
    }
  }

  function newChat() {
    setTurns([]);
    setThreadId(null);
  }

  return (
    <div className="mx-auto max-w-7xl space-y-6">
      <header className="flex items-start justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold text-white">Tool Calling</h1>
          <p className="mt-1 max-w-3xl text-sm text-slate-400">
            In Agent Studio, code decides the path. Here the LLM chooses which tools to call, reads the results, and decides what to do next. The chat remembers earlier messages.
          </p>
        </div>
        <button className="btn-ghost shrink-0" onClick={newChat} disabled={running || turns.length === 0}>
          <RotateCcw size={16} /> New chat
        </button>
      </header>

      <div className="grid gap-6 xl:grid-cols-[1.6fr_1fr]">
        <div className="min-w-0 space-y-4">
          {turns.map((t, i) => (
            <div key={i} className="card space-y-3">
              <p className="font-medium text-white">{t.question}</p>
              {t.calls.map((c) => (
                <details key={c.id} className="rounded-lg border border-slate-800 bg-slate-950 p-3 text-xs">
                  <summary className="cursor-pointer break-words">
                    <span className="font-mono text-indigo-300">{c.name}</span>{" "}
                    <span className="font-mono text-slate-400">{JSON.stringify(c.args)}</span>{" "}
                    {c.ok === undefined ? (
                      <span className="text-slate-500">running…</span>
                    ) : (
                      <span className={c.ok ? "text-emerald-400" : "text-rose-400"}>{c.ok ? "ok" : "error"} · {c.ms} ms</span>
                    )}
                  </summary>
                  {c.output && <pre className="mt-3 max-h-60 overflow-auto whitespace-pre-wrap break-words text-slate-300">{c.output}</pre>}
                </details>
              ))}
              {t.error && <p className="text-sm text-rose-300">{t.error}</p>}
              {t.answer ? (
                <div>
                  <p className="whitespace-pre-wrap leading-relaxed text-slate-200">{t.answer}</p>
                  <p className="mt-2 text-xs text-slate-500">{t.calls.length} tool calls · {t.tokens} tokens</p>
                </div>
              ) : (
                !t.error && <p className="flex items-center gap-2 text-sm text-slate-500"><Loader2 size={14} className="animate-spin" /> Thinking…</p>
              )}
            </div>
          ))}

          <form
            className="card space-y-3"
            onSubmit={(e) => {
              e.preventDefault();
              if (!running && message.trim()) send();
            }}
          >
            <div className="flex gap-2">
              <input className="input" aria-label="Message" placeholder="Ask about an order, a policy or sales" maxLength={1000} value={message} onChange={(e) => setMessage(e.target.value)} />
              <button className="btn-primary shrink-0" type="submit" disabled={running || !message.trim()}>
                {running ? <Loader2 size={16} className="animate-spin" /> : <Send size={16} />} Send
              </button>
            </div>
            <div className="flex flex-wrap gap-2">
              {EXAMPLES.map((q) => (
                <button key={q} type="button" className="chip text-left hover:border-indigo-500" onClick={() => setMessage(q)}>{q}</button>
              ))}
            </div>
          </form>
        </div>

        <aside className="card h-fit min-w-0">
          <h2 className="font-semibold text-white">What the LLM can use</h2>
          <p className="mt-1 text-xs text-slate-400">It sees only these names, descriptions and arguments. All tools are read-only.</p>
          <ul className="mt-4 space-y-4">
            {tools.map((t) => (
              <li key={t.name}>
                <div className="flex items-start gap-2 font-mono text-xs text-indigo-300">
                  <Wrench size={14} className="mt-0.5 shrink-0" />
                  <span className="break-words">{t.name}({Object.entries(t.args).map(([k, v]) => `${k}: ${v.type ?? "any"}`).join(", ")})</span>
                </div>
                <p className="mt-1 text-xs text-slate-400">{t.description.split("\nSchema:")[0]}</p>
              </li>
            ))}
          </ul>
        </aside>
      </div>
    </div>
  );
}
