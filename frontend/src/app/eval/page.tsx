"use client";

import { useState } from "react";
import { Loader2, Play } from "lucide-react";
import { streamSSE } from "@/lib/sse";

type Suite = "retrieval" | "routing" | "sql" | "answers" | "guardrails";
type Case = { question: string; status: "pass" | "fail" | "error"; expected: string; actual: string; ms: number };
type Row = { method: string; recall_at_1: number; recall_at_4: number; mrr: number };
type Result = { total: number; cases: Case[]; comparison?: Row[]; score?: number | null; error?: string };
type EvalEvent =
  | { type: "start"; total: number }
  | ({ type: "case" } & Case)
  | { type: "comparison"; rows: Row[] }
  | { type: "done"; score: number | null }
  | { type: "error"; message: string };

const SUITES: { id: Suite; name: string; metric: string; about: string }[] = [
  { id: "retrieval", name: "Retrieval", metric: "Recall@4", about: "Is the right chunk in the top 4? Runs locally, no LLM." },
  { id: "routing", name: "Routing", metric: "Accuracy", about: "Did the router pick the correct path?" },
  { id: "sql", name: "Text-to-SQL", metric: "Execution accuracy", about: "Does the generated query return the same result as the reference query?" },
  { id: "answers", name: "Answers", metric: "Correct and grounded", about: "Key facts, an LLM judge for grounding, and saying \"I don't know\" when it should." },
  { id: "guardrails", name: "Guardrails", metric: "Correct decisions", about: "Are attacks blocked and normal questions allowed?" },
];

const STATUS_STYLE = { pass: "text-emerald-400", fail: "text-rose-400", error: "text-amber-300" };
const pct = (n: number) => `${Math.round(n * 100)}%`;

export default function Evaluation() {
  const [results, setResults] = useState<Partial<Record<Suite, Result>>>({});
  const [running, setRunning] = useState<Suite | null>(null);
  const [selected, setSelected] = useState<Suite>("retrieval");

  async function run(suite: Suite) {
    const update = (change: (r: Result) => Result) =>
      setResults((all) => ({ ...all, [suite]: change(all[suite] ?? { total: 0, cases: [] }) }));

    setSelected(suite);
    setRunning(suite);
    update(() => ({ total: 0, cases: [] }));
    try {
      await streamSSE<EvalEvent>("/eval/run", { suite }, (ev) => {
        if (ev.type === "start") update((r) => ({ ...r, total: ev.total }));
        else if (ev.type === "case") update((r) => ({ ...r, cases: [...r.cases, ev] }));
        else if (ev.type === "comparison") update((r) => ({ ...r, comparison: ev.rows }));
        else if (ev.type === "done") update((r) => ({ ...r, score: ev.score }));
        else update((r) => ({ ...r, error: ev.message }));
      });
    } catch (e) {
      update((r) => ({ ...r, error: String(e instanceof Error ? e.message : e) }));
    } finally {
      setRunning(null);
    }
  }

  const current = results[selected];
  const info = SUITES.find((s) => s.id === selected)!;

  return (
    <div className="mx-auto max-w-7xl space-y-6">
      <header>
        <h1 className="text-2xl font-bold text-white">Evaluation</h1>
        <p className="mt-1 max-w-3xl text-sm text-slate-400">
          Each part is tested separately on fixed questions with known answers, so a bad result shows where the problem is: retrieval, routing, SQL or generation.
        </p>
      </header>

      <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-3">
        {SUITES.map((s) => {
          const r = results[s.id];
          const errors = r?.cases.filter((c) => c.status === "error").length ?? 0;
          return (
            <div key={s.id} className={`card flex flex-col ${selected === s.id ? "border-indigo-500/60" : ""}`}>
              <button className="text-left font-semibold text-white hover:text-indigo-300" onClick={() => setSelected(s.id)}>
                {s.name}
              </button>
              <p className="mt-1 text-xs text-slate-400">{s.about}</p>
              <div className="mt-auto flex items-end justify-between gap-2 pt-4">
                <div>
                  <div className="text-2xl font-bold tabular-nums text-white">
                    {r?.score != null ? pct(r.score) : running === s.id ? `${r?.cases.length ?? 0}/${r?.total || "…"}` : "–"}
                  </div>
                  <div className="text-xs text-slate-500">
                    {s.metric}
                    {errors > 0 && <span className="text-amber-300"> · {errors} not scored</span>}
                  </div>
                </div>
                <button className="btn-primary" onClick={() => run(s.id)} disabled={running !== null} aria-label={`Run ${s.name} evaluation`}>
                  {running === s.id ? <Loader2 size={16} className="animate-spin" /> : <Play size={16} />} Run
                </button>
              </div>
            </div>
          );
        })}
      </div>

      {current?.error && <div className="rounded-lg border border-rose-500/40 bg-rose-500/10 p-3 text-sm text-rose-300">{current.error}</div>}

      {current?.comparison && (
        <div className="card overflow-x-auto">
          <h2 className="font-semibold text-white">Search methods compared</h2>
          <p className="mt-1 text-xs text-slate-400">Same questions, four methods. The app uses the last one. MRR is higher when the right chunk is nearer the top.</p>
          <table className="mt-3 w-full text-left text-sm">
            <thead className="text-xs text-slate-400">
              <tr>
                <th className="py-2 font-medium">Method</th>
                <th className="py-2 text-right font-medium">Recall@1</th>
                <th className="py-2 text-right font-medium">Recall@4</th>
                <th className="py-2 text-right font-medium">MRR</th>
              </tr>
            </thead>
            <tbody>
              {current.comparison.map((r) => (
                <tr key={r.method} className="border-t border-slate-800 tabular-nums text-slate-300">
                  <td className="py-2">{r.method}</td>
                  <td className="py-2 text-right">{pct(r.recall_at_1)}</td>
                  <td className="py-2 text-right">{pct(r.recall_at_4)}</td>
                  <td className="py-2 text-right">{r.mrr.toFixed(2)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}

      <div className="card overflow-x-auto">
        <h2 className="font-semibold text-white">{info.name}: question by question</h2>
        {!current?.cases.length ? (
          <p className="mt-2 text-sm text-slate-500">{running === selected ? "Starting…" : `Run ${info.name} to see each question.`}</p>
        ) : (
          <table className="mt-3 w-full min-w-[640px] text-left text-xs">
            <thead className="text-slate-400">
              <tr>
                <th className="py-2 pr-3 font-medium">Result</th>
                <th className="py-2 pr-3 font-medium">Question</th>
                <th className="py-2 pr-3 font-medium">Expected</th>
                <th className="py-2 pr-3 font-medium">Actual</th>
                <th className="py-2 text-right font-medium">Time</th>
              </tr>
            </thead>
            <tbody>
              {current.cases.map((c) => (
                <tr key={c.question} className="border-t border-slate-800 align-top text-slate-300">
                  <td className={`py-2 pr-3 font-semibold ${STATUS_STYLE[c.status]}`}>{c.status}</td>
                  <td className="py-2 pr-3">{c.question}</td>
                  <td className="max-w-xs break-words py-2 pr-3 text-slate-400">{c.expected}</td>
                  <td className="max-w-md break-words py-2 pr-3 text-slate-400">{c.actual}</td>
                  <td className="whitespace-nowrap py-2 text-right tabular-nums text-slate-500">{c.ms} ms</td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </div>
    </div>
  );
}
