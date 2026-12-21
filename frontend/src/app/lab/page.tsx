"use client";

import { useEffect, useState } from "react";
import { Loader2, Play, RotateCcw } from "lucide-react";
import { CHUNKING, DEFAULTS, describe, EMBEDDING, FUSION, QUERY, RETRIEVAL, type LabConfig } from "@/lib/lab";
import { streamSSE } from "@/lib/sse";

type Metrics = { recall_at_1: number; context_recall: number; context_precision: number; mrr: number };
type Case = { id: string; question: string; evidence: string[]; recall: number; top: { source: string; text: string }[] };
type Chunk = { source: string; heading: string; text: string };
type Summary = { metrics: Metrics; ms: number; context_words: number; chunk_count: number; avg_words: number; chunks: Chunk[] };
type Answer = { question: string; answer: string; score: number | null; claims: { claim: string; supported: boolean }[] };
type Faith = { faithfulness: number | null; answered: number; total: number; tokens: number; answers: Answer[] };
type Run = Summary & { id: number; cfg: LabConfig; cases: Case[]; faith?: Faith };
type RunEvent = { type: "start"; total: number } | ({ type: "case" } & Case) | ({ type: "done" } & Summary) | { type: "error"; message: string };
type FaithEvent =
  | { type: "start"; total: number }
  | ({ type: "answer" } & Answer)
  | ({ type: "done" } & Omit<Faith, "answers">)
  | { type: "error"; message: string };

const METRICS: { key: keyof Metrics; name: string; help: string }[] = [
  { key: "context_recall", name: "Context recall", help: "How much of the needed evidence is in the top K? Same as Recall@K." },
  { key: "context_precision", name: "Context precision", help: "Are useful chunks ranked above useless ones?" },
  { key: "recall_at_1", name: "Recall@1", help: "Is the first chunk useful?" },
  { key: "mrr", name: "MRR", help: "How high is the first useful chunk? 1.00 means always first." },
];
const STORAGE_KEY = "rag-lab-runs";
const MAX_RUNS = 12;

const show = (key: keyof Metrics, v: number) => (key === "mrr" ? v.toFixed(2) : `${Math.round(v * 100)}%`);

function Delta({ metric, value, base }: { metric: keyof Metrics; value: number; base: number }) {
  const diff = metric === "mrr" ? Math.round((value - base) * 100) / 100 : Math.round(value * 100) - Math.round(base * 100);
  if (diff === 0) return <span className="text-slate-500"> =</span>;
  return <span className={diff > 0 ? "text-emerald-400" : "text-rose-400"}> {diff > 0 ? "+" : "−"}{metric === "mrr" ? Math.abs(diff).toFixed(2) : Math.abs(diff)}</span>;
}

function Select<T extends string>(props: { label: string; value: T; options: { value: T; label: string; why: string }[]; onChange: (v: T) => void }) {
  return (
    <label className="block text-xs text-slate-400">
      {props.label}
      <select className="input mt-1" value={props.value} onChange={(e) => props.onChange(e.target.value as T)}>
        {props.options.map((o) => <option key={o.value} value={o.value}>{o.label}</option>)}
      </select>
      <span className="mt-1 block text-slate-500">{props.options.find((o) => o.value === props.value)?.why}</span>
    </label>
  );
}

function Slider(props: { label: string; value: number; min: number; max: number; step: number; disabled?: boolean; onChange: (v: number) => void }) {
  return (
    <label className={`block text-xs text-slate-400 ${props.disabled ? "opacity-40" : ""}`}>
      <span className="flex justify-between">{props.label} <b className="tabular-nums text-slate-200">{props.value}</b></span>
      <input type="range" className="mt-1 w-full accent-indigo-500" value={props.value} min={props.min} max={props.max} step={props.step} disabled={props.disabled} onChange={(e) => props.onChange(Number(e.target.value))} />
    </label>
  );
}

function Toggle(props: { label: string; hint: string; checked: boolean; onChange: (v: boolean) => void }) {
  return (
    <label className="flex items-start gap-2 text-xs text-slate-300">
      <input type="checkbox" className="mt-0.5 accent-indigo-500" checked={props.checked} onChange={(e) => props.onChange(e.target.checked)} />
      <span>{props.label}<span className="block text-slate-500">{props.hint}</span></span>
    </label>
  );
}

export default function Lab() {
  const [cfg, setCfg] = useState<LabConfig>(DEFAULTS);
  const [runs, setRuns] = useState<Run[]>([]);
  const [baseId, setBaseId] = useState<number | null>(null);
  const [selectedId, setSelectedId] = useState<number | null>(null);
  const [busy, setBusy] = useState<"run" | "faith" | null>(null);
  const [progress, setProgress] = useState("");
  const [error, setError] = useState("");
  const [doc, setDoc] = useState("");

  // Keep the history when the presenter visits another page and comes back.
  useEffect(() => {
    const saved = JSON.parse(sessionStorage.getItem(STORAGE_KEY) ?? "[]") as Run[];
    if (saved.length) {
      setRuns(saved);
      setBaseId(saved[0].id);
      setSelectedId(saved[saved.length - 1].id);
    }
  }, []);

  function save(next: Run[]) {
    setRuns(next);
    try {
      sessionStorage.setItem(STORAGE_KEY, JSON.stringify(next));
    } catch {
      // Storage is full: the history still works until the page is left.
    }
  }

  const set = <K extends keyof LabConfig>(key: K, value: LabConfig[K]) =>
    setCfg((c) => {
      const next = { ...c, [key]: value };
      return { ...next, overlap: Math.min(next.overlap, next.chunk_size - 10) };
    });

  const base = runs.find((r) => r.id === baseId);
  const selected = runs.find((r) => r.id === selectedId);

  async function run() {
    setBusy("run");
    setError("");
    setProgress("Building the index…");
    const cases: Case[] = [];
    let total = 0;
    try {
      await streamSSE<RunEvent>("/lab/run", cfg, (ev) => {
        if (ev.type === "start") total = ev.total;
        else if (ev.type === "case") {
          cases.push(ev);
          setProgress(`Question ${cases.length} of ${total}`);
        } else if (ev.type === "done") {
          const id = Date.now();
          const added: Run = { ...ev, id, cfg, cases };
          // The baseline always stays; the oldest other runs are dropped first.
          const others = runs.filter((r) => r.id !== baseId).slice(-(MAX_RUNS - 2));
          save(base ? [base, ...others, added] : [added]);
          if (!base) setBaseId(id);
          setSelectedId(id);
        } else setError(ev.message);
      });
    } catch (e) {
      setError(String(e instanceof Error ? e.message : e));
    } finally {
      setBusy(null);
    }
  }

  async function checkFaithfulness(target: Run) {
    setBusy("faith");
    setError("");
    setProgress("Writing answers…");
    const answers: Answer[] = [];
    let total = 0;
    try {
      await streamSSE<FaithEvent>("/lab/faithfulness", target.cfg, (ev) => {
        if (ev.type === "start") total = ev.total;
        else if (ev.type === "answer") {
          answers.push(ev);
          setProgress(`Answer ${answers.length} of ${total}`);
        } else if (ev.type === "done") save(runs.map((r) => (r.id === target.id ? { ...r, faith: { ...ev, answers } } : r)));
        else setError(ev.message);
      });
    } catch (e) {
      setError(String(e instanceof Error ? e.message : e));
    } finally {
      setBusy(null);
    }
  }

  function clear() {
    save([]);
    setBaseId(null);
    setSelectedId(null);
  }

  const isBase = selected && base && selected.id === base.id;
  const baseRecall = new Map(base?.cases.map((c) => [c.id, c.recall]));
  const changeOf = (c: Case) => (isBase ? 0 : c.recall - (baseRecall.get(c.id) ?? c.recall));
  const better = selected?.cases.filter((c) => changeOf(c) > 0).length ?? 0;
  const worse = selected?.cases.filter((c) => changeOf(c) < 0).length ?? 0;
  const sorted = [...(selected?.cases ?? [])].sort((a, b) => Math.abs(changeOf(b)) - Math.abs(changeOf(a)) || a.recall - b.recall);
  const docs = [...new Set(selected?.chunks.map((c) => c.source))];
  const shownDoc = docs.includes(doc) ? doc : docs[0];
  const shownChunks = selected?.chunks.filter((c) => c.source === shownDoc) ?? [];

  return (
    <div className="mx-auto max-w-7xl space-y-6">
      <header>
        <h1 className="text-2xl font-bold text-white">RAG Experiment Lab</h1>
        <p className="mt-1 max-w-3xl text-sm text-slate-400">
          Change one setting, run it, and compare with the baseline. Every run searches the same 6 documents with the same 31 questions, and each question has a known evidence sentence.
        </p>
      </header>

      <div className="grid gap-6 xl:grid-cols-[320px_minmax(0,1fr)]">
        <div className="card h-fit space-y-5">
          <Select label="Chunking" value={cfg.chunking} options={CHUNKING} onChange={(v) => set("chunking", v)} />
          <Slider label="Chunk size (words)" value={cfg.chunk_size} min={40} max={300} step={10} disabled={cfg.chunking === "agentic"} onChange={(v) => set("chunk_size", v)} />
          <Slider label="Overlap (words)" value={cfg.overlap} min={0} max={100} step={10} disabled={cfg.chunking === "agentic" || cfg.chunking === "semantic"} onChange={(v) => set("overlap", v)} />
          <Toggle label="Add heading to each chunk" hint="Gives a small chunk its context back." checked={cfg.add_heading} onChange={(v) => set("add_heading", v)} />
          <hr className="border-slate-800" />
          <Select label="Query" value={cfg.query} options={QUERY} onChange={(v) => set("query", v)} />
          <Select label="Retrieval" value={cfg.retrieval} options={RETRIEVAL} onChange={(v) => set("retrieval", v)} />
          {cfg.retrieval === "hybrid" && <Select label="Fusion" value={cfg.fusion} options={FUSION} onChange={(v) => set("fusion", v)} />}
          {cfg.retrieval === "hybrid" && cfg.fusion === "weighted" && (
            <Slider label="Dense weight (rest is keyword)" value={cfg.dense_weight} min={0} max={1} step={0.1} onChange={(v) => set("dense_weight", v)} />
          )}
          {(cfg.retrieval === "dense" || cfg.retrieval === "hybrid") && (
            <Select label="Embedding model" value={cfg.embedding} options={EMBEDDING} onChange={(v) => set("embedding", v)} />
          )}
          <Toggle label="Filter by document" hint="Searches only the correct document, as if the user had picked it." checked={cfg.filter_document} onChange={(v) => set("filter_document", v)} />
          <hr className="border-slate-800" />
          <Toggle label="Reranker" hint="Reads the question and chunk together. More accurate order, much slower." checked={cfg.rerank} onChange={(v) => set("rerank", v)} />
          {cfg.rerank && <Slider label="Chunks to rerank" value={cfg.candidates} min={5} max={30} step={5} onChange={(v) => set("candidates", v)} />}
          <Slider label="Top K (chunks sent to the LLM)" value={cfg.top_k} min={1} max={10} step={1} onChange={(v) => set("top_k", v)} />
          <div className="flex gap-2">
            <button className="btn-primary flex-1 justify-center" onClick={run} disabled={busy !== null}>
              {busy === "run" ? <Loader2 size={16} className="animate-spin" /> : <Play size={16} />} Run experiment
            </button>
            <button className="btn-ghost" onClick={() => setCfg(DEFAULTS)} disabled={busy !== null} aria-label="Reset settings" title="Reset settings"><RotateCcw size={16} /></button>
          </div>
          <p className="h-4 text-xs text-slate-400" aria-live="polite">{busy ? progress : ""}</p>
        </div>

        <div className="min-w-0 space-y-6">
          {error && <div className="rounded-lg border border-rose-500/40 bg-rose-500/10 p-3 text-sm text-rose-300">{error}</div>}

          <section className="card overflow-x-auto">
            <div className="flex items-center justify-between">
              <h2 className="font-semibold text-white">Results</h2>
              {runs.length > 0 && <button className="text-xs text-slate-400 hover:text-slate-200" onClick={clear} disabled={busy !== null}>Clear all</button>}
            </div>
            {runs.length === 0 ? (
              <p className="mt-2 text-sm text-slate-500">Your first run becomes the baseline. Then change one setting and run again to see its effect.</p>
            ) : (
              <table className="mt-3 w-full min-w-[720px] text-left text-sm">
                <thead className="text-xs text-slate-400">
                  <tr>
                    <th className="py-2 pr-3 font-medium">Setup</th>
                    {METRICS.map((m) => <th key={m.key} className="py-2 pr-3 text-right font-medium" title={m.help}>{m.name}</th>)}
                    <th className="py-2 pr-3 text-right font-medium" title="Share of claims in the answers that the retrieved text supports.">Faithfulness</th>
                    <th className="py-2 pr-3 text-right font-medium" title="Typical search time for one question. LLM query rewriting is not included.">Search time</th>
                    <th className="py-2 text-right font-medium" title="Average words sent to the LLM. More words cost more.">Words sent</th>
                  </tr>
                </thead>
                <tbody>
                  {runs.map((r) => (
                    <tr key={r.id} className={`border-t border-slate-800 align-top tabular-nums ${r.id === selectedId ? "bg-indigo-500/10" : ""}`}>
                      <td className="py-2 pl-2 pr-3">
                        <button className="text-left text-slate-200 hover:text-indigo-300" onClick={() => setSelectedId(r.id)}>{describe(r.cfg)}</button>
                        {r.id === baseId ? (
                          <span className="block text-xs text-indigo-300">Baseline</span>
                        ) : (
                          <button className="block text-xs text-slate-500 hover:text-slate-300" onClick={() => setBaseId(r.id)}>Use as baseline</button>
                        )}
                      </td>
                      {METRICS.map((m) => (
                        <td key={m.key} className="whitespace-nowrap py-2 pr-3 text-right text-slate-200">
                          {show(m.key, r.metrics[m.key])}
                          {base && r.id !== baseId && <Delta metric={m.key} value={r.metrics[m.key]} base={base.metrics[m.key]} />}
                        </td>
                      ))}
                      <td className="py-2 pr-3 text-right text-slate-200">{r.faith ? (r.faith.faithfulness === null ? "no answers" : `${Math.round(r.faith.faithfulness * 100)}%`) : "–"}</td>
                      <td className="whitespace-nowrap py-2 pr-3 text-right text-slate-400">{r.ms} ms</td>
                      <td className="py-2 pr-2 text-right text-slate-400">{r.context_words}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            )}
          </section>

          {selected && (
            <>
              <section className="card">
                <h2 className="font-semibold text-white">Questions</h2>
                <p className="mt-1 text-xs text-slate-400">
                  {isBase ? "This is the baseline. Failed questions are listed first." : `Compared with the baseline: ${better} better, ${worse} worse, ${selected.cases.length - better - worse} the same.`} Open one to see what was retrieved.
                </p>
                <div className="mt-3 max-h-96 space-y-1 overflow-y-auto">
                  {sorted.map((c) => {
                    const change = changeOf(c);
                    return (
                      <details key={c.id} className="rounded-lg border border-slate-800 px-3 py-2 text-xs">
                        <summary className="cursor-pointer text-slate-300">
                          <span className={c.recall === 1 ? "text-emerald-400" : c.recall > 0 ? "text-amber-300" : "text-rose-400"}>{c.recall === 1 ? "found" : c.recall > 0 ? "partly found" : "missed"}</span>
                          {change !== 0 && <b className={change > 0 ? "text-emerald-400" : "text-rose-400"}> ({change > 0 ? "better" : "worse"})</b>} {c.question}
                        </summary>
                        <p className="mt-2 text-slate-400">Needed: {c.evidence.join(" + ")}</p>
                        <ol className="mt-2 space-y-2">
                          {c.top.map((t, i) => (
                            <li key={i} className={`border-l-2 pl-2 ${c.evidence.some((e) => t.text.includes(e)) ? "border-emerald-500 text-slate-200" : "border-slate-700 text-slate-500"}`}>
                              {i + 1}. {t.source}: {t.text}
                            </li>
                          ))}
                        </ol>
                      </details>
                    );
                  })}
                </div>
              </section>

              <section className="card">
                <div className="flex flex-wrap items-center justify-between gap-3">
                  <h2 className="font-semibold text-white">Answer faithfulness</h2>
                  <button className="btn-ghost" onClick={() => checkFaithfulness(selected)} disabled={busy !== null}>
                    {busy === "faith" && <Loader2 size={16} className="animate-spin" />} {selected.faith ? "Check again" : "Check answers"}
                  </button>
                </div>
                <p className="mt-1 text-xs text-slate-400">
                  {busy === "faith" ? progress : "The LLM answers 5 of the questions. A second LLM call splits each answer into claims and checks them against the retrieved text."}
                </p>
                {selected.faith && (
                  <>
                    <p className="mt-3 text-sm text-slate-300">{selected.faith.answered} of {selected.faith.total} answered, about {selected.faith.tokens} tokens per answer. Faithful does not mean complete: compare it with context recall.</p>
                    <div className="mt-3 space-y-1">
                      {selected.faith.answers.map((a) => (
                        <details key={a.question} className="rounded-lg border border-slate-800 px-3 py-2 text-xs">
                          <summary className="cursor-pointer text-slate-300"><b className="tabular-nums">{a.score === null ? "declined" : `${Math.round(a.score * 100)}%`}</b> {a.question}</summary>
                          <p className="mt-2 text-slate-200">{a.answer}</p>
                          <ul className="mt-2 space-y-1">
                            {a.claims.map((c, i) => <li key={i} className={c.supported ? "text-emerald-400" : "text-rose-400"}>{c.supported ? "Supported" : "Not supported"}: <span className="text-slate-400">{c.claim}</span></li>)}
                          </ul>
                        </details>
                      ))}
                    </div>
                  </>
                )}
              </section>

              <section className="card">
                <div className="flex flex-wrap items-center justify-between gap-3">
                  <div>
                    <h2 className="font-semibold text-white">How the text was split</h2>
                    <p className="mt-1 text-xs text-slate-400">{selected.chunk_count} chunks in total, {selected.avg_words} words on average.</p>
                  </div>
                  <select aria-label="Document" className="input w-auto" value={shownDoc} onChange={(e) => setDoc(e.target.value)}>
                    {docs.map((d) => <option key={d}>{d}</option>)}
                  </select>
                </div>
                <ol className="mt-3 max-h-96 space-y-2 overflow-y-auto">
                  {shownChunks.map((c, i) => (
                    <li key={i} className="rounded-lg border border-slate-800 bg-slate-950 p-3 text-xs">
                      <span className="text-indigo-300">{i + 1}. {c.heading}</span> <span className="text-slate-500">({c.text.split(" ").length} words)</span>
                      <p className="mt-1 text-slate-300">{c.text}</p>
                    </li>
                  ))}
                </ol>
              </section>
            </>
          )}
        </div>
      </div>
    </div>
  );
}
