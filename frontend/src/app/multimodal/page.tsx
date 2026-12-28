"use client";

import { useCallback, useEffect, useState } from "react";
import { Check, Copy, FileImage, FileText, Image as ImageIcon, Loader2, Play, RotateCcw, Table2, Upload, X } from "lucide-react";
import {
  BASELINE, CHUNKING, DEFAULTS, describe, EMBEDDING, GENERATOR, IMAGE_EMBEDDING, IMAGES, indexesFor, JUDGE, PARSING, PRESETS, RERANKER,
  RETRIEVAL, TYPES, VECTOR_DB,
  type Availability, type Board, type BoardRow, type MMConfig, type MMDoc, type Option, type RunResult,
} from "@/lib/multimodal";
import { API, getJSON } from "@/lib/sse";

type Off = Record<string, Record<string, string>>;
type Outcome = { result?: RunResult; error?: string; loading?: boolean };

async function postJSON<T>(path: string, body: unknown): Promise<T> {
  const res = await fetch(`${API}${path}`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(typeof data.detail === "string" ? data.detail : JSON.stringify(data.detail ?? res.statusText));
  return data as T;
}

// ------------------------------------------------------------------ controls
const RUNS_LABEL = { local: "local · free", api: "API", key: "needs key" } as const;
const GROUPS = [
  { cloud: undefined, label: "Open source and APIs" },
  { cloud: "azure", label: "Azure AI Foundry" },
  { cloud: "aws", label: "AWS" },
] as const;
const CLOUD_LABEL = { azure: "Azure", aws: "AWS" } as const;

function Badge({ o }: { o?: Option }) {
  if (!o) return null;
  const colour = o.runs === "local" ? "border-emerald-700 text-emerald-300" : o.runs === "api" ? "border-sky-700 text-sky-300" : "border-amber-600 text-amber-300";
  return (
    <span className="mt-1 flex flex-wrap gap-1">
      {o.cloud && <span className={`chip ${o.cloud === "azure" ? "border-blue-500 text-blue-300" : "border-orange-500 text-orange-300"}`}>{CLOUD_LABEL[o.cloud]}</span>}
      <span className={`chip ${colour}`}>{RUNS_LABEL[o.runs]}</span>
      {o.key && <span className="chip font-mono">{o.key}</span>}
      {o.heavy && <span className="chip border-rose-700 text-rose-300" title="Needs 0.5-1 GB RAM">heavy</span>}
    </span>
  );
}

function Pick(props: { id: string; label: string; value: string; options: Option[]; off?: Record<string, string>; badge?: boolean; onChange: (v: string) => void }) {
  const current = props.options.find((o) => o.value === props.value);
  const reason = props.off?.[props.value];
  return (
    <label className="block text-xs text-slate-400" htmlFor={props.id}>
      {props.label}
      <select id={props.id} className="input mt-1" value={props.value} onChange={(e) => props.onChange(e.target.value)}>
        {GROUPS.map((g) => {
          const items = props.options.filter((o) => o.cloud === g.cloud);
          if (!items.length) return null;
          const options = items.map((o) => (
            <option key={o.value} value={o.value} disabled={!!props.off?.[o.value]}>
              {o.label}{props.off?.[o.value] ? " (not available here)" : o.runs === "key" ? " (needs key)" : ""}
            </option>
          ));
          return props.options.some((o) => o.cloud) ? <optgroup key={g.label} label={g.label}>{options}</optgroup> : options;
        })}
      </select>
      <span className="mt-1 block text-slate-500">{current?.why}</span>
      {reason && <span className="mt-1 block text-amber-300">{reason}</span>}
      {props.badge !== false && <Badge o={current} />}
    </label>
  );
}

function Slider(props: { id: string; label: string; value: number; min: number; max: number; step: number; disabled?: boolean; onChange: (v: number) => void }) {
  return (
    <label htmlFor={props.id} className={`block text-xs text-slate-400 ${props.disabled ? "opacity-40" : ""}`}>
      <span className="flex justify-between gap-2">{props.label} <b className="tabular-nums text-slate-200">{props.value}</b></span>
      <input id={props.id} type="range" className="mt-1 w-full accent-indigo-500" value={props.value} min={props.min} max={props.max} step={props.step} disabled={props.disabled} onChange={(e) => props.onChange(Number(e.target.value))} />
    </label>
  );
}

function Checks(props: { id: string; label: string; values: string[]; options: { value: string; label: string; why?: string }[]; off?: Record<string, string>; onChange: (v: string[]) => void }) {
  const toggle = (v: string) => props.onChange(props.values.includes(v) ? props.values.filter((x) => x !== v) : [...props.values, v]);
  return (
    <fieldset className="text-xs text-slate-400">
      <legend>{props.label}</legend>
      <div className="mt-1 space-y-1.5">
        {props.options.map((o) => {
          const reason = props.off?.[o.value];
          return (
            <label key={o.value} className={`flex items-start gap-2 text-slate-300 ${reason ? "opacity-50" : ""}`} htmlFor={`${props.id}-${o.value}`}>
              <input id={`${props.id}-${o.value}`} type="checkbox" className="mt-0.5 accent-indigo-500" checked={props.values.includes(o.value)} disabled={!!reason && !props.values.includes(o.value)} onChange={() => toggle(o.value)} />
              <span>{o.label}{o.why && <span className="block text-slate-500">{o.why}</span>}{reason && <span className="block text-amber-300">{reason}</span>}</span>
            </label>
          );
        })}
      </div>
    </fieldset>
  );
}

function ConfigPanel({ name, cfg, off, onChange }: { name: string; cfg: MMConfig; off: Off; onChange: (c: MMConfig) => void }) {
  const set = <K extends keyof MMConfig>(k: K, v: MMConfig[K]) => {
    const next = { ...cfg, [k]: v };
    onChange({ ...next, overlap: Math.min(next.overlap, next.chunk_size - 10) });
  };
  const id = (s: string) => `${name}-${s}`;
  const sizeOff = ["page", "table", "heading"].includes(cfg.chunking);
  const indexes = indexesFor(cfg.vector_db);
  // A new database may not support the current index: fall back to its default.
  const chooseDb = (db: string) => {
    const ok = indexesFor(db).map((o) => o.value);
    onChange({ ...cfg, vector_db: db, index: ok.includes(cfg.index) ? cfg.index : ok[0] });
  };
  return (
    <div className="space-y-5">
      <div className="flex flex-wrap gap-2" role="group" aria-label={`Presets for setup ${name.toUpperCase()}`}>
        {PRESETS.map((p) => (
          <button key={p.label} className="btn-ghost px-2.5 py-1 text-xs" onClick={() => onChange(p.cfg)}>{p.label}</button>
        ))}
      </div>
      <h3 className="text-sm font-semibold text-white">1 · Read the document</h3>
      <Checks id={id("parsing")} label="Parsing (pick one or more)" values={cfg.parsing} options={PARSING} off={off.parsing} onChange={(v) => set("parsing", v.length ? v : ["pymupdf"])} />
      <Pick id={id("images")} label="Images and charts" value={cfg.images} options={IMAGES} off={off.images} onChange={(v) => set("images", v)} />

      <h3 className="border-t border-slate-800 pt-4 text-sm font-semibold text-white">2 · Split and embed</h3>
      <Pick id={id("chunking")} label="Chunking" value={cfg.chunking} options={CHUNKING} onChange={(v) => set("chunking", v)} />
      <Slider id={id("size")} label="Chunk size (words)" value={cfg.chunk_size} min={50} max={600} step={25} disabled={sizeOff} onChange={(v) => set("chunk_size", v)} />
      <Slider id={id("overlap")} label="Overlap (words)" value={cfg.overlap} min={0} max={150} step={10} disabled={sizeOff || cfg.chunking === "fixed"} onChange={(v) => set("overlap", v)} />
      <label className="flex items-start gap-2 text-xs text-slate-300" htmlFor={id("contextual")}>
        <input id={id("contextual")} type="checkbox" className="mt-0.5 accent-indigo-500" checked={cfg.contextual} onChange={(e) => set("contextual", e.target.checked)} />
        <span>Contextual chunk headers<span className="block text-slate-500">An LLM writes a one-sentence summary of the document once; it is added, with the section and page, to every chunk before embedding. One call per document.</span></span>
      </label>
      <Pick id={id("embedding")} label="Text embedding model" value={cfg.embedding} options={EMBEDDING} off={off.embedding} onChange={(v) => set("embedding", v)} />
      <Pick id={id("image-embedding")} label="Image embedding" value={cfg.image_embedding} options={IMAGE_EMBEDDING} off={off.image_embedding} onChange={(v) => set("image_embedding", v)} />

      <h3 className="border-t border-slate-800 pt-4 text-sm font-semibold text-white">3 · Store and search</h3>
      <Pick id={id("db")} label="Vector database" value={cfg.vector_db} options={VECTOR_DB} off={off.vector_db} onChange={chooseDb} />
      <Pick id={id("index")} label={`Index method (${indexes.length} supported by this database)`} value={cfg.index} options={indexes} badge={false} onChange={(v) => set("index", v)} />
      {cfg.index === "hnsw" && (
        <Slider id={id("ef")} label="efSearch (neighbours checked per query: higher = better recall, slower)" value={cfg.ef_search} min={16} max={256} step={16} onChange={(v) => set("ef_search", v)} />
      )}
      {(cfg.index === "ivf" || cfg.index === "ivf_pq") && (
        <Slider id={id("nprobe")} label="nprobe (clusters searched per query: higher = better recall, slower)" value={cfg.nprobe} min={1} max={64} step={1} onChange={(v) => set("nprobe", v)} />
      )}
      <Pick id={id("retrieval")} label="Retrieval" value={cfg.retrieval} options={RETRIEVAL} off={off.retrieval} onChange={(v) => set("retrieval", v)} />
      <Checks id={id("types")} label="Search only these chunk types" values={cfg.types} options={TYPES} onChange={(v) => set("types", v.length ? v : ["text"])} />
      <Pick id={id("reranker")} label="Reranker" value={cfg.reranker} options={RERANKER} off={off.reranker} onChange={(v) => set("reranker", v)} />
      <Slider id={id("candidates")} label="Chunks to rerank" value={cfg.candidates} min={5} max={50} step={5} disabled={cfg.reranker === "none"} onChange={(v) => set("candidates", v)} />
      <Slider id={id("topk")} label="Top K (chunks sent to the model)" value={cfg.top_k} min={1} max={10} step={1} onChange={(v) => set("top_k", v)} />

      <h3 className="border-t border-slate-800 pt-4 text-sm font-semibold text-white">4 · Answer and grade</h3>
      <Pick id={id("generator")} label="Generation model" value={cfg.generator} options={GENERATOR} off={off.generator} onChange={(v) => set("generator", v)} />
      <Pick id={id("judge")} label="Judge model (faithfulness)" value={cfg.judge} options={JUDGE} off={off.judge} onChange={(v) => set("judge", v)} />
    </div>
  );
}

// ------------------------------------------------------------------ results
const TYPE_ICON = { text: FileText, table: Table2, image: ImageIcon };
const INDEX_STEPS = new Set(["Parse", "Chunk", "Embed chunks", "Build index"]);

function ResultCard({ title, cfg, doc, outcome }: { title: string; cfg: MMConfig; doc: string; outcome: Outcome }) {
  if (outcome.loading) {
    return (
      <section className="card flex min-h-40 items-center justify-center gap-2 text-sm text-slate-400">
        <Loader2 size={16} className="animate-spin" /> {title}: reading, searching and answering… The first run of a setup also builds its index.
      </section>
    );
  }
  if (outcome.error) {
    return <section className="card border-rose-800 text-sm text-rose-200"><h2 className="mb-1 font-semibold text-white">{title}</h2>{outcome.error}</section>;
  }
  const r = outcome.result;
  if (!r) return null;
  const query = r.steps.filter((s) => !INDEX_STEPS.has(s.name));
  const indexing = r.steps.filter((s) => INDEX_STEPS.has(s.name));
  const queryMs = query.reduce((s, x) => s + x.ms, 0);
  const indexMs = indexing.reduce((s, x) => s + (x.first_ms ?? x.ms), 0);
  const cached = indexing.every((s) => s.cached);
  const widest = Math.max(1, ...r.steps.map((s) => s.ms));
  return (
    <section className="card min-w-0 space-y-4">
      <div>
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h2 className="font-semibold text-white">{title}</h2>
          <span className="flex flex-wrap gap-1">
            {r.correct !== null && (
              <span className={`chip ${r.correct ? "border-emerald-600 text-emerald-300" : "border-rose-600 text-rose-300"}`}>{r.correct ? "correct answer" : "wrong or missing answer"}</span>
            )}
            {r.has_key && (
              <span className={`chip ${r.evidence_rank ? "border-emerald-700 text-emerald-300" : "border-rose-700 text-rose-300"}`}>
                {r.evidence_rank ? `evidence found at rank ${r.evidence_rank}` : "evidence not retrieved"}
              </span>
            )}
          </span>
        </div>
        <p className="mt-1 text-xs text-slate-500">{describe(cfg)}</p>
      </div>
      <p className="text-sm leading-relaxed text-slate-100">{r.answer}</p>

      <div className="grid grid-cols-2 gap-3 text-sm sm:grid-cols-4">
        {[
          ["Query time", `${(queryMs / 1000).toFixed(1)} s`],
          ["Tokens", r.tokens.toLocaleString("en-IN")],
          ["Cost (est.)", `$${r.cost.toFixed(4)}`],
          ["Faithfulness", r.faithfulness === null ? "n/a" : `${Math.round(r.faithfulness * 100)}%`],
        ].map(([k, v]) => (
          <div key={k}><div className="text-xs text-slate-500">{k}</div><div className="text-lg font-semibold tabular-nums text-white">{v}</div></div>
        ))}
      </div>

      <div>
        <div className="label">Time per step</div>
        <p className="text-xs text-slate-500">
          Indexing {cached ? `was cached (first build took ${(indexMs / 1000).toFixed(1)} s)` : `took ${(indexMs / 1000).toFixed(1)} s and is now cached`} ·{" "}
          {r.index.chunks} chunks ({Object.entries(r.index.by_kind).map(([k, n]) => `${n} ${k}`).join(", ")}) · {r.index.dim}-dim vectors
          {r.vision.calls + r.vision.cached > 0 && ` · vision: ${r.vision.calls} new, ${r.vision.cached} cached`}
          {r.ann_recall !== null && ` · ANN recall vs exact: ${Math.round(r.ann_recall * 100)}%`}
        </p>
        <div className="mt-2 space-y-1">
          {r.steps.map((s) => (
            <div key={s.name} className="flex items-center gap-2 text-xs">
              <span className="w-24 shrink-0 text-slate-400">{s.name}</span>
              <span className={`h-2 rounded ${s.cached ? "bg-slate-700" : "bg-indigo-500"}`} style={{ width: `${Math.max(1, (s.ms / widest) * 60)}%` }} />
              <span className="tabular-nums text-slate-500">{s.cached ? "cached" : `${s.ms} ms`}</span>
            </div>
          ))}
        </div>
      </div>

      {r.rewrites.length > 0 && (
        <div className="text-xs text-slate-400"><div className="label">Query rewrites</div><ul className="mt-1 list-disc pl-5">{r.rewrites.map((q) => <li key={q}>{q}</li>)}</ul></div>
      )}
      {r.claims.length > 0 && (
        <details className="text-xs text-slate-400">
          <summary className="cursor-pointer">Judge: {r.claims.filter((c) => c.supported).length} of {r.claims.length} claims supported</summary>
          <ul className="mt-1 space-y-1">
            {r.claims.map((c, i) => (
              <li key={i} className="flex gap-1.5">{c.supported ? <Check size={14} className="shrink-0 text-emerald-400" /> : <X size={14} className="shrink-0 text-rose-400" />}{c.claim}</li>
            ))}
          </ul>
        </details>
      )}
      {r.notes.length > 0 && <ul className="list-disc space-y-0.5 pl-5 text-xs text-amber-200/80">{r.notes.map((n) => <li key={n}>{n}</li>)}</ul>}

      <div>
        <div className="label">Retrieved chunks</div>
        <ol className="mt-2 space-y-2">
          {r.hits.map((h, i) => {
            const Icon = TYPE_ICON[h.type] ?? FileText;
            return (
              <li key={i} className="rounded-lg border border-slate-800 bg-slate-950 p-3 text-xs">
                <span className="flex flex-wrap items-center gap-2 text-slate-400">
                  <b className="text-slate-300">[{i + 1}]</b> <Icon size={14} className="text-indigo-300" /> {h.type} · page {h.page} · {h.parser}
                  <b className="tabular-nums text-slate-200">score {h.score.toFixed(2)}</b>
                </span>
                {h.image && (
                  // eslint-disable-next-line @next/next/no-img-element
                  <img src={`${API}/multimodal/image/${doc}/${h.image}`} alt={`Image from page ${h.page}`} className="mt-2 max-h-40 rounded border border-slate-800 bg-white" />
                )}
                <p className="mt-1 whitespace-pre-line text-slate-300">{h.text}</p>
              </li>
            );
          })}
        </ol>
      </div>
    </section>
  );
}

// ------------------------------------------------------------------ leaderboard
function Leaderboard({ onLoad }: { onLoad: (cfg: MMConfig) => void }) {
  const [board, setBoard] = useState<Board | null>(null);
  const [error, setError] = useState("");

  useEffect(() => {
    let stop = false;
    let timer: ReturnType<typeof setTimeout>;
    const load = async () => {
      try {
        const b = await getJSON<Board>("/multimodal/leaderboard");
        if (stop) return;
        setBoard(b);
        if (b.status === "computing") timer = setTimeout(load, 5000);
      } catch (e) {
        if (!stop) setError(String(e));
      }
    };
    load();
    return () => {
      stop = true;
      clearTimeout(timer);
    };
  }, []);

  return (
    <section className="card overflow-x-auto">
      <h2 className="font-semibold text-white">Evaluation leaderboard</h2>
      <p className="mt-1 text-xs text-slate-400">
        Six setups answer all {board?.questions ?? 18} test questions about the 3 sample documents (text, table, chart and scan questions).
        Retrieval is scored against the known evidence page, so it needs no LLM: Recall@{board?.top_k ?? 5} = the evidence is in the top {board?.top_k ?? 5}; MRR = how high the first useful chunk is.
      </p>
      {error && <p className="mt-3 text-sm text-rose-300">{error}</p>}
      {board?.status === "computing" && (
        <p className="mt-3 flex items-center gap-2 text-sm text-slate-400"><Loader2 size={16} className="animate-spin" /> Computing on the server (about a minute the first time, then saved)…</p>
      )}
      {board?.status === "error" && <p className="mt-3 text-sm text-rose-300">{board.message}</p>}
      {board?.rows && (
        <table className="mt-3 w-full min-w-[680px] text-left text-sm">
          <thead className="text-xs text-slate-400">
            <tr>
              <th className="py-2 pr-3 font-medium">Setup</th>
              <th className="py-2 pr-3 text-right font-medium">Recall@{board.top_k}</th>
              <th className="py-2 pr-3 text-right font-medium">MRR</th>
              <th className="py-2 pr-3 text-right font-medium">Search / question</th>
              <th className="py-2 pr-3 text-right font-medium">Chunks</th>
              <th className="py-2 font-medium"><span className="sr-only">Load</span></th>
            </tr>
          </thead>
          <tbody>
            {board.rows.map((r: BoardRow, i) => (
              <tr key={r.setup} className="border-t border-slate-800 tabular-nums">
                <td className="py-2 pr-3 text-slate-200">{i + 1}. {r.setup}{r.skipped && <span className="block text-xs text-amber-300">{r.skipped}</span>}</td>
                <td className="py-2 pr-3 text-right">
                  {r.recall !== undefined && (
                    <span className="inline-flex items-center justify-end gap-2">
                      <span className="hidden h-2 w-16 rounded bg-slate-800 sm:inline-block"><span className="block h-2 rounded bg-emerald-500" style={{ width: `${r.recall * 100}%` }} /></span>
                      {Math.round(r.recall * 100)}%
                    </span>
                  )}
                </td>
                <td className="py-2 pr-3 text-right text-slate-200">{r.mrr?.toFixed(2)}</td>
                <td className="py-2 pr-3 text-right text-slate-400">{r.ms !== undefined && `${r.ms} ms`}</td>
                <td className="py-2 pr-3 text-right text-slate-400">{r.chunks}</td>
                <td className="py-2 text-right">
                  {r.config && <button className="btn-ghost px-2 py-1 text-xs" onClick={() => onLoad({ ...DEFAULTS, ...r.config })}>Load into A</button>}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
      <p className="mt-3 text-xs text-slate-500">
        What to say in an interview: tables (pdfplumber), OCR for scans and vision captions for charts each add recall; the reranker moves the right chunk to the top (MRR);
        an approximate IVF-PQ index searching one cluster loses some recall for speed and memory.
        {board?.computed_at && ` Computed ${board.computed_at}.`}
      </p>
    </section>
  );
}

// ------------------------------------------------------------------ page
export default function MultimodalLab() {
  const [a, setA] = useState<MMConfig>(DEFAULTS);
  const [b, setB] = useState<MMConfig>(BASELINE);
  const [compare, setCompare] = useState(true);
  const [docs, setDocs] = useState<MMDoc[]>([]);
  const [doc, setDoc] = useState("sales");
  const [question, setQuestion] = useState("");
  const [off, setOff] = useState<Off>({});
  const [results, setResults] = useState<{ a: Outcome; b?: Outcome; doc: string; cfgA: MMConfig; cfgB: MMConfig } | null>(null);
  const [copied, setCopied] = useState(false);
  const [upload, setUpload] = useState<{ busy?: boolean; error?: string; file?: File }>({});
  const [range, setRange] = useState({ from: "", to: "" }); // pick up to 12 pages of a long PDF
  const [loadError, setLoadError] = useState("");

  useEffect(() => {
    Promise.all([getJSON<{ docs: MMDoc[] }>("/multimodal/docs"), getJSON<Availability>("/multimodal/options")])
      .then(([d, o]) => {
        setDocs(d.docs);
        setQuestion((q) => q || d.docs[0]?.question || "");
        setOff(o.unavailable);
      })
      .catch((e) => setLoadError(`Backend not reachable: ${e}`));
  }, []);

  const current = docs.find((d) => d.id === doc);
  const busy = !!(results?.a.loading || results?.b?.loading);

  function chooseDoc(id: string) {
    setDoc(id);
    setQuestion(docs.find((d) => d.id === id)?.question ?? "");
    setResults(null);
  }

  const runOne = useCallback(async (cfg: MMConfig): Promise<Outcome> => {
    try {
      return { result: await postJSON<RunResult>("/multimodal/run", { doc_id: doc, question, config: cfg }) };
    } catch (e) {
      return { error: e instanceof Error ? e.message : String(e) };
    }
  }, [doc, question]);

  async function run() {
    const cfgA = a;
    const cfgB = b;
    setResults({ a: { loading: true }, b: compare ? { loading: true } : undefined, doc, cfgA, cfgB });
    const [ra, rb] = await Promise.all([runOne(cfgA), compare ? runOne(cfgB) : Promise.resolve(undefined)]);
    setResults({ a: ra, b: rb, doc, cfgA, cfgB });
  }

  async function onUpload(file: File | undefined) {
    if (!file) return;
    setUpload({ busy: true, file });
    try {
      const form = new FormData();
      form.append("file", file);
      if (range.from) form.append("page_from", range.from);
      if (range.to) form.append("page_to", range.to);
      const res = await fetch(`${API}/multimodal/upload`, { method: "POST", body: form });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail ?? res.statusText);
      const added: MMDoc = { ...data, has: "your upload" };
      setDocs((d) => [...d.filter((x) => x.id !== added.id), added]);
      setDoc(added.id);
      setQuestion("");
      setResults(null);
      setUpload({});
    } catch (e) {
      setUpload({ error: e instanceof Error ? e.message : String(e), file });
    }
  }

  async function copyConfig() {
    try {
      await navigator.clipboard.writeText(JSON.stringify(compare ? { setup_a: a, setup_b: b } : a, null, 2));
      setCopied(true);
      setTimeout(() => setCopied(false), 2000);
    } catch {
      setCopied(false);
    }
  }

  return (
    <div className="mx-auto max-w-7xl space-y-6">
      <header>
        <h1 className="text-2xl font-bold text-white">Multimodal RAG Lab</h1>
        <p className="mt-1 max-w-3xl text-sm text-slate-400">
          Ask questions about PDFs with text, tables, charts and scanned pages. Choose every step of the pipeline, from parsing to the answering model,
          and compare two setups on the same question: what they find, how long each step takes and what it costs.
        </p>
        <p className="mt-2 inline-block rounded-lg border border-sky-700/50 bg-sky-500/10 px-3 py-1.5 text-xs text-sky-200">
          Runs live: parsing, OCR, embeddings, indexes and rerankers run on this server for free; answers use Groq&apos;s free tier.
          Options that are greyed out need a cloud key or more memory than this demo server has.
        </p>
        {loadError && <p className="mt-2 text-sm text-rose-300">{loadError}</p>}
      </header>

      <section className="card space-y-4">
        <h2 className="font-semibold text-white">Document</h2>
        <div className="grid gap-3 md:grid-cols-4">
          {docs.map((d) => (
            <button key={d.id} onClick={() => chooseDoc(d.id)} className={`rounded-xl border p-3 text-left transition ${doc === d.id ? "border-indigo-500 bg-indigo-500/10" : "border-slate-800 hover:border-slate-600"}`}>
              <FileImage size={18} className="text-indigo-300" />
              <div className="mt-2 text-sm font-medium text-white">{d.name}</div>
              <div className="text-xs text-slate-500">{d.pages} pages{d.has && ` · ${d.has}`}</div>
            </button>
          ))}
          <label htmlFor="upload" className="flex cursor-pointer flex-col justify-center rounded-xl border border-dashed border-slate-700 p-3 text-xs text-slate-500 hover:border-slate-500">
            {upload.busy ? <Loader2 size={18} className="animate-spin" /> : <Upload size={18} />}
            <span className="mt-2 text-sm text-slate-300">Upload your PDF or image</span>
            PDF, PNG or JPG, up to 10 MB. Long PDFs: pick up to 12 pages below. Kept in memory only.
            <input id="upload" type="file" accept=".pdf,image/png,image/jpeg" className="sr-only" onChange={(e) => { onUpload(e.target.files?.[0]); e.target.value = ""; }} />
          </label>
        </div>
        <div className="flex flex-wrap items-end gap-2 text-xs text-slate-400">
          <label htmlFor="page-from">Pages from
            <input id="page-from" type="number" min={1} inputMode="numeric" className="input mt-1 w-24" placeholder="1" value={range.from} onChange={(e) => setRange((r) => ({ ...r, from: e.target.value }))} />
          </label>
          <label htmlFor="page-to">to
            <input id="page-to" type="number" min={1} inputMode="numeric" className="input mt-1 w-24" placeholder="12" value={range.to} onChange={(e) => setRange((r) => ({ ...r, to: e.target.value }))} />
          </label>
          <span className="pb-2">Use this for a long book or notes: one chapter at a time. Page numbers in the answers stay those of your file.</span>
          {upload.error && upload.file && (
            <button className="btn-ghost px-2.5 py-1.5 text-xs" disabled={upload.busy} onClick={() => onUpload(upload.file)}>
              <Upload size={14} /> Upload {upload.file.name} again with these pages
            </button>
          )}
        </div>
        {upload.error && <p className="text-sm text-rose-300">{upload.error}</p>}
        {current?.questions && (
          <div className="flex flex-wrap gap-2" aria-label="Test questions with known answers">
            {current.questions.map((q) => (
              <button key={q} className={`chip ${q === question ? "border-indigo-500 text-indigo-200" : "hover:border-slate-500"}`} onClick={() => setQuestion(q)}>{q}</button>
            ))}
          </div>
        )}
        <label htmlFor="question" className="block text-xs text-slate-400">
          Question {current?.questions && <span className="text-slate-500">(the test questions above have known answers, so the page can mark them right or wrong)</span>}
          <textarea id="question" className="input mt-1 h-20 resize-y text-base" value={question} onChange={(e) => setQuestion(e.target.value)} />
        </label>
        <div className="flex flex-wrap items-center gap-3">
          <button className="btn-primary" onClick={run} disabled={!question.trim() || busy || !docs.length}>
            {busy ? <Loader2 size={16} className="animate-spin" /> : <Play size={16} />} Run {compare ? "both setups" : "setup"}
          </button>
          <label htmlFor="compare" className="flex items-center gap-2 text-sm text-slate-300">
            <input id="compare" type="checkbox" className="accent-indigo-500" checked={compare} onChange={(e) => setCompare(e.target.checked)} /> Compare two setups side by side
          </label>
          <button className="btn-ghost" onClick={copyConfig}><Copy size={16} /> {copied ? "Copied" : "Copy config as JSON"}</button>
        </div>
      </section>

      <div className={`grid gap-6 ${compare ? "lg:grid-cols-2" : "lg:grid-cols-[360px_minmax(0,1fr)]"}`}>
        <section className="card h-fit">
          <div className="mb-4 flex items-center justify-between">
            <h2 className="font-semibold text-white">Setup A</h2>
            <button className="btn-ghost" onClick={() => setA(DEFAULTS)} aria-label="Reset setup A" title="Reset setup A"><RotateCcw size={14} /></button>
          </div>
          <ConfigPanel name="a" cfg={a} off={off} onChange={setA} />
        </section>

        {compare ? (
          <section className="card h-fit">
            <div className="mb-4 flex items-center justify-between">
              <h2 className="font-semibold text-white">Setup B</h2>
              <button className="btn-ghost" onClick={() => setB(BASELINE)} aria-label="Reset setup B" title="Reset setup B"><RotateCcw size={14} /></button>
            </div>
            <ConfigPanel name="b" cfg={b} off={off} onChange={setB} />
          </section>
        ) : (
          <div className="min-w-0">
            {results ? <ResultCard title="Result" cfg={results.cfgA} doc={results.doc} outcome={results.a} /> : <div className="card text-sm text-slate-500">Pick the settings and press Run to see the answer, the chunks it used and the time per step.</div>}
          </div>
        )}
      </div>

      {compare && results && (
        <div className="grid gap-6 lg:grid-cols-2">
          <ResultCard title="Setup A" cfg={results.cfgA} doc={results.doc} outcome={results.a} />
          {results.b && <ResultCard title="Setup B" cfg={results.cfgB} doc={results.doc} outcome={results.b} />}
        </div>
      )}

      <Leaderboard onLoad={(cfg) => { setA(cfg); window.scrollTo({ top: 0, behavior: "smooth" }); }} />
    </div>
  );
}
