"use client";

import { useState } from "react";
import { Copy, FileImage, FileText, Image as ImageIcon, Play, RotateCcw, Table2, Upload } from "lucide-react";
import {
  BASELINE, CHUNKING, DEFAULTS, describe, EMBEDDING, GENERATOR, IMAGE_EMBEDDING, IMAGES, indexesFor, JUDGE, PARSING, PRESETS, RERANKER,
  RETRIEVAL, SAMPLE_DOCS, TYPES, VECTOR_DB, type MMConfig, type Option,
} from "@/lib/multimodal";

// ------------------------------------------------------------------ preview results
// The backend is not connected yet. These results are made up from the settings, so the
// page can be tried end to end; they are clearly marked as a preview on screen.
type Hit = { type: "text" | "table" | "image"; page: number; score: number; text: string };
type Result = { answer: string; correct: boolean; hits: Hit[]; steps: { name: string; ms: number }[]; tokens: number; cost: number; faithfulness: number };

const SALES_HITS: Hit[] = [
  { type: "image", page: 2, score: 0.91, text: "Bar chart “Revenue growth by quarter”: Q1 +6%, Q2 +9%, Q3 +18%, Q4 +11%." },
  { type: "table", page: 3, score: 0.84, text: "| Quarter | Revenue (Rs cr) | Growth | … | Q3 | 41.3 | 18% | Q4 | 45.8 | 11% |" },
  { type: "text", page: 1, score: 0.72, text: "Revenue grew in every quarter, with the strongest jump after the festive-season launch." },
  { type: "text", page: 4, score: 0.55, text: "Marketing spend rose 12% year on year, mostly in digital channels." },
  { type: "table", page: 5, score: 0.49, text: "| Region | Share | … | West | 34% | South | 29% |" },
];

/** Sample search time: managed services add a network hop; on a small document every index is quick,
 *  and approximate indexes get slower as they check more neighbours (ef_search) or clusters (nprobe). */
function searchMs(cfg: MMConfig): number {
  const network = VECTOR_DB.find((d) => d.value === cfg.vector_db)?.runs === "key" ? 90 : 0;
  const index =
    cfg.index === "flat" ? (cfg.vector_db === "numpy" ? 18 : 6)
    : cfg.index === "hnsw" ? 2 + Math.round(cfg.ef_search / 32)
    : cfg.index === "ivf" || cfg.index === "ivf_pq" ? 2 + Math.round(cfg.nprobe / 4)
    : cfg.index === "diskann" ? 9
    : 3;
  return network + index;
}

function preview(cfg: MMConfig): Result {
  const seesImages = cfg.images !== "ignore" && cfg.types.includes("image");
  const seesTables = cfg.parsing.some((p) => ["pdfplumber", "azure_docintel", "textract", "vision_page"].includes(p)) && cfg.types.includes("table");
  const hits = SALES_HITS.filter((h) => (h.type === "image" ? seesImages : h.type === "table" ? seesTables : cfg.types.includes("text")))
    .slice(0, cfg.top_k)
    .map((h) => ({ ...h, score: Math.min(0.99, h.score + (cfg.reranker !== "none" ? 0.04 : 0) + (cfg.contextual ? 0.02 : 0)) }));
  const correct = seesImages || seesTables;
  const steps = [
    { name: "Parse", ms: 120 + (cfg.parsing.includes("ocr") ? 900 : 0) + (cfg.parsing.includes("vision_page") ? 2400 : 0) + (cfg.parsing.some((p) => p === "azure_docintel" || p === "textract") ? 1800 : 0) + (cfg.images === "caption" ? 1500 : 0) },
    { name: "Embed", ms: cfg.embedding.startsWith("bge-base") || cfg.embedding === "nomic" ? 260 : EMBEDDING.find((e) => e.value === cfg.embedding)?.runs === "key" ? 340 : 140 },
    { name: "Search", ms: searchMs(cfg) },
    { name: "Rerank", ms: cfg.reranker === "none" ? 0 : cfg.reranker === "llm" ? 900 : cfg.reranker === "cohere" ? 220 : cfg.reranker === "bge-reranker" ? 380 : 160 },
    { name: "Generate", ms: cfg.generator.startsWith("groq") ? 700 : 1400 },
  ];
  const tokens = 900 + hits.length * 180 + (cfg.generator !== "groq-oss" && seesImages ? 750 : 0);
  return {
    answer: correct
      ? "Q3 had the highest revenue growth: +18%, up from +9% in Q2. [chart, page 2] Revenue reached Rs 41.3 crore that quarter. [table, page 3]"
      : "The report says revenue grew in every quarter, but the text does not give the growth per quarter. [page 1] I can't tell which quarter grew most.",
    correct,
    hits,
    steps,
    tokens,
    cost: Math.round(tokens * (cfg.generator.startsWith("groq") ? 0.0000004 : 0.0000012) * 100000) / 100000,
    faithfulness: correct ? 0.96 : 0.88,
  };
}

const LEADERBOARD = [
  { setup: "Text-only baseline (PyMuPDF · fixed · vector)", recall: 0.42, mrr: 0.38, faith: 0.81, ms: 1100, cost: 0.0006 },
  { setup: "+ pdfplumber tables · table-as-chunk", recall: 0.63, mrr: 0.57, faith: 0.86, ms: 1250, cost: 0.0007 },
  { setup: "+ vision captions · hybrid", recall: 0.81, mrr: 0.74, faith: 0.91, ms: 2900, cost: 0.0019 },
  { setup: "+ MiniLM rerank · contextual chunks", recall: 0.88, mrr: 0.85, faith: 0.94, ms: 3100, cost: 0.0021 },
  { setup: "+ Cohere Rerank · Gemini Flash", recall: 0.9, mrr: 0.88, faith: 0.95, ms: 3600, cost: 0.0042 },
];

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
      {o.heavy && <span className="chip border-rose-700 text-rose-300" title="Checked against the 2 GB server when the backend is built">heavy</span>}
    </span>
  );
}

function Pick(props: { id: string; label: string; value: string; options: Option[]; badge?: boolean; onChange: (v: string) => void }) {
  const current = props.options.find((o) => o.value === props.value);
  return (
    <label className="block text-xs text-slate-400" htmlFor={props.id}>
      {props.label}
      <select id={props.id} className="input mt-1" value={props.value} onChange={(e) => props.onChange(e.target.value)}>
        {GROUPS.map((g) => {
          const items = props.options.filter((o) => o.cloud === g.cloud);
          if (!items.length) return null;
          const options = items.map((o) => <option key={o.value} value={o.value}>{o.label}{o.runs === "key" ? " (needs key)" : ""}</option>);
          return props.options.some((o) => o.cloud) ? <optgroup key={g.label} label={g.label}>{options}</optgroup> : options;
        })}
      </select>
      <span className="mt-1 block text-slate-500">{current?.why}</span>
      {props.badge !== false && <Badge o={current} />}
    </label>
  );
}

function Slider(props: { id: string; label: string; value: number; min: number; max: number; step: number; disabled?: boolean; onChange: (v: number) => void }) {
  return (
    <label htmlFor={props.id} className={`block text-xs text-slate-400 ${props.disabled ? "opacity-40" : ""}`}>
      <span className="flex justify-between">{props.label} <b className="tabular-nums text-slate-200">{props.value}</b></span>
      <input id={props.id} type="range" className="mt-1 w-full accent-indigo-500" value={props.value} min={props.min} max={props.max} step={props.step} disabled={props.disabled} onChange={(e) => props.onChange(Number(e.target.value))} />
    </label>
  );
}

function Checks(props: { id: string; label: string; values: string[]; options: { value: string; label: string; why?: string }[]; onChange: (v: string[]) => void }) {
  const toggle = (v: string) => props.onChange(props.values.includes(v) ? props.values.filter((x) => x !== v) : [...props.values, v]);
  return (
    <fieldset className="text-xs text-slate-400">
      <legend>{props.label}</legend>
      <div className="mt-1 space-y-1.5">
        {props.options.map((o) => (
          <label key={o.value} className="flex items-start gap-2 text-slate-300" htmlFor={`${props.id}-${o.value}`}>
            <input id={`${props.id}-${o.value}`} type="checkbox" className="mt-0.5 accent-indigo-500" checked={props.values.includes(o.value)} onChange={() => toggle(o.value)} />
            <span>{o.label}{o.why && <span className="block text-slate-500">{o.why}</span>}</span>
          </label>
        ))}
      </div>
    </fieldset>
  );
}

function ConfigPanel({ name, cfg, onChange }: { name: string; cfg: MMConfig; onChange: (c: MMConfig) => void }) {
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
      <Checks id={id("parsing")} label="Parsing (pick one or more)" values={cfg.parsing} options={PARSING} onChange={(v) => set("parsing", v.length ? v : ["pymupdf"])} />
      <Pick id={id("images")} label="Images and charts" value={cfg.images} options={IMAGES} onChange={(v) => set("images", v)} />

      <h3 className="border-t border-slate-800 pt-4 text-sm font-semibold text-white">2 · Split and embed</h3>
      <Pick id={id("chunking")} label="Chunking" value={cfg.chunking} options={CHUNKING} onChange={(v) => set("chunking", v)} />
      <Slider id={id("size")} label="Chunk size (words)" value={cfg.chunk_size} min={50} max={600} step={25} disabled={sizeOff} onChange={(v) => set("chunk_size", v)} />
      <Slider id={id("overlap")} label="Overlap (words)" value={cfg.overlap} min={0} max={150} step={10} disabled={sizeOff || cfg.chunking === "fixed"} onChange={(v) => set("overlap", v)} />
      <label className="flex items-start gap-2 text-xs text-slate-300" htmlFor={id("contextual")}>
        <input id={id("contextual")} type="checkbox" className="mt-0.5 accent-indigo-500" checked={cfg.contextual} onChange={(e) => set("contextual", e.target.checked)} />
        <span>Contextual retrieval<span className="block text-slate-500">An LLM adds one line of document context to each chunk before embedding (“This table is from the Q3 sales section”). Costs one call per chunk at indexing.</span></span>
      </label>
      <Pick id={id("embedding")} label="Text embedding model" value={cfg.embedding} options={EMBEDDING} onChange={(v) => set("embedding", v)} />
      <Pick id={id("image-embedding")} label="Image embedding" value={cfg.image_embedding} options={IMAGE_EMBEDDING} onChange={(v) => set("image_embedding", v)} />

      <h3 className="border-t border-slate-800 pt-4 text-sm font-semibold text-white">3 · Store and search</h3>
      <Pick id={id("db")} label="Vector database" value={cfg.vector_db} options={VECTOR_DB} onChange={chooseDb} />
      <Pick id={id("index")} label={`Index method (${indexes.length} supported by this database)`} value={cfg.index} options={indexes} badge={false} onChange={(v) => set("index", v)} />
      {cfg.index === "hnsw" && (
        <Slider id={id("ef")} label="efSearch (neighbours checked per query: higher = better recall, slower)" value={cfg.ef_search} min={16} max={256} step={16} onChange={(v) => set("ef_search", v)} />
      )}
      {(cfg.index === "ivf" || cfg.index === "ivf_pq") && (
        <Slider id={id("nprobe")} label="nprobe (clusters searched per query: higher = better recall, slower)" value={cfg.nprobe} min={1} max={64} step={1} onChange={(v) => set("nprobe", v)} />
      )}
      <Pick id={id("retrieval")} label="Retrieval" value={cfg.retrieval} options={RETRIEVAL} onChange={(v) => set("retrieval", v)} />
      <Checks id={id("types")} label="Search only these chunk types" values={cfg.types} options={TYPES} onChange={(v) => set("types", v.length ? v : ["text"])} />
      <Pick id={id("reranker")} label="Reranker" value={cfg.reranker} options={RERANKER} onChange={(v) => set("reranker", v)} />
      <Slider id={id("candidates")} label="Chunks to rerank" value={cfg.candidates} min={5} max={50} step={5} disabled={cfg.reranker === "none"} onChange={(v) => set("candidates", v)} />
      <Slider id={id("topk")} label="Top K (chunks sent to the model)" value={cfg.top_k} min={1} max={10} step={1} onChange={(v) => set("top_k", v)} />

      <h3 className="border-t border-slate-800 pt-4 text-sm font-semibold text-white">4 · Answer and grade</h3>
      <Pick id={id("generator")} label="Generation model" value={cfg.generator} options={GENERATOR} onChange={(v) => set("generator", v)} />
      <Pick id={id("judge")} label="Judge model (faithfulness)" value={cfg.judge} options={JUDGE} onChange={(v) => set("judge", v)} />
    </div>
  );
}

const TYPE_ICON = { text: FileText, table: Table2, image: ImageIcon };

function ResultCard({ title, cfg, r }: { title: string; cfg: MMConfig; r: Result }) {
  const total = r.steps.reduce((s, x) => s + x.ms, 0);
  return (
    <section className="card min-w-0 space-y-4">
      <div>
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h2 className="font-semibold text-white">{title}</h2>
          <span className={`chip ${r.correct ? "border-emerald-600 text-emerald-300" : "border-rose-600 text-rose-300"}`}>{r.correct ? "found the answer" : "missed the answer"}</span>
        </div>
        <p className="mt-1 text-xs text-slate-500">{describe(cfg)}</p>
      </div>
      <p className="text-sm leading-relaxed text-slate-100">{r.answer}</p>

      <div className="grid grid-cols-2 gap-3 text-sm sm:grid-cols-4">
        {[["Total time", `${(total / 1000).toFixed(1)} s`], ["Tokens", r.tokens.toLocaleString("en-IN")], ["Cost", `$${r.cost.toFixed(4)}`], ["Faithfulness", `${Math.round(r.faithfulness * 100)}%`]].map(([k, v]) => (
          <div key={k}><div className="text-xs text-slate-500">{k}</div><div className="text-lg font-semibold tabular-nums text-white">{v}</div></div>
        ))}
      </div>

      <div>
        <div className="label">Time per step</div>
        <div className="mt-2 space-y-1">
          {r.steps.map((s) => (
            <div key={s.name} className="flex items-center gap-2 text-xs">
              <span className="w-16 shrink-0 text-slate-400">{s.name}</span>
              <span className="h-2 rounded bg-indigo-500" style={{ width: `${Math.max(1, (s.ms / total) * 100)}%` }} />
              <span className="tabular-nums text-slate-500">{s.ms} ms</span>
            </div>
          ))}
        </div>
      </div>

      <div>
        <div className="label">Retrieved chunks</div>
        <ol className="mt-2 space-y-2">
          {r.hits.map((h, i) => {
            const Icon = TYPE_ICON[h.type];
            return (
              <li key={i} className="rounded-lg border border-slate-800 bg-slate-950 p-3 text-xs">
                <span className="flex flex-wrap items-center gap-2 text-slate-400">
                  <Icon size={14} className="text-indigo-300" /> {h.type} · page {h.page} <b className="tabular-nums text-slate-200">score {h.score.toFixed(2)}</b>
                </span>
                <p className="mt-1 text-slate-300">{h.text}</p>
              </li>
            );
          })}
          {r.hits.length === 0 && <li className="text-xs text-slate-500">Nothing retrieved: allow more chunk types.</li>}
        </ol>
      </div>
    </section>
  );
}

// ------------------------------------------------------------------ page
export default function MultimodalLab() {
  const [a, setA] = useState<MMConfig>(DEFAULTS);
  const [b, setB] = useState<MMConfig>(BASELINE);
  const [compare, setCompare] = useState(true);
  const [doc, setDoc] = useState(SAMPLE_DOCS[0].id);
  const [question, setQuestion] = useState(SAMPLE_DOCS[0].question);
  const [results, setResults] = useState<{ a: Result; b?: Result } | null>(null);
  const [copied, setCopied] = useState(false);

  function chooseDoc(id: string) {
    setDoc(id);
    setQuestion(SAMPLE_DOCS.find((d) => d.id === id)?.question ?? "");
    setResults(null);
  }

  function run() {
    setResults({ a: preview(a), b: compare ? preview(b) : undefined });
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
          Ask questions about PDFs with text, tables, charts and scanned images. Choose every step of the pipeline, from parsing to the answering model,
          and compare two setups on the same question: what they find, how long each step takes and what it costs.
        </p>
        <p className="mt-2 inline-block rounded-lg border border-amber-600/50 bg-amber-500/10 px-3 py-1.5 text-xs text-amber-200">
          Preview: the page works, but results are sample numbers until the backend is connected.
        </p>
      </header>

      <section className="card space-y-4">
        <h2 className="font-semibold text-white">Document</h2>
        <div className="grid gap-3 md:grid-cols-4">
          {SAMPLE_DOCS.map((d) => (
            <button key={d.id} onClick={() => chooseDoc(d.id)} className={`rounded-xl border p-3 text-left transition ${doc === d.id ? "border-indigo-500 bg-indigo-500/10" : "border-slate-800 hover:border-slate-600"}`}>
              <FileImage size={18} className="text-indigo-300" />
              <div className="mt-2 text-sm font-medium text-white">{d.name}</div>
              <div className="text-xs text-slate-500">{d.pages} pages · {d.has}</div>
            </button>
          ))}
          <label htmlFor="upload" className="flex cursor-not-allowed flex-col justify-center rounded-xl border border-dashed border-slate-700 p-3 text-xs text-slate-500" title="Available when the backend is connected">
            <Upload size={18} />
            <span className="mt-2 text-sm text-slate-300">Upload your PDF or image</span>
            PDF, PNG or JPG, up to 10 MB
            <input id="upload" type="file" accept=".pdf,image/png,image/jpeg" className="sr-only" disabled />
          </label>
        </div>
        <label htmlFor="question" className="block text-xs text-slate-400">
          Question
          <textarea id="question" className="input mt-1 h-20 resize-y text-base" value={question} onChange={(e) => setQuestion(e.target.value)} />
        </label>
        <div className="flex flex-wrap items-center gap-3">
          <button className="btn-primary" onClick={run} disabled={!question.trim()}><Play size={16} /> Run {compare ? "both setups" : "setup"}</button>
          <label htmlFor="compare" className="flex items-center gap-2 text-sm text-slate-300">
            <input id="compare" type="checkbox" className="accent-indigo-500" checked={compare} onChange={(e) => setCompare(e.target.checked)} /> Compare two setups side by side
          </label>
          <label htmlFor="image-question" className="btn-ghost cursor-not-allowed opacity-60" title="Available when the backend is connected">
            <ImageIcon size={16} /> Ask with an image
            <input id="image-question" type="file" accept="image/*" className="sr-only" disabled />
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
          <ConfigPanel name="a" cfg={a} onChange={setA} />
        </section>

        {compare ? (
          <section className="card h-fit">
            <div className="mb-4 flex items-center justify-between">
              <h2 className="font-semibold text-white">Setup B</h2>
              <button className="btn-ghost" onClick={() => setB(BASELINE)} aria-label="Reset setup B" title="Reset setup B"><RotateCcw size={14} /></button>
            </div>
            <ConfigPanel name="b" cfg={b} onChange={setB} />
          </section>
        ) : (
          <div className="min-w-0">
            {results ? <ResultCard title="Result" cfg={a} r={results.a} /> : <div className="card text-sm text-slate-500">Pick the settings and press Run to see the answer, the chunks it used and the time per step.</div>}
          </div>
        )}
      </div>

      {compare && results && (
        <div className="grid gap-6 lg:grid-cols-2">
          <ResultCard title="Setup A" cfg={a} r={results.a} />
          {results.b && <ResultCard title="Setup B" cfg={b} r={results.b} />}
        </div>
      )}

      <section className="card overflow-x-auto">
        <h2 className="font-semibold text-white">Evaluation leaderboard</h2>
        <p className="mt-1 text-xs text-slate-400">
          Every setup answers the same 20 test questions about the 3 sample documents (text, table and chart questions). Sample numbers for now.
        </p>
        <table className="mt-3 w-full min-w-[680px] text-left text-sm">
          <thead className="text-xs text-slate-400">
            <tr>
              <th className="py-2 pr-3 font-medium">Setup</th>
              <th className="py-2 pr-3 text-right font-medium" title="Share of needed evidence in the top K">Recall@5</th>
              <th className="py-2 pr-3 text-right font-medium" title="How high the first useful chunk is ranked">MRR</th>
              <th className="py-2 pr-3 text-right font-medium" title="Share of answer claims supported by the retrieved text, tables and images">Faithfulness</th>
              <th className="py-2 pr-3 text-right font-medium">Time / question</th>
              <th className="py-2 text-right font-medium">Cost / question</th>
            </tr>
          </thead>
          <tbody>
            {LEADERBOARD.map((r, i) => (
              <tr key={r.setup} className="border-t border-slate-800 tabular-nums">
                <td className="py-2 pr-3 text-slate-200">{i + 1}. {r.setup}</td>
                <td className="py-2 pr-3 text-right">
                  <span className="inline-flex items-center justify-end gap-2">
                    <span className="hidden h-2 w-16 rounded bg-slate-800 sm:inline-block"><span className="block h-2 rounded bg-emerald-500" style={{ width: `${r.recall * 100}%` }} /></span>
                    {Math.round(r.recall * 100)}%
                  </span>
                </td>
                <td className="py-2 pr-3 text-right text-slate-200">{r.mrr.toFixed(2)}</td>
                <td className="py-2 pr-3 text-right text-slate-200">{Math.round(r.faith * 100)}%</td>
                <td className="py-2 pr-3 text-right text-slate-400">{(r.ms / 1000).toFixed(1)} s</td>
                <td className="py-2 text-right text-slate-400">${r.cost.toFixed(4)}</td>
              </tr>
            ))}
          </tbody>
        </table>
        <p className="mt-3 text-xs text-slate-500">
          What to say in an interview: images and tables add the most recall; the reranker fixes the order; a bigger managed model costs about 2× for a small gain.
        </p>
      </section>
    </div>
  );
}
