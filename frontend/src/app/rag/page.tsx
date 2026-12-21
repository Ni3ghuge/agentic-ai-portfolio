"use client";

import { useEffect, useRef, useState } from "react";
import { FileUp, Loader2, RotateCcw, Search, Sparkles, Trash2 } from "lucide-react";
import { API, getJSON, streamSSE } from "@/lib/sse";

type Hit = { id: string; text: string; source: string; heading: string; score: number };
type DocInfo = { source: string; chunks: number };
type RagEvent =
  | { type: "step"; step: "embed"; ms: number; data: { dimensions: number; preview: number[] } }
  | { type: "step"; step: "vector" | "keyword" | "fusion"; ms: number; data: Hit[] }
  | { type: "step"; step: "rerank"; ms: number; data: { applied: boolean; hits: Hit[] } }
  | { type: "step"; step: "prompt"; ms: number; data: { approx_tokens: number } }
  | { type: "token"; text: string }
  | { type: "done"; total_ms: number; generation_ms: number; citations: { n: number; source: string; heading: string }[] }
  | { type: "error"; message: string };

type Steps = {
  embed?: { ms: number; dimensions: number; preview: number[] };
  vector?: { ms: number; hits: Hit[] };
  keyword?: { ms: number; hits: Hit[] };
  fusion?: { ms: number; hits: Hit[] };
  rerank?: { ms: number; applied: boolean; hits: Hit[] };
  prompt?: { approx_tokens: number };
};

const EXAMPLES = [
  "What happens if my product arrives damaged?",
  "What is SOP-4521?",
  "How many leave days do interns get?",
  "When can a customer cancel a delayed order?",
  "What is the CEO's salary?",
];

export default function RagLab() {
  const [docs, setDocs] = useState<DocInfo[]>([]);
  const [chunkSize, setChunkSize] = useState(120);
  const [overlap, setOverlap] = useState(20);
  const [busy, setBusy] = useState("");
  const [question, setQuestion] = useState(EXAMPLES[0]);
  const [steps, setSteps] = useState<Steps>({});
  const [answer, setAnswer] = useState("");
  const [done, setDone] = useState<Extract<RagEvent, { type: "done" }> | null>(null);
  const [error, setError] = useState("");
  const [running, setRunning] = useState(false);
  const fileRef = useRef<HTMLInputElement>(null);

  const refreshDocs = () =>
    getJSON<{ documents: DocInfo[] }>("/rag/documents")
      .then((d) => setDocs(d.documents))
      .catch(() => setDocs([]));

  useEffect(() => {
    refreshDocs();
  }, []);

  async function upload(file: File) {
    setBusy(`Indexing ${file.name}…`);
    setError("");
    const form = new FormData();
    form.append("file", file);
    form.append("chunk_size", String(chunkSize));
    form.append("overlap", String(overlap));
    try {
      const res = await fetch(`${API}/rag/upload`, { method: "POST", body: form });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail ?? "Upload failed");
      await refreshDocs();
    } catch (e) {
      setError(String(e instanceof Error ? e.message : e));
    } finally {
      setBusy("");
      if (fileRef.current) fileRef.current.value = "";
    }
  }

  async function action(path: string, method: "POST" | "DELETE", label: string) {
    setBusy(label);
    try {
      await fetch(`${API}${path}`, { method });
      await refreshDocs();
    } finally {
      setBusy("");
    }
  }

  async function ask() {
    setRunning(true);
    setSteps({});
    setAnswer("");
    setDone(null);
    setError("");
    try {
      await streamSSE<RagEvent>("/rag/query", { question, top_k: 4 }, (ev) => {
        if (ev.type === "step") {
          setSteps((s) => {
            switch (ev.step) {
              case "embed":
                return { ...s, embed: { ms: ev.ms, ...ev.data } };
              case "rerank":
                return { ...s, rerank: { ms: ev.ms, ...ev.data } };
              case "prompt":
                return { ...s, prompt: ev.data };
              default:
                return { ...s, [ev.step]: { ms: ev.ms, hits: ev.data } };
            }
          });
        } else if (ev.type === "token") setAnswer((a) => a + ev.text);
        else if (ev.type === "done") setDone(ev);
        else if (ev.type === "error") setError(ev.message);
      });
    } catch (e) {
      setError(String(e instanceof Error ? e.message : e));
    } finally {
      setRunning(false);
    }
  }

  return (
    <div className="mx-auto max-w-7xl space-y-6">
      <header>
        <p className="label">Project 1</p>
        <h1 className="mt-1 text-2xl font-bold text-white">RAG Lab: hybrid retrieval you can see</h1>
        <p className="mt-1 max-w-3xl text-sm text-slate-400">
          Query → embedding → vector search + BM25 keyword search → Reciprocal Rank Fusion → cross-encoder rerank → grounded answer with citations.
        </p>
      </header>

      <div className="grid gap-6 lg:grid-cols-[320px_1fr]">
        {/* ---------- Knowledge base ---------- */}
        <aside className="card h-fit space-y-5">
          <div>
            <div className="label">Knowledge base</div>
            <ul className="mt-3 space-y-1.5 text-sm">
              {docs.length === 0 && <li className="text-slate-500">No documents indexed.</li>}
              {docs.map((d) => (
                <li key={d.source} className="flex justify-between gap-2">
                  <span className="truncate text-slate-300">{d.source}</span>
                  <span className="shrink-0 text-slate-500">{d.chunks} chunks</span>
                </li>
              ))}
            </ul>
          </div>

          <div className="space-y-3">
            <div className="label">Chunking for uploads</div>
            <label className="block text-xs text-slate-400">
              Chunk size: <b className="text-slate-200">{chunkSize} words</b> (~{Math.round(chunkSize / 0.75)} tokens)
              <input type="range" min={40} max={400} step={10} value={chunkSize} onChange={(e) => setChunkSize(+e.target.value)} className="mt-1 w-full accent-indigo-500" />
            </label>
            <label className="block text-xs text-slate-400">
              Overlap: <b className="text-slate-200">{overlap} words</b>
              <input type="range" min={0} max={Math.min(100, chunkSize - 10)} step={5} value={overlap} onChange={(e) => setOverlap(+e.target.value)} className="mt-1 w-full accent-indigo-500" />
            </label>
          </div>

          <div className="flex flex-col gap-2">
            <input ref={fileRef} type="file" accept=".pdf,.txt,.md" hidden onChange={(e) => e.target.files?.[0] && upload(e.target.files[0])} />
            <button className="btn-primary justify-center" disabled={!!busy} onClick={() => fileRef.current?.click()}>
              <FileUp size={16} /> Upload PDF / TXT / MD
            </button>
            <button className="btn-ghost justify-center" disabled={!!busy} onClick={() => action("/rag/load-samples", "POST", "Loading samples…")}>
              <RotateCcw size={16} /> Load sample documents
            </button>
            <button className="btn-ghost justify-center" disabled={!!busy} onClick={() => action("/rag/documents", "DELETE", "Clearing…")}>
              <Trash2 size={16} /> Clear index
            </button>
            {busy && (
              <p className="flex items-center gap-2 text-xs text-amber-300">
                <Loader2 size={14} className="animate-spin" /> {busy}
              </p>
            )}
          </div>
        </aside>

        {/* ---------- Query + pipeline ---------- */}
        <section className="space-y-5">
          <div className="card space-y-3">
            <div className="flex gap-2">
              <input className="input" value={question} onChange={(e) => setQuestion(e.target.value)} onKeyDown={(e) => e.key === "Enter" && !running && ask()} placeholder="Ask about the documents…" />
              <button className="btn-primary shrink-0" disabled={running || question.trim().length < 2} onClick={ask}>
                {running ? <Loader2 size={16} className="animate-spin" /> : <Search size={16} />} Ask
              </button>
            </div>
            <div className="flex flex-wrap gap-2">
              {EXAMPLES.map((q) => (
                <button key={q} className="chip hover:border-indigo-500" onClick={() => setQuestion(q)}>
                  {q}
                </button>
              ))}
            </div>
          </div>

          {error && <div className="rounded-lg border border-rose-500/40 bg-rose-500/10 p-3 text-sm text-rose-300">{error}</div>}

          {(answer || done) && (
            <div className="card border-indigo-500/40">
              <div className="flex items-center gap-2 text-sm font-semibold text-indigo-300">
                <Sparkles size={16} /> Grounded answer
              </div>
              <p className="mt-3 whitespace-pre-wrap leading-relaxed text-slate-200">{answer}</p>
              {done && (
                <div className="mt-4 space-y-2 border-t border-slate-800 pt-3 text-xs text-slate-400">
                  <div className="flex flex-wrap gap-2">
                    {done.citations.map((c) => (
                      <span key={c.n} className="chip">[{c.n}] {c.source} › {c.heading}</span>
                    ))}
                  </div>
                  <div>Total {done.total_ms} ms · generation {done.generation_ms} ms</div>
                </div>
              )}
            </div>
          )}

          <Pipeline steps={steps} />
        </section>
      </div>
    </div>
  );
}

function StepCard({ n, title, ms, why, children }: { n: number; title: string; ms?: number; why: string; children: React.ReactNode }) {
  return (
    <div className="card">
      <div className="flex items-center justify-between">
        <div className="flex items-center gap-3">
          <span className="flex h-6 w-6 items-center justify-center rounded-full bg-indigo-600/30 text-xs font-bold text-indigo-300">{n}</span>
          <h3 className="font-semibold text-white">{title}</h3>
        </div>
        {ms !== undefined && <span className="text-xs text-slate-500">{ms} ms</span>}
      </div>
      <p className="mt-1 pl-9 text-xs text-slate-500">{why}</p>
      <div className="mt-3 pl-9">{children}</div>
    </div>
  );
}

function HitList({ hits, scoreLabel }: { hits: Hit[]; scoreLabel: string }) {
  if (hits.length === 0) return <p className="text-xs text-slate-500">No matches.</p>;
  return (
    <ol className="space-y-1.5">
      {hits.map((h, i) => (
        <li key={h.id} className="flex items-start gap-3 text-xs">
          <span className="w-5 shrink-0 text-slate-500">#{i + 1}</span>
          <span className="w-24 shrink-0 font-mono text-emerald-300">{scoreLabel} {h.score.toFixed(3)}</span>
          <span className="min-w-0 text-slate-300">
            <span className="text-slate-500">{h.source} › {h.heading}: </span>
            {h.text.slice(0, 140)}…
          </span>
        </li>
      ))}
    </ol>
  );
}

function Pipeline({ steps }: { steps: Steps }) {
  if (!steps.embed) return null;
  return (
    <div className="space-y-3">
      <StepCard n={1} title="Embed the query" ms={steps.embed.ms} why="bge-small turns the question into a vector. Documents were embedded by the SAME model, so the vectors are comparable.">
        <div className="code">
          [{steps.embed.preview.join(", ")}, …] <span className="text-slate-500">({steps.embed.dimensions} dimensions)</span>
        </div>
      </StepCard>
      <div className="grid gap-3 xl:grid-cols-2">
        {steps.vector && (
          <StepCard n={2} title="Vector search (ChromaDB, HNSW)" ms={steps.vector.ms} why="Finds chunks with similar MEANING (cosine similarity).">
            <HitList hits={steps.vector.hits} scoreLabel="cos" />
          </StepCard>
        )}
        {steps.keyword && (
          <StepCard n={3} title="Keyword search (BM25)" ms={steps.keyword.ms} why="Finds EXACT terms like SOP-4521 that embeddings can blur.">
            <HitList hits={steps.keyword.hits} scoreLabel="bm25" />
          </StepCard>
        )}
      </div>
      {steps.fusion && (
        <StepCard n={4} title="Reciprocal Rank Fusion" ms={steps.fusion.ms} why="Merges both lists by RANK: score = Σ 1/(60 + rank). Ranks are used because cosine and BM25 scores are on different scales.">
          <HitList hits={steps.fusion.hits} scoreLabel="rrf" />
        </StepCard>
      )}
      {steps.rerank && (
        <StepCard n={5} title={steps.rerank.applied ? "Cross-encoder rerank → top 4" : "Top 4 (reranker unavailable)"} ms={steps.rerank.ms} why="The cross-encoder reads the question and each chunk TOGETHER: more accurate, so it reorders the candidates. Only the best go to the LLM.">
          <HitList hits={steps.rerank.hits} scoreLabel="rel" />
        </StepCard>
      )}
      {steps.prompt && (
        <StepCard n={6} title="Grounded generation" why="The LLM must answer only from the numbered context and cite [n]; otherwise it says it doesn't know (hallucination control).">
          <p className="text-xs text-slate-400">Context sent: ~{steps.prompt.approx_tokens} tokens · temperature 0</p>
        </StepCard>
      )}
    </div>
  );
}
