"use client";

import { useEffect, useMemo, useState } from "react";
import { CheckCircle2, ChevronLeft, ChevronRight, Eye, Shuffle } from "lucide-react";
import { CARDS, TOPICS } from "@/lib/studyData";

const SAMPLE_TEXT = `Customers can return most products within 30 days of delivery. Products must be unused and in their original packaging. If a product arrives damaged, the customer must report it within 48 hours with photos. Damaged items are replaced free of charge, or fully refunded if no replacement is in stock. Approved refunds are processed within 5 business days. UPI refunds usually arrive within 2 days. Credit card refunds can take up to 7 business days depending on the bank.`;

const COLORS = ["bg-indigo-500/20", "bg-emerald-500/20", "bg-amber-500/20", "bg-rose-500/20", "bg-sky-500/20", "bg-fuchsia-500/20"];

export default function Study() {
  const [tab, setTab] = useState<"cards" | "chunking">("cards");
  return (
    <div className="mx-auto max-w-5xl space-y-6">
      <header>
        <p className="label">Revision</p>
        <h1 className="mt-1 text-2xl font-bold text-white">Study Mode</h1>
        <p className="mt-1 text-sm text-slate-400">Interview flashcards linked to the code that implements each concept, plus interactive visualizers.</p>
      </header>
      <div className="flex gap-2">
        <button className={tab === "cards" ? "btn-primary" : "btn-ghost"} onClick={() => setTab("cards")}>Flashcards</button>
        <button className={tab === "chunking" ? "btn-primary" : "btn-ghost"} onClick={() => setTab("chunking")}>Chunking visualizer</button>
      </div>
      {tab === "cards" ? <Flashcards /> : <ChunkingVisualizer />}
    </div>
  );
}

function Flashcards() {
  const [topic, setTopic] = useState("All");
  const [order, setOrder] = useState<number[]>(() => CARDS.map((_, i) => i));
  const [pos, setPos] = useState(0);
  const [revealed, setRevealed] = useState(false);
  const [known, setKnown] = useState<Set<number>>(new Set());

  useEffect(() => {
    const saved = localStorage.getItem("known-cards");
    if (saved) setKnown(new Set(JSON.parse(saved) as number[]));
  }, []);

  const deck = useMemo(() => order.filter((i) => topic === "All" || CARDS[i].topic === topic), [order, topic]);
  const current = deck[Math.min(pos, deck.length - 1)];
  const card = CARDS[current];

  const go = (delta: number) => {
    setRevealed(false);
    setPos((p) => (p + delta + deck.length) % deck.length);
  };
  const toggleKnown = () => {
    const next = new Set(known);
    if (next.has(current)) next.delete(current);
    else next.add(current);
    setKnown(next);
    localStorage.setItem("known-cards", JSON.stringify([...next]));
  };
  const shuffle = () => {
    setOrder((o) => [...o].sort(() => Math.random() - 0.5));
    setPos(0);
    setRevealed(false);
  };

  const knownInDeck = deck.filter((i) => known.has(i)).length;

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap gap-2">
        {TOPICS.map((t) => (
          <button key={t} className={`chip ${topic === t ? "border-indigo-500 text-indigo-300" : ""}`} onClick={() => { setTopic(t); setPos(0); setRevealed(false); }}>
            {t}
          </button>
        ))}
      </div>

      <div className="h-1.5 overflow-hidden rounded-full bg-slate-800">
        <div className="h-full bg-emerald-500 transition-all" style={{ width: `${deck.length ? (knownInDeck / deck.length) * 100 : 0}%` }} />
      </div>
      <p className="text-xs text-slate-500">{knownInDeck} of {deck.length} marked as known · card {Math.min(pos, deck.length - 1) + 1}/{deck.length}</p>

      {card && (
        <div className="card min-h-[260px]">
          <div className="flex items-center justify-between">
            <span className="chip">{card.topic}</span>
            {known.has(current) && <CheckCircle2 size={18} className="text-emerald-400" />}
          </div>
          <h2 className="mt-4 text-xl font-semibold text-white">{card.q}</h2>
          {revealed ? (
            <div className="mt-4 space-y-3">
              <p className="leading-relaxed text-slate-300">{card.a}</p>
              {card.demo && <p className="text-xs text-slate-500">See it in the code: <code className="text-emerald-300">{card.demo}</code></p>}
            </div>
          ) : (
            <button className="btn-ghost mt-6" onClick={() => setRevealed(true)}>
              <Eye size={16} /> Say your answer out loud, then reveal
            </button>
          )}
        </div>
      )}

      <div className="flex flex-wrap gap-2">
        <button className="btn-ghost" onClick={() => go(-1)}><ChevronLeft size={16} /> Prev</button>
        <button className="btn-ghost" onClick={() => go(1)}>Next <ChevronRight size={16} /></button>
        <button className="btn-ghost" onClick={toggleKnown}><CheckCircle2 size={16} /> {known.has(current) ? "Unmark" : "I know this"}</button>
        <button className="btn-ghost" onClick={shuffle}><Shuffle size={16} /> Shuffle</button>
      </div>
    </div>
  );
}

function ChunkingVisualizer() {
  const [text, setText] = useState(SAMPLE_TEXT);
  const [size, setSize] = useState(25);
  const [overlap, setOverlap] = useState(5);

  // Same sliding-window algorithm as backend/app/rag/chunking.py
  const chunks = useMemo(() => {
    const words = text.split(/\s+/).filter(Boolean);
    const step = Math.max(1, size - overlap);
    const out: { words: string[]; start: number }[] = [];
    for (let start = 0; start < words.length; start += step) {
      out.push({ words: words.slice(start, start + size), start });
      if (start + size >= words.length) break;
    }
    return out;
  }, [text, size, overlap]);

  return (
    <div className="space-y-4">
      <div className="card space-y-4">
        <textarea className="input h-28 font-mono text-xs" value={text} onChange={(e) => setText(e.target.value)} />
        <div className="grid gap-4 md:grid-cols-2">
          <label className="text-xs text-slate-400">
            Chunk size: <b className="text-slate-200">{size} words</b>
            <input type="range" min={5} max={80} value={size} onChange={(e) => { const v = +e.target.value; setSize(v); setOverlap((o) => Math.min(o, v - 1)); }} className="mt-1 w-full accent-indigo-500" />
          </label>
          <label className="text-xs text-slate-400">
            Overlap: <b className="text-slate-200">{overlap} words</b>
            <input type="range" min={0} max={size - 1} value={overlap} onChange={(e) => setOverlap(+e.target.value)} className="mt-1 w-full accent-indigo-500" />
          </label>
        </div>
        <p className="text-xs text-slate-500">
          {chunks.length} chunks. Overlapping words are <span className="rounded bg-white/20 px-1 text-white">highlighted</span>: a sentence cut at a boundary still appears whole in the next chunk. Too small = lost context; too big = noisy retrieval and higher cost.
        </p>
      </div>
      <div className="space-y-2">
        {chunks.map((c, i) => (
          <div key={i} className={`rounded-lg border border-slate-800 p-3 text-sm ${COLORS[i % COLORS.length]}`}>
            <span className="mr-2 font-mono text-xs text-slate-400">#{i + 1}</span>
            {c.words.map((w, j) => (
              <span key={j} className={i > 0 && j < overlap ? "rounded bg-white/20 px-0.5 text-white" : "text-slate-200"}>
                {w}{" "}
              </span>
            ))}
          </div>
        ))}
      </div>
    </div>
  );
}
