import Link from "next/link";
import { ArrowRight } from "lucide-react";
import { profile, projects, stack } from "@/lib/profile";

const ARCH = [
  { title: "Browser", items: ["Next.js + TypeScript UI", "Streams events (SSE)"] },
  { title: "Next.js server", items: ["Reverse proxy /api/backend", "GitHub API (server-side token)"] },
  { title: "FastAPI (async)", items: ["/rag/* hybrid RAG", "/agent/* LangGraph workflow", "/tools/* tool-calling agent", "/eval/* quality tests"] },
  { title: "AI layer", items: ["Groq → OpenAI / Azure fallback", "bge embeddings + reranker", "ChromaDB + BM25 · SQLite"] },
];

export default function Overview() {
  return (
    <div className="mx-auto max-w-6xl space-y-10">
      <section>
        <p className="label">Portfolio</p>
        <h1 className="mt-2 text-3xl font-bold text-white">{profile.name}</h1>
        <p className="mt-1 text-indigo-300">{profile.title}</p>
        <p className="mt-4 max-w-3xl text-slate-400">{profile.summary}</p>
        <div className="mt-4 flex gap-3 text-sm">
          <a className="btn-ghost" href={profile.links.github} target="_blank" rel="noreferrer">GitHub</a>
        </div>
      </section>

      <section className="grid gap-4 md:grid-cols-3">
        {projects.map((p) => (
          <Link key={p.name} href={p.href} className="card group transition hover:border-indigo-500/60">
            <div className="flex items-center justify-between">
              <h2 className="font-semibold text-white">{p.name}</h2>
              <ArrowRight size={16} className="text-slate-500 transition group-hover:translate-x-1 group-hover:text-indigo-400" />
            </div>
            <p className="mt-2 text-sm text-slate-400">{p.summary}</p>
            <div className="mt-4 flex flex-wrap gap-1.5">
              {p.tags.map((t) => (
                <span key={t} className="chip">{t}</span>
              ))}
            </div>
          </Link>
        ))}
      </section>

      <section className="card">
        <h2 className="font-semibold text-white">System architecture</h2>
        <p className="mt-1 text-sm text-slate-400">Two containers (UI and API) plus Caddy for HTTPS, deployed on AWS Lightsail with Docker Compose. The API is only reachable through the UI.</p>
        <div className="mt-6 flex flex-col items-stretch gap-3 lg:flex-row lg:items-center">
          {ARCH.map((box, i) => (
            <div key={box.title} className="flex flex-1 flex-col items-center gap-3 lg:flex-row">
              <div className="w-full rounded-lg border border-indigo-500/30 bg-indigo-500/5 p-4">
                <div className="text-sm font-semibold text-indigo-300">{box.title}</div>
                <ul className="mt-2 space-y-1 text-xs text-slate-400">
                  {box.items.map((it) => (
                    <li key={it}>{it}</li>
                  ))}
                </ul>
              </div>
              {i < ARCH.length - 1 && <ArrowRight className="shrink-0 rotate-90 text-slate-600 lg:rotate-0" size={18} />}
            </div>
          ))}
        </div>
      </section>

      <section className="card">
        <h2 className="font-semibold text-white">Tech stack</h2>
        <div className="mt-4 grid gap-5 md:grid-cols-2 lg:grid-cols-3">
          {Object.entries(stack).map(([group, items]) => (
            <div key={group}>
              <div className="label">{group}</div>
              <div className="mt-2 flex flex-wrap gap-1.5">
                {items.map((s) => (
                  <span key={s} className="chip">{s}</span>
                ))}
              </div>
            </div>
          ))}
        </div>
      </section>
    </div>
  );
}
