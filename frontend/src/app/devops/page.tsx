"use client";

import { useCallback, useEffect, useState } from "react";
import { CheckCircle2, CircleDashed, Copy, ExternalLink, GitCommit, RefreshCw, XCircle } from "lucide-react";
import { RUNBOOK } from "@/lib/commands";

type Repo = { name: string; html_url: string; description: string | null; language: string | null; pushed_at: string };
type Commit = { sha: string; html_url: string; commit: { message: string; author: { name: string; date: string } } };
type Run = { id: number; name: string; html_url: string; status: string; conclusion: string | null; head_branch: string; created_at: string; display_title: string };
type GitHubData =
  | { configured: false }
  | { configured: true; user: string; repo?: string; repos: Repo[]; commits: Commit[]; runs: Run[]; errors: string[] };

function ago(iso: string) {
  const s = Math.max(1, Math.round((Date.now() - new Date(iso).getTime()) / 1000));
  if (s < 60) return `${s}s ago`;
  if (s < 3600) return `${Math.round(s / 60)}m ago`;
  if (s < 86400) return `${Math.round(s / 3600)}h ago`;
  return `${Math.round(s / 86400)}d ago`;
}

function RunIcon({ run }: { run: Run }) {
  if (run.status !== "completed") return <CircleDashed size={16} className="animate-spin text-amber-400" />;
  if (run.conclusion === "success") return <CheckCircle2 size={16} className="text-emerald-400" />;
  return <XCircle size={16} className="text-rose-400" />;
}

export default function DevOps() {
  const [data, setData] = useState<GitHubData | null>(null);
  const [loading, setLoading] = useState(false);
  const [copied, setCopied] = useState("");

  const load = useCallback(async () => {
    setLoading(true);
    try {
      setData(await (await fetch("/api/github", { cache: "no-store" })).json());
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    load();
    const id = setInterval(load, 20000); // live: picks up your push and the CI run
    return () => clearInterval(id);
  }, [load]);

  const copy = (cmd: string) => {
    navigator.clipboard.writeText(cmd);
    setCopied(cmd);
    setTimeout(() => setCopied(""), 1500);
  };

  return (
    <div className="mx-auto max-w-7xl space-y-6">
      <header className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <p className="label">Project 3</p>
          <h1 className="mt-1 text-2xl font-bold text-white">DevOps & Deploy</h1>
          <p className="mt-1 max-w-3xl text-sm text-slate-400">
            Run the commands in the VS Code terminal next to this page. The GitHub panel refreshes every 20 seconds, so the interviewer sees your commit and the CI pipeline appear live.
          </p>
        </div>
        <button className="btn-ghost" onClick={load} disabled={loading}>
          <RefreshCw size={16} className={loading ? "animate-spin" : ""} /> Refresh
        </button>
      </header>

      <div className="grid gap-6 xl:grid-cols-[1fr_420px]">
        {/* ---------- Runbook ---------- */}
        <div className="space-y-4">
          {RUNBOOK.map((group) => (
            <section key={group.title} className="card">
              <h2 className="font-semibold text-white">{group.title}</h2>
              <p className="mt-1 text-xs text-slate-500">{group.intro}</p>
              <ul className="mt-4 space-y-2">
                {group.commands.map((c) => (
                  <li key={c.cmd} className="rounded-lg border border-slate-800 bg-slate-950/60 p-3">
                    <div className="flex items-center justify-between gap-3">
                      <code className="font-mono text-sm text-emerald-300">$ {c.cmd}</code>
                      <button className="shrink-0 text-slate-500 hover:text-slate-200" onClick={() => copy(c.cmd)} title="Copy">
                        {copied === c.cmd ? <CheckCircle2 size={15} className="text-emerald-400" /> : <Copy size={15} />}
                      </button>
                    </div>
                    <p className="mt-1 text-xs text-slate-400">{c.what}</p>
                  </li>
                ))}
              </ul>
            </section>
          ))}
        </div>

        {/* ---------- Live GitHub ---------- */}
        <aside className="space-y-4">
          {data && !data.configured && (
            <div className="card text-sm text-slate-400">
              Set <code className="text-emerald-300">GITHUB_USER</code> and <code className="text-emerald-300">GITHUB_REPO</code> in <code>frontend/.env.local</code> to show your live repositories, commits and CI runs.
            </div>
          )}
          {data?.configured && (
            <>
              <section className="card">
                <div className="label">GitHub Actions · {data.repo}</div>
                <ul className="mt-3 space-y-2">
                  {data.runs.length === 0 && <li className="text-xs text-slate-500">No workflow runs yet. Push to trigger CI.</li>}
                  {data.runs.map((r) => (
                    <li key={r.id}>
                      <a href={r.html_url} target="_blank" rel="noreferrer" className="flex items-start gap-2 text-sm hover:text-white">
                        <RunIcon run={r} />
                        <span className="min-w-0 flex-1">
                          <span className="block truncate text-slate-200">{r.display_title}</span>
                          <span className="text-xs text-slate-500">{r.name} · {r.head_branch} · {ago(r.created_at)}</span>
                        </span>
                      </a>
                    </li>
                  ))}
                </ul>
              </section>

              <section className="card">
                <div className="label">Latest commits</div>
                <ul className="mt-3 space-y-2">
                  {data.commits.map((c) => (
                    <li key={c.sha}>
                      <a href={c.html_url} target="_blank" rel="noreferrer" className="flex items-start gap-2 text-sm hover:text-white">
                        <GitCommit size={16} className="mt-0.5 shrink-0 text-indigo-400" />
                        <span className="min-w-0">
                          <span className="block truncate text-slate-200">{c.commit.message.split("\n")[0]}</span>
                          <span className="font-mono text-xs text-slate-500">{c.sha.slice(0, 7)}</span>
                          <span className="text-xs text-slate-500"> · {c.commit.author.name} · {ago(c.commit.author.date)}</span>
                        </span>
                      </a>
                    </li>
                  ))}
                </ul>
              </section>

              <section className="card">
                <div className="label">Repositories · {data.user}</div>
                <ul className="mt-3 space-y-2">
                  {data.repos.map((r) => (
                    <li key={r.name}>
                      <a href={r.html_url} target="_blank" rel="noreferrer" className="group block">
                        <span className="flex items-center gap-1.5 text-sm text-slate-200 group-hover:text-white">
                          {r.name} <ExternalLink size={12} className="text-slate-500" />
                        </span>
                        <span className="text-xs text-slate-500">{r.language ?? "—"} · pushed {ago(r.pushed_at)}</span>
                      </a>
                    </li>
                  ))}
                </ul>
              </section>

              {data.errors.length > 0 && <p className="text-xs text-amber-400">{data.errors.join(" · ")}</p>}
            </>
          )}
        </aside>
      </div>
    </div>
  );
}
