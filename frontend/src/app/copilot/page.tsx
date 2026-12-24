"use client";

import { useCallback, useEffect, useState } from "react";
import { Check, Copy, ExternalLink, Inbox, KeyRound, Layers, Loader2, Phone, Play, RefreshCw, ShieldAlert, Sunrise, Trash2, X } from "lucide-react";
import { API, streamSSE } from "@/lib/sse";

// ------------------------------------------------------------------ types
type Trace = { node: string; ms: number; tokens: number; detail: string };
type Analysis = {
  company: string; role: string; match_score: number; matched_skills: string[];
  missing_skills: string[]; verdict: string; reason: string; resume_tips: string[];
};
type Prep = { questions: { q: string; type?: string; answer?: string }[]; focus: string[]; pitch: string };
type Outreach = { recruiter_message: string; short_note: string; follow_up: string };
type MentorPlan = { focus: string; tasks: { task: string; minutes?: number; why?: string }[]; warning: string };
type InboxItem = { kind: string; subject: string; company: string; role: string; recruiter: string; when: string; action: string; job_id: number; match_score?: number | null };
type AlertJob = { id: number; company: string; role: string; match_score: number; link: string; source: string };
type InboxSummary = {
  configured: boolean; counts: Record<string, number>; items: InboxItem[]; alerts: string[];
  new_jobs?: AlertJob[]; auto_applied?: { id: number; company: string; role: string }[];
};
type Update = { plan?: string[]; analysis?: Analysis; prep?: Prep; outreach?: Outreach; mentor?: MentorPlan; inbox?: InboxSummary; answer?: string };
type Scored = Partial<Analysis> & { index: number; job_id?: number; link?: string; error?: string };
type BatchEvent = { type: "start"; total: number } | { type: "scored"; result: Scored } | { type: "done" } | { type: "error"; message: string };
type CopilotEvent =
  | { type: "start"; thread_id: string }
  | { type: "node"; node: string; trace: Trace | null; update: Update }
  | { type: "interrupt"; thread_id: string; payload: { message: string; outreach: Outreach } }
  | { type: "done"; answer: string }
  | { type: "error"; message: string };
type Job = {
  id: number; company: string; role: string; source: string; match_score: number | null; status: string;
  recruiter: string; phone: string; notes: string; questions: string; follow_up: string; updated_at: string; link: string;
};
type Stats = { by_status: Record<string, number>; this_week: Record<string, number>; follow_ups_due: Job[] };

const AGENTS = ["supervisor", "inbox_reader", "jd_analyst", "interview_coach", "outreach_writer", "approve_outreach", "tracker", "mentor", "finish"];
const MORNING_TASK = "Morning run: read my new job emails, add interviews and recruiter invites, then plan my day.";
const PRESETS = [
  { label: "Morning run", task: MORNING_TASK },
  { label: "Full pack", task: "Full pack: score this JD, prepare me, write the recruiter message and save it." },
  { label: "Only score", task: "Only score this JD against my profile." },
  { label: "Mentor", task: "What should I do today to get interviews and an offer fast?" },
];
const KEY_STORAGE = "copilotKey";
const today = () => new Date().toISOString().slice(0, 10);
const MIN_JD_CHARS = 150; // same limit as the API: shorter text is not a real JD
const TOP_SCORE = 70; // "Open all" only opens saved jobs at or above this match
const MAX_TABS = 15; // more tabs than this at once is hard to work through

export default function JobCopilot() {
  const [key, setKey] = useState("");
  const [keyInput, setKeyInput] = useState("");
  const [task, setTask] = useState(PRESETS[0].task);
  const [jd, setJd] = useState("");
  const [source, setSource] = useState("naukri");
  const [running, setRunning] = useState(false);
  const [status, setStatus] = useState<Record<string, "done" | "current" | "waiting">>({});
  const [trace, setTrace] = useState<Trace[]>([]);
  const [result, setResult] = useState<Update>({});
  const [approval, setApproval] = useState<{ threadId: string; outreach: Outreach } | null>(null);
  const [error, setError] = useState("");
  const [jobs, setJobs] = useState<Job[]>([]);
  const [statuses, setStatuses] = useState<string[]>([]);
  const [stats, setStats] = useState<Stats | null>(null);
  const [bulkText, setBulkText] = useState("");
  const [bulkSource, setBulkSource] = useState("naukri");
  const [bulk, setBulk] = useState<{ total: number; results: Scored[] } | null>(null);
  const [bulkRunning, setBulkRunning] = useState(false);
  const [call, setCall] = useState({ company: "", role: "", recruiter: "", phone: "", status: "called", questions: "", follow_up: "" });

  useEffect(() => setKey(localStorage.getItem(KEY_STORAGE) ?? ""), []);

  // Saved jobs worth applying to now, best match first, with a safe link to open.
  const topJobs = jobs
    .filter((j) => j.status === "saved" && (j.match_score ?? 0) >= TOP_SCORE && /^https?:\/\//i.test(j.link))
    .sort((a, b) => (b.match_score ?? 0) - (a.match_score ?? 0));

  // Every Copilot request carries the private key; the API refuses requests without it.
  const api = useCallback(
    async <T,>(path: string, init: RequestInit = {}): Promise<T> => {
      const res = await fetch(`${API}${path}`, {
        ...init,
        cache: "no-store",
        headers: { "Content-Type": "application/json", "x-copilot-key": key, ...(init.headers ?? {}) },
      });
      if (!res.ok) throw new Error((await res.json().catch(() => ({}))).detail ?? `${res.status} ${res.statusText}`);
      return (await res.json()) as T;
    },
    [key],
  );

  const refresh = useCallback(async () => {
    if (!key) return;
    try {
      const [j, s] = await Promise.all([api<{ jobs: Job[]; statuses: string[] }>("/copilot/jobs"), api<Stats>("/copilot/stats")]);
      setJobs(j.jobs);
      setStatuses(j.statuses);
      setStats(s);
      setError("");
    } catch (e) {
      setError(String(e instanceof Error ? e.message : e));
    }
  }, [api, key]);

  useEffect(() => {
    refresh();
  }, [refresh]);

  function saveKey() {
    localStorage.setItem(KEY_STORAGE, keyInput.trim());
    setKey(keyInput.trim());
    setKeyInput("");
  }

  // ---------------------------------------------------------------- agents
  function handle(ev: CopilotEvent) {
    if (ev.type === "node") {
      setStatus((s) => {
        const next = Object.fromEntries(Object.entries(s).map(([k, v]) => [k, v === "current" ? "done" : v])) as typeof s;
        next[ev.node] = "current";
        return next;
      });
      if (ev.trace) setTrace((t) => [...t, ev.trace as Trace]);
      setResult((r) => ({ ...r, ...ev.update }));
    } else if (ev.type === "interrupt") {
      setStatus((s) => ({ ...s, approve_outreach: "waiting" }));
      setApproval({ threadId: ev.thread_id, outreach: ev.payload.outreach });
    } else if (ev.type === "done") {
      setResult((r) => ({ ...r, answer: ev.answer }));
      setStatus((s) => Object.fromEntries(Object.entries(s).map(([k]) => [k, "done"])) as typeof s);
      refresh();
    } else if (ev.type === "error") {
      setError(ev.message);
    }
  }

  async function stream(path: string, body: unknown) {
    setRunning(true);
    setError("");
    try {
      await streamSSE<CopilotEvent>(path, body, handle, undefined, { "x-copilot-key": key });
    } catch (e) {
      setError(String(e instanceof Error ? e.message : e));
    } finally {
      setRunning(false);
    }
  }

  function start() {
    setStatus({});
    setTrace([]);
    setResult({});
    setApproval(null);
    stream("/copilot/run", { task, jd, source });
  }

  function morningRun() {
    setTask(MORNING_TASK);
    setJd("");
    setStatus({});
    setTrace([]);
    setResult({});
    setApproval(null);
    stream("/copilot/run", { task: MORNING_TASK, jd: "" });
  }

  // Bulk scoring: JDs separated by a line with ---. A first line starting with http is the job link.
  function parseBulk(text: string) {
    return text
      .split(/^\s*-{3,}\s*$/m)
      .map((block) => block.trim())
      .map((block) => {
        const [first, ...rest] = block.split("\n");
        return /^https?:\/\//i.test(first.trim()) ? { link: first.trim(), jd: rest.join("\n").trim() } : { link: "", jd: block };
      })
      .filter((job) => job.jd.length >= MIN_JD_CHARS && !/^\(paste .* here\)$/i.test(job.jd))
      .slice(0, 15);
  }

  async function runBulk() {
    const jobsToScore = parseBulk(bulkText);
    if (!jobsToScore.length) return;
    setBulk({ total: jobsToScore.length, results: [] });
    setBulkRunning(true);
    setError("");
    try {
      await streamSSE<BatchEvent>("/copilot/batch", { jobs: jobsToScore, source: bulkSource }, (ev) => {
        if (ev.type === "scored") setBulk((b) => (b ? { ...b, results: [...b.results, ev.result] } : b));
        else if (ev.type === "error") setError(ev.message);
      }, undefined, { "x-copilot-key": key });
    } catch (e) {
      setError(String(e instanceof Error ? e.message : e));
    } finally {
      setBulkRunning(false);
      refresh();
    }
  }

  function decide(approved: boolean) {
    if (!approval) return;
    const { threadId, outreach } = approval;
    setApproval(null);
    stream("/copilot/resume", { thread_id: threadId, approved, edits: outreach });
  }

  // ---------------------------------------------------------------- pipeline
  async function setJobStatus(job: Job, value: string) {
    await api(`/copilot/jobs/${job.id}`, { method: "POST", body: JSON.stringify({ status: value }) }).catch((e) => setError(String(e)));
    refresh();
  }

  function openAndMarkApplied(job: Job) {
    if (/^https?:\/\//i.test(job.link)) window.open(job.link, "_blank", "noopener,noreferrer");
    setJobStatus(job, "applied");
  }

  // Opens every good saved job in its own tab; you still press the site's own Apply button.
  // Only tabs the browser really opened are marked applied (a pop-up blocker returns null).
  async function openTopJobs() {
    const top = topJobs.slice(0, MAX_TABS);
    const opened = top.filter((job) => {
      const tab = window.open(job.link, "_blank");
      if (tab) tab.opener = null; // same safety as noopener, but we can still see if it opened
      return Boolean(tab);
    });
    let problem = "";
    await Promise.all(opened.map((job) =>
      api(`/copilot/jobs/${job.id}`, { method: "POST", body: JSON.stringify({ status: "applied" }) }),
    )).catch((e) => { problem = String(e instanceof Error ? e.message : e); });
    await refresh(); // refresh clears the error box, so set our message after it
    if (opened.length < top.length) {
      problem = `Your browser blocked ${top.length - opened.length} tab(s). Allow pop-ups for this site (icon at the right of the address bar), then click again.`;
    }
    if (problem) setError(problem);
  }

  // Copy instead of open: lets you paste links into the browser profile you are logged in with.
  const [copied, setCopied] = useState("");
  async function copyText(text: string, label: string) {
    try {
      await navigator.clipboard.writeText(text);
      setCopied(label);
      setTimeout(() => setCopied(""), 2000);
    } catch {
      setError("Copy failed: select the link and press Ctrl+C.");
    }
  }

  // ---------------------------------------------------------------- daily autopilot
  const [daily, setDaily] = useState<{ digest: string; sent: boolean } | null>(null);
  const [dailyRunning, setDailyRunning] = useState(false);
  const [chats, setChats] = useState<{ chat_id: string; name: string }[] | null>(null);

  async function runDailyNow() {
    setDailyRunning(true);
    try {
      setDaily(await api<{ digest: string; sent: boolean }>("/copilot/daily", { method: "POST" }));
      await refresh();
    } catch (e) {
      setError(String(e instanceof Error ? e.message : e));
    } finally {
      setDailyRunning(false);
    }
  }

  async function findChatId() {
    try {
      setChats((await api<{ chats: { chat_id: string; name: string }[] }>("/copilot/telegram/chats")).chats);
    } catch (e) {
      setError(String(e instanceof Error ? e.message : e));
    }
  }

  async function removeJob(job: Job) {
    if (!confirm(`Delete ${job.role || "job"} at ${job.company}?`)) return;
    await api(`/copilot/jobs/${job.id}`, { method: "DELETE" }).catch((e) => setError(String(e)));
    refresh();
  }

  async function logCall() {
    await api("/copilot/jobs", { method: "POST", body: JSON.stringify({ ...call, source: "recruiter call" }) })
      .then(() => setCall({ company: "", role: "", recruiter: "", phone: "", status: "called", questions: "", follow_up: "" }))
      .catch((e) => setError(String(e)));
    refresh();
  }

  const totalMs = trace.reduce((a, t) => a + t.ms, 0);
  const totalTokens = trace.reduce((a, t) => a + (t.tokens || 0), 0);

  // ---------------------------------------------------------------- locked view
  if (!key) {
    return (
      <div className="mx-auto max-w-xl space-y-4">
        <h1 className="text-2xl font-bold text-white">Job Copilot</h1>
        <div className="card space-y-3">
          <div className="flex items-center gap-2 font-semibold text-white"><KeyRound size={18} /> Private page</div>
          <p className="text-sm text-slate-400">
            Your pipeline and call log hold personal data, so this page needs the <code>COPILOT_KEY</code> from <code>backend/.env</code>. It is saved only in this browser.
          </p>
          <label className="block text-xs text-slate-400">
            Copilot key
            <input className="input mt-1" type="password" value={keyInput} onChange={(e) => setKeyInput(e.target.value)} onKeyDown={(e) => e.key === "Enter" && saveKey()} />
          </label>
          <button className="btn-primary" onClick={saveKey} disabled={!keyInput.trim()}>Unlock</button>
        </div>
      </div>
    );
  }

  return (
    <div className="mx-auto max-w-7xl space-y-6">
      <header className="flex flex-wrap items-end justify-between gap-3">
        <div>
          <p className="label">Project 3 · multi-agent</p>
          <h1 className="mt-1 text-2xl font-bold text-white">Job Copilot: a supervisor and 6 specialist agents</h1>
          <p className="mt-1 max-w-3xl text-sm text-slate-400">
            The supervisor plans which agents a task needs, sends work to each one, and re-plans from their results. A low match score skips the prep, and every recruiter message waits for your approval.
          </p>
        </div>
        <div className="flex gap-2">
          <button className="btn-primary" onClick={morningRun} disabled={running}>
            {running ? <Loader2 size={16} className="animate-spin" /> : <Sunrise size={16} />} Morning run
          </button>
          <button className="btn-ghost" onClick={() => { localStorage.removeItem(KEY_STORAGE); setKey(""); }}>Lock</button>
        </div>
      </header>

      {stats && (
        <div className="grid grid-cols-2 gap-3 md:grid-cols-6">
          {["saved", "applied", "called", "interview", "offer"].map((s) => (
            <div key={s} className="card py-3">
              <div className="label">{s}</div>
              <div className="mt-1 text-2xl font-bold text-white">{stats.by_status[s] ?? 0}</div>
              <div className="text-xs text-slate-500">{stats.this_week[s] ?? 0} this week</div>
            </div>
          ))}
          <div className="card py-3 border-amber-500/40">
            <div className="label">follow-ups due</div>
            <div className="mt-1 text-2xl font-bold text-amber-300">{stats.follow_ups_due.length}</div>
            <div className="truncate text-xs text-slate-500">{stats.follow_ups_due.map((f) => f.company).join(", ") || "none"}</div>
          </div>
        </div>
      )}

      {error && <div className="rounded-lg border border-rose-500/40 bg-rose-500/10 p-3 text-sm text-rose-300">{error}</div>}

      <div className="card space-y-3">
        <div className="flex flex-wrap gap-2">
          {PRESETS.map((p) => (
            <button key={p.label} className="chip hover:border-indigo-500" onClick={() => setTask(p.task)}>
              <b className="mr-1 text-indigo-300">{p.label}</b> {p.task}
            </button>
          ))}
        </div>
        <label className="block text-xs text-slate-400">
          Task
          <input className="input mt-1" value={task} onChange={(e) => setTask(e.target.value)} />
        </label>
        <label className="block text-xs text-slate-400">
          Job description (optional for Mentor)
          <textarea className="input mt-1 h-36 resize-y" value={jd} onChange={(e) => setJd(e.target.value)} placeholder="Paste the full JD from Naukri or Indeed…" />
        </label>
        <label className="block max-w-xs text-xs text-slate-400">
          Job site
          <select className="input mt-1" value={source} onChange={(e) => setSource(e.target.value)}>
            <option value="naukri">Naukri</option>
            <option value="indeed">Indeed</option>
            <option value="other">Other</option>
          </select>
        </label>
        <button className="btn-primary" onClick={start} disabled={running || (!task.trim() && !jd.trim())}>
          {running ? <Loader2 size={16} className="animate-spin" /> : <Play size={16} />} Run agents
        </button>
        <div className="flex flex-wrap gap-2 pt-1">
          {AGENTS.map((a) => {
            const s = status[a];
            const style = s === "current" ? "border-indigo-400 text-indigo-200" : s === "waiting" ? "border-amber-400 text-amber-200" : s === "done" ? "border-emerald-600 text-emerald-300" : "text-slate-500";
            return <span key={a} className={`chip font-mono ${style}`}>{a}</span>;
          })}
        </div>
      </div>

      <div className="grid gap-6 xl:grid-cols-2">
        <div className="space-y-4">
          {approval && (
            <div className="card border-amber-500/50 bg-amber-500/5 space-y-3">
              <div className="flex items-center gap-2 font-semibold text-amber-300"><ShieldAlert size={18} /> Approve the recruiter message</div>
              <p className="text-sm text-slate-400">The graph is paused. Edit if needed, then approve to save it with the job.</p>
              {(["recruiter_message", "short_note", "follow_up"] as const).map((f) => (
                <label key={f} className="block text-xs text-slate-400">
                  {f.replace(/_/g, " ")}
                  <textarea className="input mt-1 h-24 resize-y" value={approval.outreach[f]} onChange={(e) => setApproval({ ...approval, outreach: { ...approval.outreach, [f]: e.target.value } })} />
                </label>
              ))}
              <div className="flex gap-2">
                <button className="btn bg-emerald-600 text-white hover:bg-emerald-500" onClick={() => decide(true)}><Check size={16} /> Approve</button>
                <button className="btn bg-rose-600 text-white hover:bg-rose-500" onClick={() => decide(false)}><X size={16} /> Reject</button>
              </div>
            </div>
          )}

          {result.inbox && (
            <div className="card space-y-2">
              <div className="flex items-center gap-2 label"><Inbox size={14} /> Inbox reader</div>
              {!result.inbox.configured ? (
                <p className="text-sm text-amber-300">Gmail is not connected. Add GMAIL_ADDRESS and GMAIL_APP_PASSWORD (a Google App Password) to backend/.env and restart the API.</p>
              ) : (
                <>
                  <p className="text-sm text-slate-400">
                    {Object.entries(result.inbox.counts).map(([k, v]) => `${v} ${k}`).join(" · ") || "No new job emails since the last run."}
                  </p>
                  {result.inbox.items.map((it, i) => (
                    <div key={`${it.job_id}-${i}`} className="rounded-lg border border-slate-800 p-3 text-sm">
                      <div className="flex justify-between gap-2">
                        <b className="text-white">{it.company} · {it.role}</b>
                        <span className="flex gap-1">
                          {it.match_score != null && <span className="chip">{it.match_score}%</span>}
                          <span className={`chip ${it.kind === "interview" ? "border-emerald-600 text-emerald-300" : "border-indigo-500 text-indigo-300"}`}>{it.kind}</span>
                        </span>
                      </div>
                      {it.when && <div className="text-xs text-emerald-300">When: {it.when}</div>}
                      {it.action && <div className="text-xs text-slate-400">Do: {it.action}</div>}
                    </div>
                  ))}
                  {(result.inbox.new_jobs?.length ?? 0) > 0 && (
                    <div className="rounded-lg border border-emerald-700/50 p-3 text-sm">
                      <div className="text-xs font-semibold text-emerald-300">From your job alerts: {result.inbox.new_jobs!.length} good jobs saved to the pipeline</div>
                      <ul className="mt-1 space-y-1">
                        {result.inbox.new_jobs!.map((j) => (
                          <li key={j.id} className="flex justify-between gap-2">
                            <a className="text-indigo-300 hover:underline" href={j.link} target="_blank" rel="noopener noreferrer">{j.role} · {j.company}</a>
                            <span className="chip">{j.match_score}%</span>
                          </li>
                        ))}
                      </ul>
                    </div>
                  )}
                  {(result.inbox.auto_applied?.length ?? 0) > 0 && (
                    <p className="text-xs text-slate-400">Marked applied from confirmation emails: {result.inbox.auto_applied!.map((j) => j.company).join(", ")}</p>
                  )}
                  {result.inbox.alerts.length > 0 && (
                    <details className="text-xs text-slate-400">
                      <summary className="cursor-pointer">{result.inbox.alerts.length} job alert emails read</summary>
                      <ul className="mt-1 list-disc pl-5">{result.inbox.alerts.map((a, i) => <li key={i}>{a}</li>)}</ul>
                    </details>
                  )}
                </>
              )}
            </div>
          )}

          {result.answer && (
            <div className="card border-indigo-500/40">
              <div className="label">Summary</div>
              <p className="mt-2 whitespace-pre-wrap text-sm leading-relaxed text-slate-200">{result.answer}</p>
            </div>
          )}

          {result.analysis && (
            <div className="card space-y-2">
              <div className="flex items-center justify-between">
                <div className="label">JD analyst</div>
                <span className={`chip ${result.analysis.verdict === "apply" ? "border-emerald-600 text-emerald-300" : "border-rose-600 text-rose-300"}`}>
                  {result.analysis.match_score}% · {result.analysis.verdict}
                </span>
              </div>
              <div className="font-semibold text-white">{result.analysis.role} · {result.analysis.company}</div>
              <p className="text-sm text-slate-400">{result.analysis.reason}</p>
              <p className="text-xs text-emerald-300">Matched: {result.analysis.matched_skills.join(", ") || "–"}</p>
              <p className="text-xs text-rose-300">Missing: {result.analysis.missing_skills.join(", ") || "–"}</p>
              {result.analysis.resume_tips.length > 0 && (
                <ul className="list-disc pl-5 text-xs text-slate-400">{result.analysis.resume_tips.map((t) => <li key={t}>{t}</li>)}</ul>
              )}
            </div>
          )}

          {result.mentor && (
            <div className="card space-y-2">
              <div className="label">Mentor · today</div>
              <p className="font-semibold text-white">{result.mentor.focus}</p>
              {result.mentor.warning && <p className="text-sm text-amber-300">{result.mentor.warning}</p>}
              <ol className="list-decimal space-y-1 pl-5 text-sm text-slate-300">
                {result.mentor.tasks.map((t, i) => (
                  <li key={i}>{t.task} {t.minutes ? <span className="text-slate-500">· {t.minutes} min</span> : null}{t.why && <div className="text-xs text-slate-500">{t.why}</div>}</li>
                ))}
              </ol>
            </div>
          )}
        </div>

        <div className="space-y-4">
          {result.prep && (
            <div className="card space-y-3">
              <div className="label">Interview coach</div>
              {result.prep.focus.length > 0 && <p className="text-sm text-slate-300">Revise first: <b className="text-white">{result.prep.focus.join(", ")}</b></p>}
              {result.prep.pitch && <p className="rounded-lg bg-slate-900 p-3 text-sm text-slate-300">{result.prep.pitch}</p>}
              {result.prep.questions.map((q, i) => (
                <details key={i} className="rounded-lg border border-slate-800 p-3">
                  <summary className="cursor-pointer text-sm text-slate-200">{q.type && <span className="mr-2 text-xs text-indigo-300">{q.type}</span>}{q.q}</summary>
                  <p className="mt-2 text-sm text-slate-400">{q.answer}</p>
                </details>
              ))}
            </div>
          )}

          <div className="card">
            <div className="flex items-center justify-between">
              <div className="label">Trace</div>
              {trace.length > 0 && <span className="text-xs text-slate-500">{totalMs} ms · {totalTokens} tokens</span>}
            </div>
            {trace.length === 0 ? (
              <p className="mt-2 text-xs text-slate-500">Run the agents to see each step.</p>
            ) : (
              <table className="mt-2 w-full text-left text-xs">
                <tbody>
                  {trace.map((t, i) => (
                    <tr key={i} className="border-t border-slate-800">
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

      <div className="card space-y-3">
        <div className="flex items-center gap-2 font-semibold text-white"><Sunrise size={16} /> Daily autopilot</div>
        <p className="text-xs text-slate-400">
          Every morning (DAILY_RUN_AT in backend/.env) the server reads your job emails, saves the good jobs from your Naukri and
          Indeed alerts, scores recruiter invites, marks jobs applied from confirmation mails and sends the plan to your Telegram.
          Run it now to see today&apos;s digest.
        </p>
        <div className="flex flex-wrap gap-2">
          <button className="btn-primary text-xs" onClick={runDailyNow} disabled={dailyRunning}>
            {dailyRunning ? <Loader2 size={14} className="animate-spin" /> : <Play size={14} />} Run autopilot now
          </button>
          <button className="btn-ghost text-xs" onClick={findChatId}>Find my Telegram chat id</button>
        </div>
        {daily && (
          <div className="rounded-lg border border-slate-800 p-3">
            <div className="text-xs text-slate-500">{daily.sent ? "Sent to your Telegram ✓" : "Not sent: set TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID to get this on your phone."}</div>
            <pre className="mt-2 whitespace-pre-wrap text-sm text-slate-200">{daily.digest}</pre>
          </div>
        )}
        {chats && (
          <p className="text-xs text-slate-300">
            {chats.length ? chats.map((c) => `${c.name}: TELEGRAM_CHAT_ID=${c.chat_id}`).join(" · ") : "No chats yet: send \"hi\" to your bot in Telegram, then click again."}
          </p>
        )}
      </div>

      <div className="card space-y-3">
        <div className="flex items-center gap-2 font-semibold text-white"><Layers size={16} /> Bulk score (up to 15 jobs)</div>
        <p className="text-sm text-slate-400">
          Paste jobs separated by a line with <code>---</code>. Put the job link on the first line of each, and the full JD text under it (the app cannot open links itself). Jobs with less than {MIN_JD_CHARS} characters of JD are ignored. Every job is scored and saved; open the best ones from the pipeline.
        </p>
        <textarea className="input h-40 resize-y font-mono text-xs" value={bulkText} onChange={(e) => setBulkText(e.target.value)}
          placeholder={"https://to.indeed.com/...\nAI/ML Engineer – AppZen, Pune. 3–5 years, LangGraph, RAG...\n---\nhttps://www.naukri.com/job-listings-...\nGenAI Engineer – ..."} />
        <div className="flex flex-wrap items-end gap-3">
          <label className="block text-xs text-slate-400">
            Job site
            <select className="input mt-1" value={bulkSource} onChange={(e) => setBulkSource(e.target.value)}>
              <option value="naukri">Naukri</option>
              <option value="indeed">Indeed</option>
              <option value="other">Other</option>
            </select>
          </label>
          <button className="btn-primary" onClick={runBulk} disabled={bulkRunning || parseBulk(bulkText).length === 0}>
            {bulkRunning ? <Loader2 size={16} className="animate-spin" /> : <Layers size={16} />} Score {parseBulk(bulkText).length || ""} jobs
          </button>
        </div>
        {bulk && (
          <div className="overflow-x-auto">
            <p className="text-xs text-slate-500">{bulk.results.length} / {bulk.total} scored</p>
            <table className="mt-2 w-full min-w-[560px] text-left text-sm">
              <thead className="text-xs text-slate-400"><tr><th className="py-2 pr-2">Match</th><th className="pr-2">Company · role</th><th className="pr-2">Missing</th><th>Link</th></tr></thead>
              <tbody>
                {[...bulk.results].sort((a, b) => (b.match_score ?? -1) - (a.match_score ?? -1)).map((r) => (
                  <tr key={r.index} className="border-t border-slate-800 text-slate-300">
                    <td className={`py-2 pr-2 font-semibold ${r.verdict === "apply" ? "text-emerald-300" : "text-rose-300"}`}>{r.error ? "error" : `${r.match_score}%`}</td>
                    <td className="pr-2">{r.error ? <span className="text-rose-300">{r.error}</span> : <><div className="text-white">{r.company}</div><div className="text-xs text-slate-500">{r.role} · {r.reason}</div></>}</td>
                    <td className="pr-2 text-xs text-slate-400">{(r.missing_skills ?? []).join(", ")}</td>
                    <td>{r.link && <a className="text-indigo-300 hover:underline" href={r.link} target="_blank" rel="noopener noreferrer">open</a>}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>

      <div className="grid gap-6 xl:grid-cols-[1fr_2fr]">
        <div className="card space-y-2">
          <div className="flex items-center gap-2 font-semibold text-white"><Phone size={16} /> Log a call or interview</div>
          {(["company", "role", "recruiter", "phone"] as const).map((f) => (
            <label key={f} className="block text-xs capitalize text-slate-400">
              {f}
              <input className="input mt-1" type={f === "phone" ? "tel" : "text"} value={call[f]} onChange={(e) => setCall({ ...call, [f]: e.target.value })} />
            </label>
          ))}
          <label className="block text-xs text-slate-400">
            Status
            <select className="input mt-1" value={call.status} onChange={(e) => setCall({ ...call, status: e.target.value })}>
              {(statuses.length ? statuses : ["called", "interview"]).map((s) => <option key={s} value={s}>{s}</option>)}
            </select>
          </label>
          <label className="block text-xs text-slate-400">
            Follow up on
            <input className="input mt-1" type="date" min={today()} value={call.follow_up} onChange={(e) => setCall({ ...call, follow_up: e.target.value })} />
          </label>
          <label className="block text-xs text-slate-400">
            Questions they asked (one per line: the coach and mentor learn from these)
            <textarea className="input mt-1 h-24 resize-y" value={call.questions} onChange={(e) => setCall({ ...call, questions: e.target.value })} />
          </label>
          <button className="btn-primary" onClick={logCall} disabled={!call.company.trim()}>Save</button>
        </div>

        <div className="card">
          <div className="flex items-center justify-between">
            <div className="label">Pipeline · {jobs.length} jobs</div>
            <div className="flex items-center gap-2">
              {topJobs.length > 0 && (
                <button
                  className="btn-primary text-xs"
                  onClick={openTopJobs}
                  title={`Opens each saved job with ${TOP_SCORE}%+ match in a new tab and marks it applied. Press Apply on each site.`}
                >
                  <ExternalLink size={14} /> Open all {TOP_SCORE}%+ ({Math.min(topJobs.length, MAX_TABS)})
                </button>
              )}
              {topJobs.length > 0 && (
                <button
                  className="btn-ghost text-xs"
                  onClick={() => copyText(topJobs.map((j) => `${j.company} - ${j.role} (${j.match_score}%)\n${j.link}`).join("\n\n"), "all")}
                  title="Copy the top links to paste in another browser profile"
                >
                  <Copy size={14} /> {copied === "all" ? "Copied!" : "Copy links"}
                </button>
              )}
              <button className="btn-ghost" onClick={refresh} aria-label="Refresh pipeline"><RefreshCw size={14} /></button>
            </div>
          </div>
          {topJobs.length > 0 && (
            <p className="mt-1 text-xs text-slate-500">
              Opens the jobs in tabs, best match first. Then press the site&apos;s own Apply button in each tab: Naukri and Indeed only take applications on their sites.
            </p>
          )}
          <div className="mt-2 overflow-x-auto">
            <table className="w-full min-w-[640px] text-left text-sm">
              <thead className="text-xs text-slate-400">
                <tr><th className="py-2 pr-2">Company · role</th><th className="pr-2">Match</th><th className="pr-2">Recruiter</th><th className="pr-2">Follow up</th><th className="pr-2">Status</th><th><span className="sr-only">Actions</span></th></tr>
              </thead>
              <tbody>
                {jobs.map((j) => (
                  <tr key={j.id} className="border-t border-slate-800 text-slate-300">
                    <td className="py-2 pr-2"><div className="font-medium text-white">{j.company || "–"}</div><div className="text-xs text-slate-500">{j.role}{j.source && ` · ${j.source}`}</div></td>
                    <td className="pr-2">{j.match_score ?? "–"}{j.match_score != null && "%"}</td>
                    <td className="pr-2 text-xs">{j.recruiter}<div className="text-slate-500">{j.phone}</div></td>
                    <td className={`pr-2 text-xs ${j.follow_up && j.follow_up <= today() ? "text-amber-300" : ""}`}>{j.follow_up || "–"}</td>
                    <td className="pr-2">
                      <select className="input py-1 text-xs" value={j.status} onChange={(e) => setJobStatus(j, e.target.value)} aria-label={`Status of ${j.company}`}>
                        {statuses.map((s) => <option key={s} value={s}>{s}</option>)}
                      </select>
                    </td>
                    <td className="whitespace-nowrap">
                      {j.status === "saved" && (
                        <button className="btn-ghost text-xs" onClick={() => openAndMarkApplied(j)} title={j.link ? "Open the job and mark it applied" : "Mark applied"}>
                          {j.link ? <ExternalLink size={14} /> : <Check size={14} />} Apply
                        </button>
                      )}
                      {/^https?:\/\//i.test(j.link) && (
                        <button className="btn-ghost text-xs" onClick={() => copyText(j.link, `job-${j.id}`)} title={j.link} aria-label={`Copy link for ${j.company}`}>
                          <Copy size={14} /> {copied === `job-${j.id}` ? "Copied!" : "Link"}
                        </button>
                      )}
                      <button className="btn-ghost" onClick={() => removeJob(j)} aria-label={`Delete ${j.company}`}><Trash2 size={14} /></button>
                    </td>
                  </tr>
                ))}
                {jobs.length === 0 && <tr><td colSpan={6} className="py-4 text-center text-xs text-slate-500">No jobs yet. Run a Full pack on a JD or log a call.</td></tr>}
              </tbody>
            </table>
          </div>
        </div>
      </div>
    </div>
  );
}
