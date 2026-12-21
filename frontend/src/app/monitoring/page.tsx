"use client";

import { useCallback, useEffect, useState } from "react";
import { getJSON } from "@/lib/sse";

type Call = { model: string; ms: number; tokens_in: number; tokens_out: number; cost_usd: number; error: string };
type Req = { route: string; time: string; status: "ok" | "blocked" | "error" | "cancelled"; ms: number; calls: Call[] };
type Report = {
  summary: { requests: number; errors: number; blocked: number; p50_ms: number; p95_ms: number; tokens: number; cost_usd: number };
  requests: Req[];
};

const STATUS_STYLE = { ok: "text-emerald-400", blocked: "text-amber-300", error: "text-rose-400", cancelled: "text-slate-500" };
const seconds = (ms: number) => `${(ms / 1000).toFixed(1)} s`;
const dollars = (n: number) => `$${n.toFixed(n < 0.01 ? 5 : 3)}`;

export default function Monitoring() {
  const [data, setData] = useState<Report | null>(null);
  const [error, setError] = useState("");

  const load = useCallback(() => {
    getJSON<Report>("/monitor").then((r) => { setData(r); setError(""); }).catch((e) => setError(String(e)));
  }, []);

  useEffect(() => {
    load();
    const id = setInterval(load, 5000);
    return () => clearInterval(id);
  }, [load]);

  const s = data?.summary;
  const tiles = s && [
    { name: "Requests", value: String(s.requests), note: `${s.errors} errors, ${s.blocked} blocked` },
    { name: "Typical time (p50)", value: seconds(s.p50_ms), note: "Half of the requests are faster" },
    { name: "Slow time (p95)", value: seconds(s.p95_ms), note: "95% of the requests are faster" },
    { name: "Tokens", value: s.tokens.toLocaleString("en-IN"), note: `About ${dollars(s.cost_usd)} at list prices` },
  ];

  return (
    <div className="mx-auto max-w-6xl space-y-6">
      <header>
        <h1 className="text-2xl font-bold text-white">Monitoring</h1>
        <p className="mt-1 max-w-3xl text-sm text-slate-400">
          Time, tokens and cost of the last 200 requests since the API started. Questions are not stored, because they can contain private information.
        </p>
      </header>

      {error && <div className="rounded-lg border border-rose-500/40 bg-rose-500/10 p-3 text-sm text-rose-300">{error}</div>}

      {tiles && (
        <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
          {tiles.map((t) => (
            <div key={t.name} className="card">
              <div className="text-xs text-slate-400">{t.name}</div>
              <div className="mt-1 text-2xl font-bold tabular-nums text-white">{t.value}</div>
              <div className="mt-1 text-xs text-slate-500">{t.note}</div>
            </div>
          ))}
        </div>
      )}

      {data && (
        <section className="card overflow-x-auto">
          <h2 className="font-semibold text-white">Requests</h2>
          {data.requests.length === 0 ? (
            <p className="mt-2 text-sm text-slate-500">No requests yet. Ask something in Tool Calling, then come back.</p>
          ) : (
            <table className="mt-3 w-full min-w-[720px] text-left text-sm">
              <thead className="text-xs text-slate-400">
                <tr>
                  <th className="py-2 pr-3 font-medium">Time</th>
                  <th className="py-2 pr-3 font-medium">Feature</th>
                  <th className="py-2 pr-3 font-medium">Status</th>
                  <th className="py-2 pr-3 text-right font-medium">Total time</th>
                  <th className="py-2 pr-3 font-medium">LLM calls</th>
                  <th className="py-2 pr-3 text-right font-medium">Tokens in / out</th>
                  <th className="py-2 text-right font-medium">Est. cost</th>
                </tr>
              </thead>
              <tbody>
                {data.requests.map((r, i) => (
                  <tr key={`${r.time}-${data.requests.length - i}`} className="border-t border-slate-800 align-top tabular-nums text-slate-300">
                    <td className="py-2 pr-3 text-slate-500">{new Date(r.time).toLocaleTimeString()}</td>
                    <td className="py-2 pr-3">{r.route}</td>
                    <td className={`py-2 pr-3 ${STATUS_STYLE[r.status]}`}>{r.status}</td>
                    <td className="whitespace-nowrap py-2 pr-3 text-right">{seconds(r.ms)}</td>
                    <td className="py-2 pr-3 text-xs text-slate-400">
                      {r.calls.length === 0 ? "none" : (
                        <details>
                          <summary className="cursor-pointer">{r.calls.length} {r.calls.length === 1 ? "call" : "calls"}</summary>
                          <ol className="mt-1 space-y-0.5">
                            {r.calls.map((c, n) => <li key={n}>{n + 1}. {c.model}: {seconds(c.ms)}{c.error && <span className="text-rose-400"> {c.error}</span>}</li>)}
                          </ol>
                        </details>
                      )}
                    </td>
                    <td className="py-2 pr-3 text-right">{r.calls.reduce((a, c) => a + c.tokens_in, 0)} / {r.calls.reduce((a, c) => a + c.tokens_out, 0)}</td>
                    <td className="py-2 text-right">{dollars(r.calls.reduce((a, c) => a + c.cost_usd, 0))}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
        </section>
      )}
    </div>
  );
}
