"use client";

import { useEffect, useState } from "react";
import { getJSON } from "@/lib/sse";

type Health = {
  status: string;
  chunks_indexed: number;
  llm: { configured: boolean; primary: string | null; fallbacks: string[] };
};

export default function HealthBadge() {
  const [health, setHealth] = useState<Health | null>(null);
  const [error, setError] = useState(false);

  useEffect(() => {
    const load = () =>
      getJSON<Health>("/health")
        .then((h) => {
          setHealth(h);
          setError(false);
        })
        .catch(() => setError(true));
    load();
    const id = setInterval(load, 15000);
    return () => clearInterval(id);
  }, []);

  const dot = error ? "bg-rose-500" : health ? "bg-emerald-500" : "bg-amber-500";
  return (
    <div className="rounded-lg border border-slate-800 p-3 text-xs">
      <div className="flex items-center gap-2 font-medium text-slate-300">
        <span className={`h-2 w-2 rounded-full ${dot}`} />
        {error ? "API offline" : health ? "API online" : "Connecting…"}
      </div>
      {health && (
        <div className="mt-2 space-y-0.5 text-slate-500">
          <div>
            LLM: {health.llm.configured ? health.llm.primary : <span className="text-amber-400">no key set</span>}
            {health.llm.fallbacks.length > 0 && ` → ${health.llm.fallbacks.join(" → ")}`}
          </div>
          <div>Chunks indexed: {health.chunks_indexed}</div>
        </div>
      )}
    </div>
  );
}
