"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { Activity, BookOpen, Bot, BriefcaseBusiness, FileSearch, FlaskConical, GitBranch, Images, LayoutDashboard, ListChecks, ShieldCheck, Wrench } from "lucide-react";
import HealthBadge from "./HealthBadge";

const NAV = [
  { href: "/", label: "Overview", icon: LayoutDashboard },
  { href: "/rag", label: "RAG Lab", icon: FileSearch },
  { href: "/lab", label: "Experiment Lab", icon: FlaskConical },
  { href: "/multimodal", label: "Multimodal RAG", icon: Images },
  { href: "/agent", label: "Agent Studio", icon: Bot },
  { href: "/tools", label: "Tool Calling", icon: Wrench },
  { href: "/copilot", label: "Job Copilot", icon: BriefcaseBusiness },
  { href: "/eval", label: "Evaluation", icon: ListChecks },
  { href: "/guardrails", label: "Guardrails", icon: ShieldCheck },
  { href: "/monitoring", label: "Monitoring", icon: Activity },
  { href: "/devops", label: "DevOps & Deploy", icon: GitBranch },
  { href: "/study", label: "Study Mode", icon: BookOpen },
];

export default function Sidebar() {
  const pathname = usePathname();
  return (
    <aside className="sticky top-0 hidden h-screen w-60 shrink-0 flex-col border-r border-slate-800 bg-slate-950 p-4 md:flex">
      <div className="mb-8 px-2">
        <div className="text-sm font-semibold text-white">Agentic AI Portfolio</div>
        <div className="text-xs text-slate-500">RAG · LangGraph · FastAPI · AWS</div>
      </div>
      <nav className="flex flex-col gap-1">
        {NAV.map(({ href, label, icon: Icon }) => {
          const active = href === "/" ? pathname === "/" : pathname.startsWith(href);
          return (
            <Link
              key={href}
              href={href}
              className={`flex items-center gap-3 rounded-lg px-3 py-2 text-sm transition ${
                active ? "bg-indigo-600/20 text-indigo-300" : "text-slate-400 hover:bg-slate-900 hover:text-slate-200"
              }`}
            >
              <Icon size={16} />
              {label}
            </Link>
          );
        })}
      </nav>
      <div className="mt-auto">
        <HealthBadge />
      </div>
    </aside>
  );
}
