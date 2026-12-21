"use client";

/** Live view of the LangGraph workflow. Node layout mirrors backend/app/agent/graph.py. */

export type NodeStatus = "idle" | "done" | "current" | "waiting" | "error";

const W = 150;
const H = 40;

const NODES: Record<string, { x: number; y: number; label: string }> = {
  __start__: { x: 400, y: 30, label: "START" },
  router: { x: 400, y: 105, label: "router" },
  retrieve_docs: { x: 110, y: 215, label: "retrieve_docs" },
  generate_sql: { x: 270, y: 215, label: "generate_sql" },
  validate_sql: { x: 270, y: 295, label: "validate_sql" },
  execute_sql: { x: 270, y: 375, label: "execute_sql" },
  plan_action: { x: 590, y: 215, label: "plan_action" },
  human_approval: { x: 590, y: 295, label: "human_approval" },
  execute_action: { x: 590, y: 375, label: "execute_action" },
  respond: { x: 400, y: 470, label: "respond" },
  __end__: { x: 400, y: 545, label: "END" },
};

const EDGES: { from: string; to: string; label?: string; loop?: boolean }[] = [
  { from: "__start__", to: "router" },
  { from: "router", to: "retrieve_docs", label: "docs" },
  { from: "router", to: "generate_sql", label: "data" },
  { from: "router", to: "plan_action", label: "action" },
  { from: "router", to: "respond", label: "chat" },
  { from: "retrieve_docs", to: "respond" },
  { from: "generate_sql", to: "validate_sql" },
  { from: "validate_sql", to: "execute_sql", label: "ok" },
  { from: "validate_sql", to: "generate_sql", label: "fix", loop: true },
  { from: "execute_sql", to: "generate_sql", label: "error", loop: true },
  { from: "execute_sql", to: "respond" },
  { from: "plan_action", to: "human_approval" },
  { from: "human_approval", to: "execute_action" },
  { from: "execute_action", to: "respond" },
  { from: "respond", to: "__end__" },
];

const STYLE: Record<NodeStatus, { fill: string; stroke: string; text: string }> = {
  idle: { fill: "#0f172a", stroke: "#334155", text: "#94a3b8" },
  done: { fill: "#052e2b", stroke: "#10b981", text: "#a7f3d0" },
  current: { fill: "#1e1b4b", stroke: "#818cf8", text: "#e0e7ff" },
  waiting: { fill: "#3b2a06", stroke: "#f59e0b", text: "#fde68a" },
  error: { fill: "#3b0d16", stroke: "#f43f5e", text: "#fecdd3" },
};

function edgePath(from: string, to: string, loop?: boolean): string {
  const a = NODES[from];
  const b = NODES[to];
  if (loop) {
    // Curve around the left side of the SQL column.
    const x1 = a.x - W / 2;
    const x2 = b.x - W / 2;
    const bulge = from === "execute_sql" ? 70 : 40;
    return `M ${x1} ${a.y} C ${x1 - bulge} ${a.y}, ${x2 - bulge} ${b.y}, ${x2} ${b.y}`;
  }
  const y1 = a.y + (from.startsWith("__") ? 14 : H / 2);
  const y2 = b.y - (to.startsWith("__") ? 14 : H / 2);
  const midY = (y1 + y2) / 2;
  return `M ${a.x} ${y1} C ${a.x} ${midY}, ${b.x} ${midY}, ${b.x} ${y2}`;
}

export default function AgentGraph({ path, status }: { path: string[]; status: Record<string, NodeStatus> }) {
  // An edge is "taken" if its two nodes appear consecutively in the executed path.
  const taken = new Set<string>();
  for (let i = 1; i < path.length; i++) taken.add(`${path[i - 1]}>${path[i]}`);

  return (
    <svg viewBox="0 0 800 580" className="h-auto w-full">
      <defs>
        <marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
          <path d="M 0 0 L 10 5 L 0 10 z" fill="#475569" />
        </marker>
        <marker id="arrow-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
          <path d="M 0 0 L 10 5 L 0 10 z" fill="#10b981" />
        </marker>
      </defs>

      {EDGES.map((e) => {
        const on = taken.has(`${e.from}>${e.to}`);
        const d = edgePath(e.from, e.to, e.loop);
        const a = NODES[e.from];
        const b = NODES[e.to];
        const lx = e.loop ? a.x - W / 2 - (e.from === "execute_sql" ? 62 : 38) : (a.x + b.x) / 2 + 6;
        const ly = e.loop ? (a.y + b.y) / 2 : (a.y + b.y) / 2 - 4;
        return (
          <g key={`${e.from}-${e.to}`}>
            <path d={d} fill="none" stroke={on ? "#10b981" : "#334155"} strokeWidth={on ? 2.5 : 1.5} strokeDasharray={e.loop ? "5 4" : undefined} markerEnd={on ? "url(#arrow-on)" : "url(#arrow)"} />
            {e.label && (
              <text x={lx} y={ly} fontSize="11" fill={on ? "#6ee7b7" : "#64748b"} textAnchor="middle">
                {e.label}
              </text>
            )}
          </g>
        );
      })}

      {Object.entries(NODES).map(([id, n]) => {
        const terminal = id.startsWith("__");
        const st = STYLE[status[id] ?? (terminal && path.includes(id) ? "done" : "idle")];
        if (terminal) {
          return (
            <g key={id}>
              <circle cx={n.x} cy={n.y} r={14} fill={st.fill} stroke={st.stroke} strokeWidth={1.5} />
              <text x={n.x + 22} y={n.y + 4} fontSize="11" fill="#64748b">{n.label}</text>
            </g>
          );
        }
        return (
          <g key={id}>
            <rect x={n.x - W / 2} y={n.y - H / 2} width={W} height={H} rx={10} fill={st.fill} stroke={st.stroke} strokeWidth={status[id] && status[id] !== "idle" ? 2 : 1.2}>
              {(status[id] === "current" || status[id] === "waiting") && (
                <animate attributeName="stroke-opacity" values="1;0.35;1" dur="1.2s" repeatCount="indefinite" />
              )}
            </rect>
            <text x={n.x} y={n.y + 4} fontSize="13" fontFamily="ui-monospace, monospace" fill={st.text} textAnchor="middle">
              {n.label}
            </text>
          </g>
        );
      })}
    </svg>
  );
}
