/**
 * Reverse proxy: browser -> Next.js server -> Python API.
 * Why: one public URL, no CORS, and the backend can stay on an internal network (Azure internal ingress).
 */
export const dynamic = "force-dynamic";

const backendUrl = () => process.env.BACKEND_URL ?? "http://127.0.0.1:8000";

async function proxy(req: Request, ctx: { params: Promise<{ path: string[] }> }) {
  const { path } = await ctx.params;
  const search = new URL(req.url).search;
  const headers = new Headers(req.headers);
  headers.delete("host");
  headers.delete("connection");

  const hasBody = !["GET", "HEAD"].includes(req.method);
  try {
    const upstream = await fetch(`${backendUrl()}/${path.join("/")}${search}`, {
      method: req.method,
      headers,
      body: hasBody ? await req.arrayBuffer() : undefined,
      cache: "no-store",
    });
    const out = new Headers(upstream.headers);
    out.delete("content-encoding");
    out.delete("content-length");
    // Stream the body straight through (needed for Server-Sent Events).
    return new Response(upstream.body, { status: upstream.status, headers: out });
  } catch {
    return Response.json(
      { detail: `Backend not reachable at ${backendUrl()}. Is the API running?` },
      { status: 502 },
    );
  }
}

export { proxy as GET, proxy as POST, proxy as DELETE };
