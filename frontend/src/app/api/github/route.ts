/**
 * Live GitHub data for the DevOps page.
 * Runs on the server so an optional GITHUB_TOKEN never reaches the browser.
 */
export const dynamic = "force-dynamic";

type Repo = { name: string; html_url: string; description: string | null; language: string | null; pushed_at: string; stargazers_count: number };
type Commit = { sha: string; html_url: string; commit: { message: string; author: { name: string; date: string } } };
type Run = { id: number; name: string; html_url: string; status: string; conclusion: string | null; head_branch: string; created_at: string; display_title: string };

export async function GET() {
  const user = process.env.GITHUB_USER;
  const repo = process.env.GITHUB_REPO;
  if (!user || user === "your-github-username") {
    return Response.json({ configured: false });
  }

  const headers: Record<string, string> = {
    Accept: "application/vnd.github+json",
    "User-Agent": "agentic-portfolio",
  };
  if (process.env.GITHUB_TOKEN) headers.Authorization = `Bearer ${process.env.GITHUB_TOKEN}`;

  const gh = async <T,>(path: string): Promise<T> => {
    const res = await fetch(`https://api.github.com${path}`, { headers, cache: "no-store" });
    if (!res.ok) throw new Error(`GitHub ${res.status} for ${path}`);
    return (await res.json()) as T;
  };

  const [repos, commits, runs] = await Promise.allSettled([
    gh<Repo[]>(`/users/${user}/repos?sort=pushed&per_page=8`),
    repo ? gh<Commit[]>(`/repos/${user}/${repo}/commits?per_page=6`) : Promise.resolve([] as Commit[]),
    repo ? gh<{ workflow_runs: Run[] }>(`/repos/${user}/${repo}/actions/runs?per_page=5`) : Promise.resolve({ workflow_runs: [] }),
  ]);

  return Response.json({
    configured: true,
    user,
    repo,
    repos: repos.status === "fulfilled" ? repos.value : [],
    commits: commits.status === "fulfilled" ? commits.value : [],
    runs: runs.status === "fulfilled" ? runs.value.workflow_runs : [],
    errors: [repos, commits, runs].filter((r) => r.status === "rejected").map((r) => String((r as PromiseRejectedResult).reason)),
  });
}
