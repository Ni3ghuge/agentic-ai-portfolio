# Agentic AI Portfolio

A working showcase of production GenAI patterns: **hybrid RAG**, a **LangGraph multi-route agent** with self-correcting Text-to-SQL and **human-in-the-loop approval**, streamed live to a **Next.js + TypeScript** UI, containerised with **Docker**, tested in **GitHub Actions** and deployed on **AWS Lightsail**.

**Live demo:** https://13-206-30-13.sslip.io

| Page | What it shows |
|---|---|
| **RAG Lab** | Query embedding → vector search (Chroma/HNSW) + BM25 → Reciprocal Rank Fusion → cross-encoder rerank → cited answer. Every step is visible with scores and latency. |
| **RAG Experiment Lab** | Compare 6 chunking methods, 4 search methods, query rewriting, fusion and reranking on 31 fixed questions: context recall and precision, MRR, faithfulness, speed. |
| **Agent Studio** | A live LangGraph execution graph: router, docs RAG, Text-to-SQL with validator and retry loop, ticket creation that pauses for approval, per-node trace (ms, tokens). |
| **Tool Calling** | An agent where the LLM chooses its own tools (policy search, order lookup, read-only SQL), with a step limit and chat memory. |
| **Evaluation** | Retrieval, routing, Text-to-SQL, answer and guardrail tests on a fixed question set, plus a comparison of four search methods. |
| **Guardrails** | Masks personal data and blocks prompt injection with rules plus an LLM check, before any agent runs. |
| **Monitoring** | Time (p50/p95), tokens, estimated cost and status of each request. |
| **DevOps & Deploy** | Git, Docker and deployment runbook with explanations, plus live GitHub commits and CI runs. |
| **Study Mode** | Interview flashcards linked to the code, and a chunking visualizer. |

## Architecture

```
Browser (Next.js, TypeScript, Tailwind)
   │  fetch + Server-Sent Events
   ▼
Next.js server ── /api/backend/* reverse proxy (no CORS, API stays private)
   │             └ /api/github (server-side token)
   ▼
FastAPI (async) ── /rag/*   hybrid retrieval pipeline
   │            ├─ /agent/* LangGraph workflow + MemorySaver checkpointer
   │            ├─ /tools/* tool-calling agent (the LLM picks the tools)
   │            ├─ /eval/*  evaluation suites
   │            └─ /lab/*   RAG experiments
   ▼
LLM: Groq (gpt-oss-120b) → fallback OpenAI / Azure OpenAI
Embeddings: bge-small (ONNX, local) · Reranker: ms-marco MiniLM cross-encoder
Stores: ChromaDB (vectors) + BM25 (keywords) · SQLite (demo sales data, tickets)
```

## Run locally (3 terminals)

**1. Backend**
```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt
copy .env.example .env        # then put your GROQ_API_KEY in .env (free: https://console.groq.com/keys)
uvicorn app.main:app --port 8000
```
The first start downloads the embedding models (about 200 MB) and indexes the sample documents.

**2. Frontend**
```powershell
cd frontend
npm install
copy .env.example .env.local  # set GITHUB_USER and GITHUB_REPO
npm run dev
```
Open http://localhost:3000

**3. Tests**
```powershell
cd backend
pytest -q
```
The agent tests use a scripted fake LLM, so they need no API key.

**4. Evaluation**
```powershell
cd backend
python -m app.eval.run retrieval   # no API key needed
python -m app.eval.run             # all suites
```
Questions and expected results are in `backend/app/eval/dataset.json`.

## Run with Docker
```powershell
docker compose up --build -d
docker compose ps
```
Open http://localhost:3000. The API has no published port; only the UI container can reach it.

## Deploy
**Live: AWS Lightsail** (Ubuntu, 2 vCPU / 2 GB). The same Docker Compose file runs on the server, with Caddy in front for automatic HTTPS:
```bash
docker compose build api && docker compose build ui   # one at a time on a small server
docker compose up -d
docker run -d --name portfolio-caddy --restart unless-stopped --network portfolio_default \
  -p 80:80 -p 443:443 -v portfolio_caddy:/data caddy:2 \
  caddy reverse-proxy --from <ip-with-dashes>.sslip.io --to ui:3000
```
The API keys live in `backend/.env` on the server only, never in Git or the image.

**Azure Container Apps:** see [docs/DEPLOY_AZURE.md](docs/DEPLOY_AZURE.md) for scale-to-zero containers with a private API.

## Project structure
```
backend/
  app/
    main.py            FastAPI routes, SSE streaming
    config.py          settings from environment variables
    llm.py             provider fallback chain
    guardrails.py      input checks: personal data, prompt injection
    monitor.py         time, tokens and cost per request
    rag/               chunking, embeddings/reranker, Chroma + BM25 store, hybrid retriever, pipeline
    agent/             LangGraph workflow, tool-calling agent, SQL safety, demo DB seed
    lab/               experiment lab: chunkers, configurable search, metrics, documents and questions
    eval/              question set, metrics, evaluation suites, command-line runner
    data/sample_docs/  fictional company policies
  tests/               unit tests + agent workflow tests
frontend/
  src/app/             pages (rag, lab, agent, tools, eval, guardrails, monitoring, devops, study) + API routes (proxy, github)
  src/components/      AgentGraph (live SVG), Sidebar, HealthBadge
  src/lib/             SSE client, flashcards, runbook, profile
docs/                  Azure deployment guide (AWS steps are above)
.github/workflows/     CI pipeline
```

All company data in this project is fictional.
