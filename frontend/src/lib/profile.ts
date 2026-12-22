/** Edit this file with your own details. Everything on the Overview page comes from here. */
export const profile = {
  name: "Nitin Ghuge",
  title: "AI Engineer · Generative AI · Agentic AI",
  summary:
    "AI Engineer with 3+ years building production GenAI systems: LangGraph multi-agent workflows, RAG pipelines, Text-to-SQL agents, MCP tool integrations, guardrails and human-in-the-loop controls, served with FastAPI on the cloud. This portfolio is a working demo of those patterns.",
  links: {
    github: "https://github.com/Ni3ghuge/agentic-ai-portfolio",
  },
};

export const projects = [
  {
    name: "RAG Lab",
    href: "/rag",
    summary: "Hybrid retrieval (vector + BM25) with Reciprocal Rank Fusion, cross-encoder reranking and cited, grounded answers. Every pipeline step is visible.",
    tags: ["ChromaDB", "bge embeddings", "BM25", "RRF", "Reranker", "SSE streaming"],
  },
  {
    name: "RAG Experiment Lab",
    href: "/lab",
    summary: "Change chunking, search, query rewriting or reranking from a dropdown and measure the effect on the same 31 questions.",
    tags: ["6 chunkers", "ColBERT", "HyDE", "Context precision", "Faithfulness"],
  },
  {
    name: "Agent Studio",
    href: "/agent",
    summary: "LangGraph agent with a router, self-correcting Text-to-SQL, document retrieval and a human-in-the-loop approval step before any write action.",
    tags: ["LangGraph", "Routing", "Text-to-SQL", "Interrupts", "Checkpointer", "Tracing"],
  },
  {
    name: "Tool Calling",
    href: "/tools",
    summary: "An agent where the LLM picks its own tools: policy search, order lookup and read-only SQL. Tool errors go back to the LLM, steps are limited, and the chat has memory.",
    tags: ["Function calling", "Parallel tools", "Chat memory", "Step limit"],
  },
  {
    name: "Evaluation",
    href: "/eval",
    summary: "Separate tests for retrieval, routing, Text-to-SQL, answers and guardrails, with a side-by-side comparison of four search methods.",
    tags: ["Recall@K", "MRR", "Execution accuracy", "LLM judge"],
  },
  {
    name: "Guardrails",
    href: "/guardrails",
    summary: "Personal data is masked, and prompt injection is stopped by rules plus an LLM check, before any agent sees the question.",
    tags: ["PII masking", "Prompt injection", "Two layers"],
  },
  {
    name: "Monitoring",
    href: "/monitoring",
    summary: "Time, tokens, estimated cost and status for every request, with each LLM call listed.",
    tags: ["p50 / p95", "Token cost", "Callbacks"],
  },
  {
    name: "DevOps & Deploy",
    href: "/devops",
    summary: "Git workflow, Docker images, GitHub Actions CI and deployment to AWS Lightsail (with an Azure Container Apps guide), with live repository and pipeline status.",
    tags: ["Docker", "GitHub Actions", "AWS Lightsail", "Caddy HTTPS", "Azure Container Apps"],
  },
];

export const stack = {
  "GenAI & Agents": ["LangGraph", "LangChain", "MCP", "Tool calling", "Guardrails", "Human-in-the-loop", "LangSmith"],
  "RAG & Retrieval": ["Embeddings", "ChromaDB", "FAISS", "Pinecone", "Hybrid search", "Reranking"],
  LLMs: ["OpenAI", "Azure OpenAI", "Groq / GPT-OSS", "Gemini", "AWS Bedrock"],
  Backend: ["Python", "FastAPI", "async / SSE", "PostgreSQL", "ClickHouse", "SQLite"],
  "Cloud & DevOps": ["Docker", "Azure", "AWS", "GitHub Actions", "Git"],
  "ML & NLP": ["PyTorch", "BERT", "XGBoost", "Forecasting", "Anomaly detection"],
};
