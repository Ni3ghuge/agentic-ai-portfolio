/** Settings for the RAG Experiment Lab, with a plain-English reason for each option. */
export type LabConfig = {
  chunking: "fixed" | "sentence" | "recursive" | "heading" | "semantic" | "agentic";
  chunk_size: number;
  overlap: number;
  add_heading: boolean;
  embedding: "small" | "base";
  query: "original" | "rewrite" | "multi" | "hyde";
  retrieval: "keyword" | "dense" | "hybrid" | "multivector";
  fusion: "rrf" | "weighted";
  dense_weight: number;
  filter_document: boolean;
  rerank: boolean;
  candidates: number;
  top_k: number;
};

export const DEFAULTS: LabConfig = {
  chunking: "fixed",
  chunk_size: 120,
  overlap: 20,
  add_heading: false,
  embedding: "small",
  query: "original",
  retrieval: "dense",
  fusion: "rrf",
  dense_weight: 0.5,
  filter_document: false,
  rerank: false,
  candidates: 10,
  top_k: 4,
};

type Option<T extends string> = { value: T; label: string; why: string };

export const CHUNKING: Option<LabConfig["chunking"]>[] = [
  { value: "fixed", label: "Fixed size", why: "Cuts every N words. Simple and fast, but splits sentences and mixes topics." },
  { value: "sentence", label: "Sentence", why: "Packs whole sentences up to the size limit. Never cuts a fact in half." },
  { value: "recursive", label: "Recursive", why: "Keeps paragraphs whole and splits into sentences only when one is too long. A good default for plain text." },
  { value: "heading", label: "Heading-based", why: "Never mixes two sections. Use it when documents have clear headings." },
  { value: "semantic", label: "Semantic", why: "Starts a new chunk where the meaning changes. Useful for text without headings. Costs extra embedding work." },
  { value: "agentic", label: "Agentic (LLM)", why: "An LLM decides where each topic starts. Slowest and most expensive way to index. It ignores the size and overlap settings." },
];

export const QUERY: Option<LabConfig["query"]>[] = [
  { value: "original", label: "Original question", why: "Searches with the user's own words. No extra cost." },
  { value: "rewrite", label: "Rewritten", why: "An LLM turns the question into a clear search query. Helps with vague or chatty questions." },
  { value: "multi", label: "Multi-query", why: "Searches with 4 phrasings and merges the results. Can find more, but adds searches and noise." },
  { value: "hyde", label: "HyDE", why: "An LLM writes a made-up answer, and we search for text similar to it. Changes vector search only." },
];

export const RETRIEVAL: Option<LabConfig["retrieval"]>[] = [
  { value: "keyword", label: "Keyword (BM25)", why: "Matches exact words. Strong for codes and names, weak for synonyms." },
  { value: "dense", label: "Dense", why: "Compares meaning with one vector per chunk. Strong for synonyms, weaker for exact codes." },
  { value: "hybrid", label: "Hybrid", why: "Combines keyword and dense. Safer for mixed questions, but a weak keyword side can pull results down." },
  { value: "multivector", label: "Multi-vector (ColBERT)", why: "One vector per token, so small details are not averaged away. Needs much more storage." },
];

export const FUSION: Option<LabConfig["fusion"]>[] = [
  { value: "rrf", label: "RRF (ranks)", why: "Adds up ranks, so different score scales do not matter. Nothing to tune." },
  { value: "weighted", label: "Weighted scores", why: "Scales both scores to 0-1 and mixes them. Can work better than RRF, but the weight must be tuned." },
];

export const EMBEDDING: Option<LabConfig["embedding"]>[] = [
  { value: "small", label: "bge-small (384 numbers)", why: "Fast and light." },
  { value: "base", label: "bge-base (768 numbers)", why: "Usually more accurate, but slower and doubles vector storage." },
];

const label = <T extends string>(options: Option<T>[], value: T) => options.find((o) => o.value === value)!.label;

export function describe(c: LabConfig): string {
  const usesDense = c.retrieval === "dense" || c.retrieval === "hybrid";
  return [
    label(CHUNKING, c.chunking) + (c.chunking === "agentic" ? "" : ` ${c.chunk_size}/${c.overlap}`),
    label(RETRIEVAL, c.retrieval),
    c.retrieval === "hybrid" && (c.fusion === "rrf" ? "RRF" : `weight ${c.dense_weight}`),
    usesDense && c.embedding === "base" && "bge-base",
    c.query !== "original" && label(QUERY, c.query),
    c.add_heading && "+ heading",
    c.filter_document && "+ document filter",
    c.rerank && `+ rerank ${c.candidates}`,
    `top ${c.top_k}`,
  ]
    .filter(Boolean)
    .join(" · ");
}
