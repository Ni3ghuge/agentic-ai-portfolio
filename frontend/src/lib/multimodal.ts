/** Settings for the Multimodal RAG Lab: every step of the pipeline is a choice, with a plain-English reason. */

/** Where an option runs: on our server for free, through a provider's API, or only once its API key is set. */
export type Runs = "local" | "api" | "key";

export type Option<T extends string = string> = {
  value: T;
  label: string;
  why: string;
  runs: Runs;
  key?: string; // env var needed when runs === "key" or the API needs its own key
  heavy?: boolean; // may not fit a 2 GB server: checked when the backend is built
  cloud?: "azure" | "aws"; // managed cloud service, shown as its own group in the dropdown
};

const AZURE = "AZURE_* keys";
const AWS = "AWS_ACCESS_KEY_ID + AWS_REGION";

export type MMConfig = {
  parsing: string[]; // several parsers can run together
  images: string;
  chunking: string;
  chunk_size: number;
  overlap: number;
  contextual: boolean;
  embedding: string;
  image_embedding: string;
  vector_db: string;
  index: string; // how the vector DB finds the nearest vectors (see INDEX)
  ef_search: number; // HNSW: how many graph neighbours to check per query
  nprobe: number; // IVF: how many clusters to open per query
  retrieval: string;
  reranker: string;
  candidates: number;
  top_k: number;
  generator: string;
  judge: string;
  types: string[]; // filter: which chunk types may be retrieved
};

export const PARSING: Option[] = [
  { value: "pymupdf", label: "PyMuPDF text", why: "Reads the text layer of the PDF. Fast, but tables lose their rows and images are skipped.", runs: "local" },
  { value: "pdfplumber", label: "pdfplumber tables", why: "Finds tables and keeps rows and columns, so numbers stay next to their labels.", runs: "local" },
  { value: "ocr", label: "OCR (RapidOCR)", why: "Reads text inside scanned pages and images. Slower; needed when a PDF has no text layer.", runs: "local" },
  { value: "vision_page", label: "Vision LLM per page", why: "Sends each page as an image to a vision model that describes charts and layout in words. Best quality, costs tokens.", runs: "api" },
  { value: "azure_docintel", label: "Azure AI Document Intelligence (Layout)", why: "One managed call returns text, tables, OCR and reading order with page positions.", runs: "key", key: "AZURE_DOCINTEL_ENDPOINT + KEY", cloud: "azure" },
  { value: "textract", label: "Amazon Textract", why: "AWS managed OCR with table and form extraction, strong on scanned invoices.", runs: "key", key: AWS, cloud: "aws" },
];

export const IMAGES: Option[] = [
  { value: "caption", label: "Caption with a vision LLM", why: "Qwen3.8 on Groq describes each chart or photo with its numbers, so normal search can find it. Cached per image.", runs: "api" },
  { value: "ocr", label: "OCR text only", why: "Keeps only the words printed in the image. Cheap, but a bar chart's trend is lost.", runs: "local" },
  { value: "clip", label: "CLIP image embedding", why: "Stores the image itself as a vector, so a question or an image can find it directly.", runs: "local", heavy: true },
  { value: "ignore", label: "Ignore images", why: "Text-only baseline: shows how many answers are missed without images.", runs: "local" },
];

export const CHUNKING: Option[] = [
  { value: "fixed", label: "Fixed size", why: "Cuts every N words. Simple and fast, but splits sentences and tables.", runs: "local" },
  { value: "fixed_overlap", label: "Fixed + overlap", why: "Like fixed, but neighbouring chunks share words, so a fact on the border is not lost.", runs: "local" },
  { value: "recursive", label: "Recursive character", why: "Splits by paragraphs, then sentences, only when a part is too long. A good default.", runs: "local" },
  { value: "sentence", label: "Sentence", why: "Packs whole sentences up to the size limit. Never cuts a fact in half.", runs: "local" },
  { value: "page", label: "Page-wise", why: "One chunk per page. Keeps a page's text, table and chart together; chunks can be large.", runs: "local" },
  { value: "heading", label: "Heading / markdown", why: "Never mixes two sections. Use it when documents have clear headings.", runs: "local" },
  { value: "semantic", label: "Semantic", why: "Starts a new chunk where the meaning changes. Costs extra embedding work.", runs: "local" },
  { value: "table", label: "Table as one chunk", why: "Each table stays whole, text around it is chunked normally. Numbers keep their headers.", runs: "local" },
  { value: "parent_child", label: "Parent-child (small-to-big)", why: "Searches small chunks for precision, then sends their bigger parent section to the LLM.", runs: "local" },
];

export const EMBEDDING: Option[] = [
  { value: "bge-small", label: "bge-small-en-v1.5 (384)", why: "Fast and light. Our default.", runs: "local" },
  { value: "bge-base", label: "bge-base-en-v1.5 (768)", why: "Usually more accurate, slower, double the storage.", runs: "local", heavy: true },
  { value: "minilm", label: "all-MiniLM-L6-v2 (384)", why: "Very small and popular. A good speed baseline.", runs: "local" },
  { value: "nomic", label: "nomic-embed-text (768)", why: "Long input (8k tokens), strong on retrieval benchmarks.", runs: "local", heavy: true },
  { value: "multi-minilm", label: "paraphrase-multilingual-MiniLM-L12-v2 (384)", why: "Hindi, Marathi and 50+ languages in the same vector space.", runs: "local", heavy: true },
  { value: "openai-3-small", label: "OpenAI text-embedding-3-small (1536)", why: "Managed API, strong quality, small cost per token.", runs: "key", key: "OPENAI_API_KEY" },
  { value: "gemini", label: "Gemini text-embedding", why: "Google's managed embeddings, generous free tier.", runs: "key", key: "GEMINI_API_KEY" },
  { value: "azure-3-small", label: "Azure OpenAI text-embedding-3-small", why: "Same model as OpenAI, inside your Azure tenant: data stays in your region.", runs: "key", key: AZURE, cloud: "azure" },
  { value: "titan-text-v2", label: "Amazon Titan Text Embeddings V2", why: "AWS Bedrock embeddings, choose 256, 512 or 1024 dimensions.", runs: "key", key: AWS, cloud: "aws" },
  { value: "cohere-bedrock", label: "Cohere Embed (Bedrock)", why: "Multilingual embeddings served through AWS Bedrock.", runs: "key", key: AWS, cloud: "aws" },
];

export const IMAGE_EMBEDDING: Option[] = [
  { value: "none", label: "None (use captions)", why: "Images are found through their text captions only.", runs: "local" },
  { value: "clip-b32", label: "CLIP ViT-B/32", why: "Image and text in one vector space: “revenue chart” finds the chart image.", runs: "local", heavy: true },
  { value: "titan-mm", label: "Amazon Titan Multimodal Embeddings", why: "Text and images in one vector space, managed on AWS Bedrock.", runs: "key", key: AWS, cloud: "aws" },
  { value: "azure-vision", label: "Azure AI Vision multimodal embeddings", why: "Azure's image + text vectors (Florence model) for image search.", runs: "key", key: AZURE, cloud: "azure" },
];

export const VECTOR_DB: Option[] = [
  { value: "numpy", label: "NumPy (baseline)", why: "Compares the question with every vector. Exact, fine for a few thousand chunks.", runs: "local" },
  { value: "faiss", label: "FAISS (library)", why: "Meta's in-memory search library. No server needed, and it offers every index type below.", runs: "local" },
  { value: "scann", label: "ScaNN (Google library)", why: "Google's library for fast approximate search, the same method used inside AlloyDB and Vertex AI Vector Search.", runs: "local" },
  { value: "chroma", label: "ChromaDB", why: "Simple vector DB with metadata filters, saved on disk.", runs: "local" },
  { value: "qdrant", label: "Qdrant (local mode)", why: "Production-grade filters and payloads; same API locally and in the cloud.", runs: "local" },
  { value: "lancedb", label: "LanceDB", why: "Columnar files on disk: stores images and vectors together, cheap at scale.", runs: "local" },
  { value: "pinecone", label: "Pinecone (serverless)", why: "Fully managed, no server to run. Free starter plan.", runs: "key", key: "PINECONE_API_KEY" },
  { value: "weaviate", label: "Weaviate Cloud", why: "Managed, with built-in hybrid search and modules. Free sandbox.", runs: "key", key: "WEAVIATE_URL + WEAVIATE_API_KEY" },
  { value: "azure-search", label: "Azure AI Search", why: "Managed vector + keyword (hybrid) index with filters and a built-in semantic ranker. Free tier.", runs: "key", key: "AZURE_SEARCH_ENDPOINT + KEY", cloud: "azure" },
  { value: "cosmos", label: "Azure Cosmos DB (vector search)", why: "Vectors stored next to your app data in Cosmos DB, with a DiskANN index for large collections.", runs: "key", key: "COSMOS_ENDPOINT + KEY", cloud: "azure" },
  { value: "opensearch", label: "Amazon OpenSearch Serverless", why: "AWS managed vector search (k-NN) with keyword search in the same index.", runs: "key", key: AWS, cloud: "aws" },
  { value: "bedrock-kb", label: "Bedrock Knowledge Bases", why: "Fully managed RAG on AWS: chunking, embedding and storage done for you. Less control, less code.", runs: "key", key: AWS, cloud: "aws" },
];

/** How the nearest vectors are found. Flat checks every vector; the rest are approximate (ANN):
 *  much faster on millions of vectors, but they can miss a few true neighbours. */
export const INDEX: Option[] = [
  { value: "flat", label: "Flat (exact, brute force)", why: "Compares the question with every vector. 100% recall. Fine up to about 100k chunks; slow at millions.", runs: "local" },
  { value: "hnsw", label: "HNSW (graph)", why: "Each vector is linked to its nearest neighbours in layers; the search walks the graph. Fast with high recall, but needs the most RAM. Default in most vector DBs.", runs: "local" },
  { value: "ivf", label: "IVF-Flat (clusters)", why: "Groups vectors into clusters (nlist) and searches only the nearest few (nprobe). Less RAM than HNSW; must be trained on sample vectors first.", runs: "local" },
  { value: "ivf_pq", label: "IVF-PQ (clusters + compression)", why: "IVF plus product quantization: each vector is compressed to a few bytes. Up to 30× less memory, a little lower recall.", runs: "local" },
  { value: "scann", label: "ScaNN (partition + quantize)", why: "Google's method: partitions like IVF and uses a quantization tuned for dot-product search. Very fast on CPU.", runs: "local" },
  { value: "diskann", label: "DiskANN (graph on SSD)", why: "Microsoft's graph index that lives on SSD instead of RAM. Billions of vectors on one machine at low cost.", runs: "local" },
  { value: "managed", label: "Managed (chosen by the service)", why: "The service picks and tunes the index for you. Less control, nothing to tune.", runs: "local" },
];

/** Which index types each vector database or library supports. The first one is the default. */
export const INDEX_SUPPORT: Record<string, string[]> = {
  numpy: ["flat"],
  faiss: ["flat", "hnsw", "ivf", "ivf_pq"],
  scann: ["scann"],
  chroma: ["hnsw"],
  qdrant: ["hnsw", "flat"],
  lancedb: ["flat", "ivf_pq", "hnsw"],
  pinecone: ["managed"],
  weaviate: ["hnsw", "flat"],
  "azure-search": ["hnsw", "flat"],
  cosmos: ["diskann", "flat"],
  opensearch: ["hnsw"],
  "bedrock-kb": ["managed"],
};

export const indexesFor = (db: string) => INDEX.filter((o) => (INDEX_SUPPORT[db] ?? ["flat"]).includes(o.value));

export const RETRIEVAL: Option[] = [
  { value: "vector", label: "Vector", why: "Compares meaning. Strong for synonyms, weaker for exact codes.", runs: "local" },
  { value: "bm25", label: "BM25 keyword", why: "Matches exact words: invoice numbers, product codes, names.", runs: "local" },
  { value: "hybrid", label: "Hybrid (RRF)", why: "Keyword + vector, merged by rank. Safer for mixed questions.", runs: "local" },
  { value: "mmr", label: "MMR", why: "Picks relevant but different chunks, so the top 5 are not five copies of one fact.", runs: "local" },
  { value: "multi_query", label: "Multi-query rewrite", why: "An LLM writes 3 to 4 versions of the question and the results are merged.", runs: "api" },
  { value: "hyde", label: "HyDE", why: "An LLM writes a guessed answer and we search for text like it.", runs: "api" },
];

export const RERANKER: Option[] = [
  { value: "none", label: "None", why: "Keep the search order. Fastest baseline.", runs: "local" },
  { value: "minilm", label: "ms-marco-MiniLM cross-encoder", why: "Reads question and chunk together. Small, free, already used in the RAG Lab.", runs: "local" },
  { value: "bge-reranker", label: "bge-reranker-base", why: "Higher quality cross-encoder, heavier.", runs: "local", heavy: true },
  { value: "jina-tiny", label: "Jina reranker tiny", why: "Very small cross-encoder for fast reranking.", runs: "local" },
  { value: "llm", label: "LLM as reranker", why: "The LLM orders the chunks. Flexible, but slow and costs tokens.", runs: "api" },
  { value: "cohere", label: "Cohere Rerank", why: "Managed reranker used in production, strong and multilingual. Free trial key.", runs: "key", key: "COHERE_API_KEY" },
  { value: "azure-semantic", label: "Azure AI Search semantic ranker", why: "Microsoft's reranker built into Azure AI Search. Works with the Azure AI Search vector DB.", runs: "key", key: "AZURE_SEARCH_ENDPOINT + KEY", cloud: "azure" },
  { value: "bedrock-rerank", label: "Bedrock Rerank (Cohere / Amazon)", why: "Managed rerank models served through AWS Bedrock.", runs: "key", key: AWS, cloud: "aws" },
];

export const GENERATOR: Option[] = [
  { value: "groq-qwen", label: "Qwen3.8 27B (Groq) · vision", why: "Reads charts, diagrams and scans as pictures, fast on Groq. The default answer model.", runs: "api" },
  { value: "groq-oss", label: "gpt-oss-120b (Groq) · text only", why: "Strong text model. Sees captions and tables, not the images themselves.", runs: "api" },
  { value: "groq-oss-20b", label: "gpt-oss-20b (Groq) · text only", why: "Smaller, faster and cheaper text model.", runs: "api" },
  { value: "gpt-4o-mini", label: "GPT-4o mini (OpenAI) · vision", why: "Cheap, reliable multimodal model.", runs: "key", key: "OPENAI_API_KEY" },
  { value: "gpt-4.1-mini", label: "GPT-4.1 mini (OpenAI) · vision", why: "Newer OpenAI small model, better at long context and instructions.", runs: "key", key: "OPENAI_API_KEY" },
  { value: "gemini-flash", label: "Gemini Flash (Google) · vision", why: "Fast, long context, strong on charts and documents.", runs: "key", key: "GEMINI_API_KEY" },
  { value: "foundry-gpt-4o", label: "GPT-4o (Azure AI Foundry) · vision", why: "OpenAI's model deployed in your Azure tenant: enterprise security and data residency.", runs: "key", key: AZURE, cloud: "azure" },
  { value: "foundry-gpt-4.1-mini", label: "GPT-4.1 mini (Azure AI Foundry) · vision", why: "Cheaper Azure deployment for high volume.", runs: "key", key: AZURE, cloud: "azure" },
  { value: "foundry-phi-4-mm", label: "Phi-4-multimodal (Azure AI Foundry) · vision", why: "Microsoft's small open model for text, images and audio. Low cost.", runs: "key", key: AZURE, cloud: "azure" },
  { value: "foundry-llama-4", label: "Llama 4 Maverick (Azure AI Foundry) · vision", why: "Open model served from the Foundry model catalog, pay per token.", runs: "key", key: AZURE, cloud: "azure" },
  { value: "bedrock-claude", label: "Claude Sonnet (AWS Bedrock) · vision", why: "Anthropic's model on Bedrock: strong on charts, tables and long documents.", runs: "key", key: AWS, cloud: "aws" },
  { value: "bedrock-nova", label: "Amazon Nova Lite (Bedrock) · vision", why: "AWS's own low-cost multimodal model for images, documents and video.", runs: "key", key: AWS, cloud: "aws" },
  { value: "bedrock-llama-4", label: "Llama 4 Scout (AWS Bedrock) · vision", why: "Open Llama 4 managed by AWS, no GPU to run.", runs: "key", key: AWS, cloud: "aws" },
];

export const JUDGE: Option[] = GENERATOR.map((g) => ({ ...g, why: "Grades faithfulness: is every claim supported by the retrieved text, table or image?" }));

export const TYPES = [
  { value: "text", label: "Text" },
  { value: "table", label: "Tables" },
  { value: "image", label: "Images" },
];

export const DEFAULTS: MMConfig = {
  parsing: ["pymupdf", "pdfplumber"],
  images: "caption",
  chunking: "recursive",
  chunk_size: 200,
  overlap: 30,
  contextual: false,
  embedding: "bge-small",
  image_embedding: "none",
  vector_db: "faiss",
  index: "flat",
  ef_search: 64,
  nprobe: 8,
  retrieval: "hybrid",
  reranker: "minilm",
  candidates: 20,
  top_k: 5,
  generator: "groq-qwen",
  judge: "groq-oss",
  types: ["text", "table", "image"],
};

/** A second setup to compare against: text-only baseline. */
export const BASELINE: MMConfig = {
  ...DEFAULTS,
  parsing: ["pymupdf"],
  images: "ignore",
  chunking: "fixed",
  retrieval: "vector",
  reranker: "none",
  generator: "groq-oss",
};

/** One-click setups: the same pipeline built from open source, Azure AI Foundry or AWS services. */
export const PRESETS: { label: string; cfg: MMConfig }[] = [
  { label: "Open source", cfg: DEFAULTS },
  { label: "Text-only baseline", cfg: BASELINE },
  {
    label: "Azure stack",
    cfg: { ...DEFAULTS, parsing: ["azure_docintel"], embedding: "azure-3-small", image_embedding: "azure-vision", vector_db: "azure-search", index: "hnsw", reranker: "azure-semantic", generator: "foundry-gpt-4o", judge: "foundry-gpt-4.1-mini" },
  },
  {
    label: "AWS stack",
    cfg: { ...DEFAULTS, parsing: ["textract"], embedding: "titan-text-v2", image_embedding: "titan-mm", vector_db: "opensearch", index: "hnsw", reranker: "bedrock-rerank", generator: "bedrock-claude", judge: "bedrock-nova" },
  },
];

/** A document from GET /multimodal/docs (samples) or POST /multimodal/upload. */
export type MMDoc = { id: string; name: string; pages: number; has?: string; question?: string; questions?: string[] };

/** What POST /multimodal/run returns. */
export type Hit = { type: "text" | "table" | "image"; page: number; heading: string; score: number; text: string; parser: string; image: string | null };
export type Step = { name: string; ms: number; cached: boolean; first_ms?: number };
export type RunResult = {
  answer: string;
  correct: boolean | null;
  evidence_rank: number | null;
  has_key: boolean;
  hits: Hit[];
  steps: Step[];
  tokens: number;
  cost: number;
  faithfulness: number | null;
  claims: { claim: string; supported: boolean }[];
  rewrites: string[];
  ann_recall: number | null;
  index: { chunks: number; by_kind: Record<string, number>; avg_words: number; dim: number };
  vision: { calls: number; cached: number };
  notes: string[];
};

/** GET /multimodal/options: setting -> {value: reason it cannot run here}. */
export type Availability = { unavailable: Record<string, Record<string, string>>; vision_model: string };

export type BoardRow = { setup: string; recall?: number; mrr?: number; ms?: number; chunks?: number; skipped?: string; config?: MMConfig };
export type Board = { status: "ready" | "computing" | "error"; rows?: BoardRow[]; questions?: number; top_k?: number; computed_at?: string; message?: string };

const pick = (options: Option[], value: string) => options.find((o) => o.value === value);

export function describe(c: MMConfig): string {
  return [
    c.parsing.map((p) => pick(PARSING, p)?.label.split(" ")[0]).join("+"),
    `images: ${pick(IMAGES, c.images)?.label.split(" ")[0].toLowerCase()}`,
    pick(CHUNKING, c.chunking)?.label,
    c.contextual && "+ context",
    pick(EMBEDDING, c.embedding)?.label.split(" ")[0],
    pick(VECTOR_DB, c.vector_db)?.label.split(" (")[0],
    c.index !== "managed" && pick(INDEX, c.index)?.label.split(" (")[0],
    pick(RETRIEVAL, c.retrieval)?.label.split(" (")[0],
    c.reranker !== "none" && `rerank: ${pick(RERANKER, c.reranker)?.label.split(" ")[0]}`,
    pick(GENERATOR, c.generator)?.label.split(" (")[0],
  ]
    .filter(Boolean)
    .join(" · ");
}
