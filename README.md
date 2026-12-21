# Kanoon: Indian Legal Research Workspace

Kanoon is a stateful, bilingual legal research and contract analysis workspace
for Indian law. It searches **24,372 Indian statutory Q&A records**, keeps
conversation state, and grounds responses in retrieved records. It is built with
**FastAPI, LangChain, LangGraph, ChromaDB, BM25, cross-encoder reranking, SQLite
checkpointing and Groq (`qwen/qwen3.8-27b`)**.

## Engineering highlights

- **Self-correcting LangGraph workflow:** a `retrieve -> grade -> rewrite ->
  generate` graph checks retrieval confidence and retries the query rewrite.
  `SqliteSaver` persists graph checkpoints across sessions.
- **Hinglish to statute rewriting:** questions such as *“cheque bounce hone par
  kya case banta hai?”* are expanded toward provisions such as *Section 138,
  Negotiable Instruments Act, 1881*, while keeping the original legal terms.
- **Hybrid retrieval and reranking:** dense embeddings (`all-MiniLM-L6-v2`) and
  BM25 are fused with weighted RRF (`1.6 : 1.0`, BM25:dense), then blended with
  normalized `ms-marco-MiniLM-L-6-v2` scores (75% RRF, 25% cross-encoder).
- **In-memory document analysis:** `POST /api/upload` extracts up to 15,000
  characters from PDF, TXT, MD and supported DOCX files without saving the
  upload.
- **Workspace UI:** research traces, Thinking and Deep Search controls,
  emergency helpline guardrails, document attachment and citation drawers.

## System architecture

```mermaid
flowchart TD
  U[User query] --> L[Language detection]
  D[Uploaded PDF / DOCX / TXT / MD] --> X[Bounded in-memory extraction]
  X --> P[Document context]
  L --> R[Self-query statute reformulation]
  U --> R
  P --> R
  R --> H[Dense ChromaDB + BM25 weighted RRF]
  H --> C[Cross-Encoder score fusion]
  C --> G[LangGraph confidence grade]
  G -->|low confidence and retry available| W[Augmented statutory rewrite]
  W --> R
  G -->|passed or retries exhausted| S[SqliteSaver checkpoint]
  S --> A[Cited English / Hindi / Hinglish response]
```

| Component | Responsibility |
|---|---|
| FastAPI routes | Chat, streaming, upload, health, search and administration |
| ChromaDB | Persistent dense retrieval over the legal corpus |
| BM25 | Exact matching for acts, sections, articles and legal terms |
| HybridSearchEngine | Candidate pooling, weighted RRF and reranking |
| SelfQueryService | Language detection and statute-focused rewriting |
| LangGraph | Confidence gate, rewrite loop and response generation |
| SqliteSaver | Graph state keyed by conversation ID |
| Groq service | Response generation and streaming |
| Static workspace | Browser UI for matters, uploads, traces and sources |

## Repository structure

```text
server/
├── api/             FastAPI schemas and routes
├── db/              ChromaDB, BM25 and hybrid retrieval
├── lc/              LangChain retriever, prompts and LangGraph workflow
├── services/        Groq, RAG, guardrails and self-query services
├── evaluation/      Metrics, benchmark runner and judge utilities
├── ingestion/       Dataset parsing and legal chunking
└── static/          Zero-build workspace
tests/               Retrieval, graph, upload and UI/API tests
data/eval_queries.json
                     60 benchmark labels: 40 English, 20 Hinglish
```

## Retrieval benchmark

60 statutory queries drawn from the corpus: 40 English and 20 Hinglish. Run
`python -m server.evaluation.run_ablation`; results are saved to
`server/data/eval_ablation_results.json`.

| Configuration | Recall@3 | Recall@5 | Recall@10 | MRR | Mean latency (ms) |
|---|---:|---:|---:|---:|---:|
| Dense only | 0.1667 | 0.2000 | 0.2500 | 0.1423 | 14.51 |
| BM25 only | 0.3500 | 0.3833 | 0.4833 | 0.3025 | 77.66 |
| Hybrid RRF | 0.3167 | 0.3500 | 0.4833 | 0.2711 | 89.62 |
| Hybrid + Cross-Encoder | 0.3500 | 0.3500 | 0.4667 | 0.2764 | 241.19 |
| Full pipeline, all queries | 0.2833 | 0.3500 | 0.4833 | 0.2478 | 429.11 |
| Full pipeline, 20 Hinglish queries | 0.2500 | 0.3500 | 0.5000 | 0.2050 | 347.38 |

### What the results show

- BM25 is far stronger than dense search on this benchmark: Recall@10 is 0.4833
  against 0.2500.
- Hybrid with cross-encoder beats dense only (Recall@3 0.3500 against 0.1667),
  but does **not** beat BM25 alone on any metric in this table.
- The full pipeline scores below BM25 alone on Recall@3, Recall@5 and MRR, at
  higher latency.
- On the 20 Hinglish queries, the full pipeline reaches 0.5000 Recall@10. There
  is no Hinglish-only baseline yet, so no improvement is claimed.

### Next steps

- Find out why fusion and query rewriting lose results that BM25 finds.
- Report every configuration separately for English and Hinglish.
- Test on a larger set of queries not used for tuning.

## Quickstart

Python 3.12 is recommended.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r server\requirements.txt
Copy-Item .env.example .env
python -m server.main
```

Set these variables in `.env`:

```dotenv
GROQ_API_KEY=your-key
GROQ_MODEL=qwen/qwen3.8-27b
LANGGRAPH_DB=server/data/langgraph.sqlite
```

Open `http://localhost:8000` for the workspace or `http://localhost:8000/docs`
for the API explorer.

## API reference

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/` | Serve the workspace |
| POST | `/api/chat/agentic` | Stateful retrieval, checking and cited answer |
| POST | `/api/chat/stream` | Server-Sent Events response |
| POST | `/api/upload` | Bounded in-memory text extraction |
| GET | `/api/health` | Service, index and model health |

Kanoon provides legal information and research assistance. Important decisions
should be reviewed with a qualified advocate.
