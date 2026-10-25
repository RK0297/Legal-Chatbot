# Kanoon — Agentic Indian Legal Research Assistant

Kanoon is a FastAPI application for grounded Indian legal research. It combines
language-aware query reformulation, dense and lexical retrieval, reranking,
confidence gating, and a cited response workflow. It is legal information, not
legal advice.

## Architecture flow

```mermaid
flowchart LR
  A[User query or uploaded document] --> B[Language detection and statute reformulation]
  B --> C[Dense ChromaDB + BM25 weighted RRF]
  C --> D[Cross-Encoder reranking]
  D --> E[LangGraph confidence gate]
  E -->|low confidence| B
  E --> F[Stateful SqliteSaver checkpointer]
  F --> G[Cited response in English, Hindi, or Hinglish]
```

The service uses FastAPI, LangChain, LangGraph, ChromaDB, BM25, the
`ms-marco-MiniLM-L-6-v2` cross-encoder, SQLite checkpointing, and Groq
`qwen/qwen3.8-27b`. Dense retrieval uses
`sentence-transformers/all-MiniLM-L6-v2`.

## Retrieval ablation

The table below is copied from the measured 60-query run in
`server/data/eval_ablation_results.json`. These are corpus-backed results, not
placeholder targets. The run does **not** establish that reranking beats every
baseline; its results should be improved through better relevance labels and
retrieval tuning rather than described as a guaranteed gain.

| Configuration | Recall@3 | Recall@5 | Recall@10 | MRR | Mean latency (ms) |
|---|---:|---:|---:|---:|---:|
| A — Dense only | 0.167 | 0.200 | 0.250 | 0.142 | 14.290 |
| B — BM25 only | 0.350 | 0.383 | 0.483 | 0.302 | 76.028 |
| C — Hybrid RRF | 0.317 | 0.350 | 0.483 | 0.272 | 89.191 |
| D — Hybrid + Cross-Encoder | 0.283 | 0.350 | 0.467 | 0.261 | 219.308 |
| E — Full pipeline (all queries) | 0.300 | 0.350 | 0.433 | 0.251 | 233.245 |
| E — Full pipeline (20 Hinglish queries) | 0.300 | 0.300 | 0.400 | 0.172 | 372.192 |

## Local setup

Python 3.12 is recommended.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r server\requirements.txt
Copy-Item .env.example .env
python -m server.main
```

Open http://localhost:8000. API documentation is available at
http://localhost:8000/docs.

The checked-in corpus is `server/data/raw/legal_data_all.json`. Existing
ChromaDB and BM25 persistence directories are local runtime data and can be
rebuilt with the indexed-data tooling when absent.

## API highlights

- `POST /api/chat/agentic` — stateful legal research response.
- `POST /api/chat/stream` — Server-Sent Events response.
- `POST /api/upload` — extract up to 15,000 characters from a PDF, TXT, MD, or
  supported DOCX file for chat context without indexing it.
- `POST /api/documents/upload` — parse and index a document into the legal
  corpus.
- `GET /api/health` — service health and indexed-record counts.

## Scope and safeguards

Kanoon attaches a statutory disclaimer, detects urgent categories for helpline
information, limits uploaded files to 10 MB, and never stores the lightweight
`/api/upload` extraction on disk. Review important matters with a qualified
Indian advocate.
