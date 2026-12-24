# RouteGate: Cost-Aware LLM Router & Semantic Cache Proxy

An OpenAI-compatible FastAPI gateway that cuts LLM inference spend without blindly degrading quality by combining a **two-stage semantic cache** (ChromaDB + bidirectional NLI cross-encoder) with a **calibrated, INT8-quantized PyTorch difficulty router** (`DistilBERT`).

## Architecture

```text
Client (OpenAI SDK)
  │
  ▼  POST /v1/chat/completions
┌─────────────────────────────────────────────────────────────┐
│ Layer 1: Two-Stage Semantic Cache                           │
│   Stage 1: all-MiniLM-L6-v2 + ChromaDB cosine (≥ 0.60)      │
│   Stage 2: cross-encoder/nli-deberta-v3-xsmall (≥ 0.10)     │
│     ├─ Cache Hit  ──► Return cached response ($0, 0ms LLM)  │
│     └─ Cache Miss ──► Proceed to Layer 2                    │
├─────────────────────────────────────────────────────────────┤
│ Layer 2: Calibrated INT8 Difficulty Router (CPU)            │
│   DistilBERT (INT8, 132 MB) + Temperature Scaling (T=1.29)  │
│     ├─ p_hard < τ  ──► Weak Tier  (Llama 3.1 8B,  $0.05/1M) │
│     └─ p_hard ≥ τ  ──► Strong Tier (Llama 3.3 70B, $0.40/1M)│
├─────────────────────────────────────────────────────────────┤
│ Telemetry: SQLite WAL request log ──► GET /metrics, /health │
└─────────────────────────────────────────────────────────────┘
```

## Key Results

- **Held-Out Router Evaluation (`nvidia/HelpSteer2`, N = 1,055):**
  - **INT8 vs. FP32:** `0.7115` vs. `0.7125` AUROC (`Δ = -0.0011`) with **48.2% smaller footprint** (`255.5 MB → 132.3 MB`) and **22.4 ms** p50 CPU routing latency.
  - **Calibration:** Temperature scaling (`T = 1.2941`) reduces test ECE to `0.0270`.
  - **Pareto Cost–Quality (Paired Bootstrap B = 1,000 vs. Cost-Matched Random Router):**
    - `τ = 0.400`: **17.4% cost reduction** at **92.8% quality retention** (`+5.16 pp`, 95% CI `[+3.03, +7.58]`, `p = 0.0000`).
    - `τ = 0.450`: **27.6% cost reduction** at **87.4% quality retention** (`+6.89 pp`, 95% CI `[+3.89, +9.77]`, `p = 0.0000`).
    - `τ = 0.500`: **36.2% cost reduction** at **82.0% quality retention** (`+7.05 pp`, 95% CI `[+4.08, +10.24]`, `p = 0.0000`).
- **Two-Stage Semantic Cache (200-pair adversarial benchmark: 100 paraphrases / 100 hard near-misses):**
  - Stage-1 cosine only: `0.0%` true hit rate at `≤ 2%` false hit rate.
  - Two-Stage (ChromaDB + NLI verifier): **29.0% true hit rate at 2.0% false hit rate** (`93.5%` precision, `t = 0.10`) and **24.0% true hit rate at 0.0% false hit rate** (`100%` precision, `t = 0.25`).
- **End-to-End Mixed Traffic (100 requests: 25% hit / 65% novel / 10% near-miss):** **45.3% total cost savings** vs. always-strong baseline (`99.0%` of novel prompts short-circuit Stage-1 without invoking NLI).

## Quick Start

```bash
# 1. Install dependencies
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 2. Configure environment
cp .env.example .env   # add your OpenRouter LLM_API_KEY

# 3. Prepare data & train router
python ml/prepare_data.py
python ml/train_router.py --epochs 3 --batch-size 32 --max-length 256 --lr 3e-5

# 4. Run evaluation suite
python eval/eval_cache.py
python eval/run_eval.py
python eval/benchmark_latency.py

# 5. Start gateway
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

## Endpoints

| Method | Path | Description |
| :--- | :--- | :--- |
| `POST` | `/v1/chat/completions` | OpenAI-compatible chat endpoint with `X-RouteGate-*` headers |
| `GET` | `/metrics` | Live SQLite telemetry (hit rate, tier split, overhead, USD savings) |
| `GET` | `/health` | Readiness check for router artifact and ChromaDB cache |