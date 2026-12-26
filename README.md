# RouteGate: Cost-Aware LLM Router & Semantic Cache Proxy

A FastAPI proxy exposing an **OpenAI-style `/v1/chat/completions` subset** that combines a **scoped, two-stage semantic cache** (ChromaDB + bidirectional NLI cross-encoder) with a **calibrated, INT8-quantized PyTorch difficulty router** (`DistilBERT`) to trade off inference cost, latency, and quality.

Read the full write-up in the **[Technical Explanation Report (PDF)](docs/routegate_technical_report.pdf)**.

> **API Compatibility Scope:** Supports the core non-streaming `/v1/chat/completions` subset (`model`, `messages`, `temperature`, `max_tokens`, plus optional RouteGate fields `router_threshold`, `cache_threshold`, `bypass_cache`). Does **not** implement SSE streaming, tool/function calling, `response_format`, `n`/`stop`/`top_p`, and returns zeroed `usage` token counts on cache hits. Passing any `model != "auto"` bypasses the router and forwards directly to OpenRouter (`tier="direct"`, `p_hard=null`).

## Architecture

```text
Client (OpenAI-style HTTP / SDK subset)
  │
  ▼  POST /v1/chat/completions   (optional X-API-Key / Bearer ROUTEGATE_API_KEY)
┌─────────────────────────────────────────────────────────────────────────┐
│ Layer 1: Scoped Top-3 Two-Stage Semantic Cache                          │
│   Scope key: SHA-256(model, round(temperature, 2), prior messages)      │
│   Stage 1: all-MiniLM-L6-v2 + ChromaDB cosine (≥ 0.60, top_k = 3)       │
│   Stage 2: cross-encoder/nli-deberta-v3-xsmall (≥ 0.20, batched 2×K)    │
│     ├─ Cache Hit  ──► Return cached response ($0, 0 ms upstream)        │
│     └─ Cache Miss ──► Proceed to Layer 2 (async background store)       │
├─────────────────────────────────────────────────────────────────────────┤
│ Layer 2: Calibrated INT8 Difficulty Router (CPU)                        │
│   DistilBERT (INT8, 132.3 MB) + Temperature Scaling (T = 1.294)         │
│     ├─ model != "auto"     ──► Direct pass-through (tier="direct")      │
│     ├─ Router missing      ──► Fail-open to strong model (degraded)     │
│     ├─ p_hard < τ          ──► Weak Tier   (Llama 3.1 8B,  $0.02/$0.04) │
│     └─ p_hard ≥ τ          ──► Strong Tier (Llama 3.3 70B, $0.59/$0.79) │
│        └─ On upstream 429  ──► Single retry fallback to weak model      │
├─────────────────────────────────────────────────────────────────────────┤
│ Telemetry: Threadpool SQLite WAL log ──► GET /metrics, GET /health      │
└─────────────────────────────────────────────────────────────────────────┘
```

Pricing uses live split `(input, output)` USD-per-1M-token rates fetched from `https://openrouter.ai/api/v1/models` on 2026-12-26 (see [app/config.py](app/config.py)). `:free` models return `$0.00`; unknown models never silently fall back to 8B pricing (log `WARNING` and return `0.0` when `strict=False`, or raise `ValueError` when `strict=True`).

## Quick Start

```bash
# 1. Install dependencies
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 2. Configure environment (add LLM_API_KEY; optionally set ROUTEGATE_API_KEY)
cp .env.example .env

# 3. Run clean-clone smoke tests (no weights, parquet, or API key required)
python -m pytest -v

# 4. Prepare data & train router (defaults match ml/train_router.py)
python ml/prepare_data.py
python ml/train_router.py --epochs 3 --batch-size 32 --max-length 256 --lr 2e-5

# 5. Run evaluation suite
python eval/eval_cache.py
python eval/run_eval.py
python eval/eval_real_quality.py      # live OpenRouter judge eval (~$0.06)
python eval/benchmark_latency.py

# 6. Start gateway (boots cleanly in degraded fail-open mode if router weights are absent)
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

## Endpoints

| Method | Path | Auth (`ROUTEGATE_API_KEY`) | Description |
| :--- | :--- | :--- | :--- |
| `POST` | `/v1/chat/completions` | Required when set | OpenAI-style chat subset with `X-RouteGate-Tier`, `X-RouteGate-Cache-Hit`, `X-RouteGate-Model`, `X-RouteGate-Overhead-Ms`, and optional `X-RouteGate-Fallback` headers |
| `GET` | `/metrics` | Required when set | SQLite telemetry summary (hit rate, tier split, overhead, USD savings) |
| `GET` | `/health` | Always open | Readiness status (`ok` or `degraded` when router weights are missing) |

When `ROUTEGATE_API_KEY` is unset or empty, authentication is disabled for local development. When set, clients may pass either `X-API-Key: <key>` or `Authorization: Bearer <key>` (verified via `secrets.compare_digest`).

---

## Benchmarks

All numbers below are reconciled directly against the JSON and PNG artifacts committed in `artifacts/`.

### 1. Router Benchmark (`nvidia/HelpSteer2`, Held-Out `N = 1,055`)

Evaluated under live split OpenRouter pricing (`$0.59 / $0.79` per 1M for `meta-llama/llama-3.3-70b-instruct` vs. `$0.02 / $0.04` per 1M for `meta-llama/llama-3.1-8b-instruct`). Quality retention below is **proxy quality retention** against HelpSteer2 complexity labels (see Section 3 for live output quality results).

| Model | AUROC | Acc@0.50 | ECE (uncal) | ECE (cal) |
| :--- | ---: | ---: | ---: | ---: |
| RouteGate INT8 (`T = 1.294`) | **0.7115** | 0.6464 | 0.0334 | 0.0270 |
| RouteGate FP32 (`T = 1.294`) | 0.7125 | 0.6521 | 0.0691 | 0.0351 |
| Length-Only LogReg (`est_input_tokens`, `char_len`, `word_len`) | 0.5626 | 0.5659 | N/A | 0.0109 |
| Raw `est_input_tokens` (single-feature check) | 0.4800 | N/A | N/A | N/A |

- **INT8 vs. FP32 Quantization Drift:** AUROC delta `-0.0011`, mean `|prob shift|` **`0.0494`**, max `|prob shift|` `0.1626`, decision agreement at `τ = 0.50` **`95.64%`**, footprint **`255.5 MB → 132.3 MB`** (`48.2%` smaller).
- **Paired Bootstrap vs. Length-Only (`B = 1,000`, `seed = 42`):** RouteGate INT8 beats Length-Only by **`+0.1497` AUROC** (95% CI `[+0.1083, +0.1899]`, `p = 0.0000`) and **`+4.50` to `+5.19 pp` proxy quality** at matched strong-route fraction `q` (all `p = 0.0000`). Note that on HelpSteer2, hard prompts average slightly *fewer* input tokens (`171.7` vs. `186.7`, hence `0.4800` AUROC) but longer outputs (`431.2` vs. `318.6`), so Length-Only routes shorter prompts strong and achieves higher simulated dollar reduction at equal `q` (`28.1%` vs. `18.7%` at `q = 0.777`).
- **Operating Points (vs. Cost-Matched Random Router, `B = 1,000`):**

| Operating Point | `τ` | Strong% | Cost Reduction | Proxy Quality Retention | Gain vs. Random (95% CI) |
| :--- | ---: | ---: | ---: | ---: | :--- |
| `op_90_quality` | 0.400 | 77.7% | **18.7%** | **92.8%** | `+5.16 pp` `[+3.03, +7.58]`, `p = 0.0000` |
| `op_85_quality` | 0.450 | 64.9% | **29.8%** | **87.4%** | `+6.89 pp` `[+3.89, +9.77]`, `p = 0.0000` |
| `op_default_050` | 0.500 | 54.9% | **39.4%** | **82.0%** | `+7.05 pp` `[+4.08, +10.24]`, `p = 0.0000` |

![RouteGate Cost-Quality Pareto Curve](artifacts/pareto_curve.png)

#### Component & Upstream Latency

| Component / Upstream | Source Artifact | p50 | p95 |
| :--- | :--- | ---: | ---: |
| INT8 Router (`DifficultyRouter.route`, CPU) | `latency_benchmark.json` | 22.4 ms | 184.7 ms |
| Two-Stage Cache `top_k=3` (`ChromaDB + NLI`, CPU) | `cache_eval_results.json` | 53.9 ms | 64.1 ms |
| Live OpenRouter `llama-3.1-8b-instruct` (8B) | `real_quality_eval.json` | 749 ms | 1,006 ms |
| Live OpenRouter `llama-3.3-70b-instruct` (70B) | `real_quality_eval.json` | 2,359 ms | 8,021 ms |

*(For reference, the earlier synthetic 100-request mixed workload in `artifacts/latency_benchmark.json` — 25% exact/paraphrase repeats, 65% novel, 10% near-misses — represents a **synthetic 25%-repeat upper-bound workload** run under the prior pre-update flat pricing and `t = 0.10` threshold: 99.0% of novel prompts short-circuited Stage-1 and overall simulated savings were 45.3%.)*

---

### 2. Two-Stage Semantic Cache (`N = 200` Adversarial Pairs + Stratified 5-Fold CV)

Benchmark contains 100 true paraphrases and 100 hard near-misses (20 each: language, algorithm/concept, entity, constraint, polarity; `198` unique cached prompts in ephemeral ChromaDB).

| Configuration | Verifier / `top_k` | THR @ ≤2% FHR (`t`, FHR) | THR @ 0% FHR (`t`) | Prec @ ≤2% | p50 (ms) | p95 (ms) |
| :--- | :--- | :--- | :--- | ---: | ---: | ---: |
| `baseline_stage1` | Cosine only / `top_k=1` | 0.0% (`0.98`, 2.0%) | None | 0.000 | 11.5 | 13.2 |
| `two_stage_nli_top1` | `nli-deberta-v3-xsmall` / `top_k=1` | 29.0% (`0.10`, 2.0%) | 24.0% (`0.25`) | 0.935 | 52.6 | 59.9 |
| **`two_stage_nli_top3`** | **`nli-deberta-v3-xsmall` / `top_k=3`** | **27.0% (`0.15`, 2.0%)** | **24.0% (`0.25`)** | **0.931** | **53.9** | **64.1** |
| `two_stage_quora_top3` | `quora-distilroberta-base` / `top_k=3` | 1.0% (`0.98`, 2.0%) | None | 0.333 | 27.3 | 34.1 |

- **Stratified 5-Fold Out-of-Fold CV (`two_stage_nli_top3`, stratified on `category`, `seed = 42`):**
  - `le_2pct_fhr` rule: fold thresholds `[0.20, 0.15, 0.20, 0.20, 0.20]` (mode **`0.20`**, now the default `CACHE_SIMILARITY_THRESHOLD`) → **`26.0%` OOF THR**, **`1.0%` OOF FHR**, **`96.3%` precision**, F1 `0.409`.
  - `zero_fhr` rule: fold thresholds `[0.25, 0.20, 0.25, 0.30, 0.25]` → **`23.0%` OOF THR**, **`1.0%` OOF FHR**, **`95.8%` precision**, F1 `0.371`.
- Batched `top_k = 3` scoring runs all qualifying candidates in one `CrossEncoder.predict` call (`2 × K` bidirectional pairs), adding only `+1.3 ms` p50 (`+4.2 ms` p95) over `top_k = 1` while preventing rank-1 near-miss shadowing.

![RouteGate Semantic Cache Evaluation](artifacts/cache_threshold_curve.png)

---

### 3. Live OpenRouter Output Quality Eval (`N = 100`, Blind `gpt-4o-mini` Judge)

Deterministic stratified sample of 100 prompts from `data/test.parquet` (`56` hard, `44` easy). Generated live responses from both `llama-3.1-8b-instruct` and `llama-3.3-70b-instruct` (`temperature=0.0`, `max_tokens=512`) and scored with a blind `openai/gpt-4o-mini` judge (deterministic coin-flipped A/B order). Full auditable generations are saved in [artifacts/real_quality_generations.jsonl](artifacts/real_quality_generations.jsonl) (`~506 KB`). Total API spend: **`$0.06`** (`$0.0019` 8B + `$0.0398` 70B + `$0.0178` judge).

| HelpSteer2 Slice | N | 70B Win% | Tie% | 8B Win% | 8B Mean Score | 70B Mean Score | Gap (S − W) | 8B Parity% |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Easy (`label = 0`) | 44 | 36.4% | 25.0% | 38.6% | 4.364 | 4.432 | **`+0.068`** | 63.6% |
| Hard (`label = 1`) | 56 | 53.6% | 26.8% | 19.6% | 4.054 | 4.554 | **`+0.500`** | 46.4% |
| Overall | 100 | 46.0% | 26.0% | 28.0% | 4.190 | 4.500 | `+0.310` | 54.0% |

**Honest Negative Transfer Finding:** While HelpSteer2 complexity labels correlate with the aggregate 70B-vs-8B score gap (`+0.500` on hard vs. `+0.068` on easy), **RouteGate INT8 did not beat random or length-only routing on live `gpt-4o-mini` judge outcomes at `N = 100`** (all 95% paired bootstrap CIs cross zero):

| Policy | Strong% | Real CostRed% | Mean Judge Score | Norm. Retention% | Strong-Parity% |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Always-Strong (70B) | 100.0% | 0.0% | 4.500 | 100.0% | 100.0% |
| RouteGate INT8 (`τ = 0.40`) | 76.0% | 18.0% | 4.390 | 97.6% | 88.0% |
| Length-Only (matched `k = 76`) | 76.0% | 27.7% | 4.480 | 99.6% | 92.0% |
| Random (analytical `q = 0.76`) | 76.0% | 22.9% | 4.426 | 98.4% | 89.0% |
| RouteGate INT8 (`τ = 0.50`) | 51.0% | 39.8% | 4.270 | 94.9% | 75.0% |
| Length-Only (matched `k = 51`) | 51.0% | 49.0% | 4.360 | 96.9% | 78.0% |
| Random (analytical `q = 0.51`) | 51.0% | 46.7% | 4.348 | 96.6% | 77.5% |
| Always-Weak (8B) | 0.0% | 95.3% | 4.190 | 93.1% | 54.0% |

Diagnostic analysis of the 100 judged prompts highlights two causes:
1. **Proxy-to-live label gap:** `p_hard_int8` achieves `0.6587` AUROC against HelpSteer2 complexity labels on this subset (vs. Length-Only `0.5718`), whereas HelpSteer2 `label` only modestly predicts when 70B actually beats 8B (`0.5853` AUROC), leaving `p_hard_int8` at `0.4207` AUROC on `judge_winner == "strong"`.
2. **Judge position bias variance:** Despite balanced coin flips (`A = strong` on `49/100`), `gpt-4o-mini` preferred Response A `48` times vs. Response B `26` times (`26` ties), adding variance at `N = 100`. Dual-swap judging (A/B and B/A per prompt) and training directly on pairwise `8B vs. 70B` win/loss labels are the highest-leverage next steps.

![RouteGate Live Output Quality Evaluation](artifacts/real_quality_curve.png)

---

## Known Limitations & Production Roadmap

- **Cache lifecycle, privacy & tenancy:** Local ChromaDB has no TTL/LRU eviction, stores plaintext prompt/response text, and assumes single-tenant deployment. Production deployments should add per-tenant API keys/namespaces, TTL + eviction policies (e.g., Redis/Qdrant), and PII redaction/encryption at rest.
- **Partial OpenAI API surface:** No SSE streaming, tool-calling roles, or `response_format` forwarding.
- **Startup quantization overhead:** Dynamic INT8 quantization is applied at process startup from the FP32 checkpoint rather than loading pre-serialized quantized weights.
- **Proxy training target:** The DistilBERT router was trained on static HelpSteer2 human complexity ratings rather than pairwise `8B vs. 70B` preference data (as exposed by the live judge eval above). Future work should fine-tune on real pairwise win/loss labels with dual-swap judging and larger `N`.

## License

MIT License — see [LICENSE](LICENSE).
