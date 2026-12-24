"""Benchmark RouteGate component and end-to-end FastAPI gateway latencies on CPU.

Outputs:
    artifacts/latency_benchmark.json   Component + E2E latency summaries & /metrics check
    artifacts/latency_breakdown.png    p50 vs. p95 gateway overhead horizontal bar chart
"""

from __future__ import annotations

import itertools
import json
import sys
import time
from pathlib import Path

import httpx
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import app.main as app_main
from app.cache import SemanticCache
from app.providers import OpenRouterProvider
from app.router import DifficultyRouter
from app.telemetry import TelemetryLogger
from ml.cache_eval_data import CACHE_EVAL_PAIRS

ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
DATA_DIR = PROJECT_ROOT / "data"
TEST_PARQUET_PATH = DATA_DIR / "test.parquet"
RESULTS_JSON_PATH = ARTIFACTS_DIR / "latency_benchmark.json"
CHART_PNG_PATH = ARTIFACTS_DIR / "latency_breakdown.png"

SEED = 42


def summarize_latencies(samples_ms: list[float]) -> dict:
    if not samples_ms:
        return {
            "count": 0,
            "mean_ms": 0.0,
            "p50_ms": 0.0,
            "p95_ms": 0.0,
            "p99_ms": 0.0,
            "min_ms": 0.0,
            "max_ms": 0.0,
        }
    arr = np.asarray(samples_ms, dtype=np.float64)
    return {
        "count": int(len(arr)),
        "mean_ms": round(float(arr.mean()), 2),
        "p50_ms": round(float(np.percentile(arr, 50)), 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
        "p99_ms": round(float(np.percentile(arr, 99)), 2),
        "min_ms": round(float(arr.min()), 2),
        "max_ms": round(float(arr.max()), 2),
    }


def _stage1_top1_sim(cache: SemanticCache, prompt: str) -> float:
    emb = cache.embed(prompt)
    res = cache.collection.query(
        query_embeddings=[emb],
        n_results=1,
        include=["distances"],
    )
    distances = res.get("distances") or [[]]
    if not distances[0]:
        return 0.0
    return max(0.0, min(1.0, 1.0 - float(distances[0][0])))


def _cycle_to(items: list[str], target_count: int) -> list[str]:
    if not items:
        return []
    return list(itertools.islice(itertools.cycle(items), target_count))


def _print_table(title: str, rows: list[tuple[str, dict]]) -> None:
    print(f"\n=== {title} ===")
    header = (
        f"{'Path / Component':44s} | {'N':>3s} | {'Mean':>7s} | "
        f"{'p50':>7s} | {'p95':>7s} | {'p99':>7s} | {'Min':>7s} | {'Max':>7s}"
    )
    print(header)
    print("-" * len(header))
    for name, s in rows:
        print(
            f"{name:44s} | {s['count']:3d} | "
            f"{s['mean_ms']:6.2f}ms| "
            f"{s['p50_ms']:6.2f}ms| "
            f"{s['p95_ms']:6.2f}ms| "
            f"{s['p99_ms']:6.2f}ms| "
            f"{s['min_ms']:6.2f}ms| "
            f"{s['max_ms']:6.2f}ms"
        )


def _plot_latency_breakdown(e2e_overhead: dict[str, dict]) -> None:
    labels = [
        "Overall Mixed Traffic\n(25% Hit / 65% Novel / 10% Near-Miss)",
        "Near-Miss Fallback\n(NLI Reject + INT8 Router)",
        "Cache Hit\n(ChromaDB + NLI Verifier)",
        "Novel Query\n(Stage-1 Miss + INT8 Router)",
    ]
    keys = [
        "overall_mixed",
        "near_miss_routed",
        "cache_hit",
        "novel_miss_routed",
    ]
    p50_vals = [e2e_overhead[k]["p50_ms"] for k in keys]
    p95_vals = [e2e_overhead[k]["p95_ms"] for k in keys]

    y = np.arange(len(labels))
    bar_h = 0.35

    fig, ax = plt.subplots(figsize=(10.2, 5.4), dpi=150)
    bars_p50 = ax.barh(
        y + bar_h / 2,
        p50_vals,
        height=bar_h,
        color="#1f77b4",
        label="p50 Overhead (ms)",
    )
    bars_p95 = ax.barh(
        y - bar_h / 2,
        p95_vals,
        height=bar_h,
        color="#ff7f0e",
        label="p95 Overhead (ms)",
    )

    max_val = max(max(p50_vals), max(p95_vals), 1.0)
    x_pad = max_val * 0.015
    for bar in bars_p50:
        w = bar.get_width()
        ax.text(
            w + x_pad,
            bar.get_y() + bar.get_height() / 2,
            f"{w:.1f} ms",
            va="center",
            ha="left",
            fontsize=8.8,
            color="#1f3b5c",
            fontweight="bold",
        )
    for bar in bars_p95:
        w = bar.get_width()
        ax.text(
            w + x_pad,
            bar.get_y() + bar.get_height() / 2,
            f"{w:.1f} ms",
            va="center",
            ha="left",
            fontsize=8.8,
            color="#8c4200",
            fontweight="bold",
        )

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9.5)
    ax.set_xlabel("Gateway Proxy Overhead (ms) — Excluding Upstream LLM", fontsize=10.5)
    ax.set_title(
        "RouteGate CPU Gateway Overhead Breakdown (p50 vs. p95, Mocked 0 ms Upstream)",
        fontsize=12,
        fontweight="bold",
        pad=32,
    )
    ax.set_xlim(0, max_val * 1.24)
    ax.grid(True, axis="x", linestyle=":", alpha=0.6)
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=2,
        frameon=True,
        fontsize=9.2,
    )
    fig.tight_layout()
    fig.savefig(CHART_PNG_PATH, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _mock_openrouter_transport() -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            json={
                "model": body.get("model", "mock-model"),
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "Mocked response for RouteGate latency benchmark.",
                        },
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 32,
                    "completion_tokens": 64,
                    "total_tokens": 96,
                },
            },
        )

    return httpx.MockTransport(handler)


def main() -> None:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)

    test_df = pd.read_parquet(TEST_PARQUET_PATH)
    novel_prompts = (
        test_df["prompt"]
        .astype(str)
        .sample(n=100, random_state=SEED)
        .tolist()
    )

    # Build isolated ephemeral Two-Stage cache + INT8 router
    cache = SemanticCache(
        ephemeral=True,
        collection_name="routegate_latency_bench",
        use_verifier=True,
    )
    seen_cached: set[str] = set()
    for i, pair in enumerate(CACHE_EVAL_PAIRS):
        norm_c = cache._normalize_prompt(pair["cached_prompt"])
        if norm_c in seen_cached:
            continue
        seen_cached.add(norm_c)
        cache.store(
            prompt=pair["cached_prompt"],
            response=f"Cached answer for benchmark entry {i}.",
            model="meta-llama/llama-3.1-8b-instruct",
            input_tokens=16,
            output_tokens=48,
        )

    router = DifficultyRouter(use_int8=True)
    print(
        f"Initialized ephemeral cache ({cache.count()} unique entries, "
        f"candidate_threshold={cache.candidate_threshold}, "
        f"verifier_threshold={cache.default_threshold}, "
        f"verifier={cache.verifier_model}) and INT8 router "
        f"(T={router.temperature:.4f}, threshold={router.default_threshold})."
    )

    # Warmup (5 calls each)
    for p in novel_prompts[:5]:
        _ = cache.lookup(p)
        _ = router.route(p)
    # Also warm up the Stage-2 NLI cross-encoder on a known candidate
    _ = cache.lookup(CACHE_EVAL_PAIRS[0]["query_prompt"])

    # Classify paraphrase hits and hard near-miss Stage-2 rejects
    paraphrase_hit_queries: list[str] = []
    near_miss_reject_queries: list[str] = []
    for pair in CACHE_EVAL_PAIRS:
        q = pair["query_prompt"]
        s1_sim = _stage1_top1_sim(cache, q)
        res = cache.lookup(q)
        if pair["should_hit"] and res.hit:
            paraphrase_hit_queries.append(q)
        elif (
            (not pair["should_hit"])
            and s1_sim >= cache.candidate_threshold
            and (not res.hit)
        ):
            near_miss_reject_queries.append(q)

    print(
        f"Classified eval pool: {len(paraphrase_hit_queries)} true paraphrase hits, "
        f"{len(near_miss_reject_queries)} Stage-2 NLI near-miss rejects."
    )

    # -------------------------------------------------------------------------
    # Part A: Component-Level Benchmarks
    # -------------------------------------------------------------------------
    # 1. Stage-1 Fast Miss (100 novel prompts)
    novel_stage1_sims = [_stage1_top1_sim(cache, p) for p in novel_prompts]
    short_circuited = sum(1 for s in novel_stage1_sims if s < cache.candidate_threshold)
    short_circuit_rate = short_circuited / len(novel_prompts)

    novel_cache_ms: list[float] = []
    for p in novel_prompts:
        res = cache.lookup(p)
        novel_cache_ms.append(res.latency_ms)

    # 2. Two-Stage Cache Hit (cycle to 50 timed lookups)
    hit_queries_50 = _cycle_to(paraphrase_hit_queries, 50)
    hit_cache_ms: list[float] = []
    for q in hit_queries_50:
        res = cache.lookup(q)
        hit_cache_ms.append(res.latency_ms)

    # 3. Two-Stage Near-Miss Reject (cycle to 50 timed lookups)
    reject_queries_50 = _cycle_to(near_miss_reject_queries, 50)
    reject_cache_ms: list[float] = []
    for q in reject_queries_50:
        res = cache.lookup(q)
        reject_cache_ms.append(res.latency_ms)

    # 4. INT8 Router (100 novel prompts)
    router_ms: list[float] = []
    for p in novel_prompts:
        dec = router.route(p)
        router_ms.append(dec.latency_ms)

    component_results = {
        "novel_short_circuit_count": short_circuited,
        "novel_total_count": len(novel_prompts),
        "novel_short_circuit_rate_pct": round(100.0 * short_circuit_rate, 2),
        "stage1_fast_miss_cache_lookup": summarize_latencies(novel_cache_ms),
        "two_stage_cache_hit_lookup": summarize_latencies(hit_cache_ms),
        "two_stage_near_miss_reject_lookup": summarize_latencies(reject_cache_ms),
        "int8_router_route": summarize_latencies(router_ms),
    }

    _print_table(
        "Part A — Component-Level Latencies (CPU, single request)",
        [
            (
                f"Stage-1 Fast Miss ({short_circuited}/100 < 0.60)",
                component_results["stage1_fast_miss_cache_lookup"],
            ),
            (
                "Two-Stage Cache Hit (ChromaDB + NLI)",
                component_results["two_stage_cache_hit_lookup"],
            ),
            (
                "Two-Stage Near-Miss Reject (NLI)",
                component_results["two_stage_near_miss_reject_lookup"],
            ),
            (
                "INT8 DifficultyRouter.route",
                component_results["int8_router_route"],
            ),
        ],
    )

    # -------------------------------------------------------------------------
    # Part B: End-to-End FastAPI Gateway Overhead (100-request mixed workload)
    # -------------------------------------------------------------------------
    # Select 25 hits, 65 novel (prefer true < 0.60 fast misses for clean mix), 10 near-misses
    hit_25 = _cycle_to(paraphrase_hit_queries, 25)
    novel_fast_first = [
        p for p, s in zip(novel_prompts, novel_stage1_sims) if s < cache.candidate_threshold
    ]
    novel_rest = [
        p for p, s in zip(novel_prompts, novel_stage1_sims) if s >= cache.candidate_threshold
    ]
    novel_65 = (novel_fast_first + novel_rest)[:65]
    reject_10 = near_miss_reject_queries[:10]

    workload: list[tuple[str, str]] = (
        [("cache_hit", q) for q in hit_25]
        + [("novel_miss_routed", q) for q in novel_65]
        + [("near_miss_routed", q) for q in reject_10]
    )
    rng.shuffle(workload)

    # Save originals and monkeypatch app.main factories cleanly
    orig_cache_cls = app_main.SemanticCache
    orig_router_cls = app_main.DifficultyRouter
    orig_telemetry_cls = app_main.TelemetryLogger
    orig_provider_cls = app_main.OpenRouterProvider

    e2e_http_ms: dict[str, list[float]] = {
        "cache_hit": [],
        "novel_miss_routed": [],
        "near_miss_routed": [],
        "overall_mixed": [],
    }
    e2e_overhead_ms: dict[str, list[float]] = {
        "cache_hit": [],
        "novel_miss_routed": [],
        "near_miss_routed": [],
        "overall_mixed": [],
    }
    observed_tiers = {"cache": 0, "weak": 0, "strong": 0}
    group_hits = {"cache_hit": 0, "novel_miss_routed": 0, "near_miss_routed": 0}

    transport = _mock_openrouter_transport()
    try:
        app_main.SemanticCache = lambda *a, **kw: cache
        app_main.DifficultyRouter = lambda *a, **kw: router
        app_main.TelemetryLogger = lambda *a, **kw: TelemetryLogger(db_path=":memory:")
        app_main.OpenRouterProvider = lambda *a, **kw: OpenRouterProvider(
            api_key="bench-mock-key",
            transport=transport,
        )

        with TestClient(app_main.app) as client:
            for group, prompt in workload:
                payload = {
                    "model": "auto",
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0.0,
                    "max_tokens": 64,
                }
                t0 = time.perf_counter()
                resp = client.post("/v1/chat/completions", json=payload)
                http_ms = (time.perf_counter() - t0) * 1000.0
                assert resp.status_code == 200, (
                    f"Unexpected status {resp.status_code}: {resp.text}"
                )
                body = resp.json()
                rg = body["routegate"]
                overhead_ms = float(rg["proxy_overhead_ms"])
                tier = rg["tier"]
                observed_tiers[tier] = observed_tiers.get(tier, 0) + 1
                if rg["cache_hit"]:
                    group_hits[group] += 1

                e2e_http_ms[group].append(http_ms)
                e2e_http_ms["overall_mixed"].append(http_ms)
                e2e_overhead_ms[group].append(overhead_ms)
                e2e_overhead_ms["overall_mixed"].append(overhead_ms)

            metrics_resp = client.get("/metrics")
            assert metrics_resp.status_code == 200
            metrics_data = metrics_resp.json()
    finally:
        app_main.SemanticCache = orig_cache_cls
        app_main.DifficultyRouter = orig_router_cls
        app_main.TelemetryLogger = orig_telemetry_cls
        app_main.OpenRouterProvider = orig_provider_cls

    e2e_overhead_summary = {
        k: summarize_latencies(v) for k, v in e2e_overhead_ms.items()
    }
    e2e_http_summary = {k: summarize_latencies(v) for k, v in e2e_http_ms.items()}

    _print_table(
        "Part B — E2E Server-Reported proxy_overhead_ms (100-req mixed workload)",
        [
            ("Cache Hit (ChromaDB + NLI Verifier)", e2e_overhead_summary["cache_hit"]),
            (
                "Novel Query (Stage-1 Miss + INT8 Router)",
                e2e_overhead_summary["novel_miss_routed"],
            ),
            (
                "Near-Miss Fallback (NLI Reject + Router)",
                e2e_overhead_summary["near_miss_routed"],
            ),
            ("Overall Mixed Traffic (100 reqs)", e2e_overhead_summary["overall_mixed"]),
        ],
    )

    _print_table(
        "Part B — E2E HTTP Round-Trip Latency (TestClient + 0 ms Mock Upstream)",
        [
            ("Cache Hit", e2e_http_summary["cache_hit"]),
            ("Novel Miss Routed", e2e_http_summary["novel_miss_routed"]),
            ("Near-Miss Routed", e2e_http_summary["near_miss_routed"]),
            ("Overall Mixed Traffic (100 reqs)", e2e_http_summary["overall_mixed"]),
        ],
    )

    print("\n=== GET /metrics Verification (100-Request Mixed Workload) ===")
    print(f"Group cache hits: {group_hits} (expected ~25 / 0 / 0)")
    print(f"Observed tiers:   {observed_tiers}")
    print(json.dumps(metrics_data, indent=2))
    assert metrics_data["total_requests"] == 100

    results = {
        "seed": SEED,
        "cache_entries_initial": len(seen_cached),
        "candidate_threshold": cache.candidate_threshold,
        "verifier_threshold": cache.default_threshold,
        "verifier_model": cache.verifier_model,
        "router_threshold": router.default_threshold,
        "router_temperature": round(router.temperature, 6),
        "paraphrase_hit_pool_size": len(paraphrase_hit_queries),
        "near_miss_reject_pool_size": len(near_miss_reject_queries),
        "part_a_components": component_results,
        "part_b_e2e_proxy_overhead_ms": e2e_overhead_summary,
        "part_b_e2e_http_roundtrip_ms": e2e_http_summary,
        "part_b_group_cache_hits": group_hits,
        "part_b_observed_tiers": observed_tiers,
        "part_b_metrics_response": metrics_data,
    }
    RESULTS_JSON_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")
    _plot_latency_breakdown(e2e_overhead_summary)

    print(f"\nSaved latency JSON to:  {RESULTS_JSON_PATH}")
    print(f"Saved breakdown PNG to: {CHART_PNG_PATH}")


if __name__ == "__main__":
    main()
