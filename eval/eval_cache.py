"""Compare Stage-1 Cosine Only vs. Two-Stage ChromaDB + Cross-Encoder Semantic Cache.

Outputs:
    artifacts/cache_eval_results.json    Baseline vs. Two-Stage sweep metrics & diagnostics
    artifacts/cache_threshold_curve.png  2-panel side-by-side comparison curve
"""

from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.cache import SemanticCache
from ml.cache_eval_data import CACHE_EVAL_PAIRS

STAGE1_THRESHOLDS: list[float] = [
    0.70,
    0.75,
    0.80,
    0.82,
    0.85,
    0.88,
    0.90,
    0.91,
    0.92,
    0.93,
    0.94,
    0.95,
    0.96,
    0.97,
    0.98,
]

TWO_STAGE_THRESHOLDS: list[float] = [
    0.05,
    0.10,
    0.15,
    0.20,
    0.25,
    0.30,
    0.40,
    0.50,
    0.60,
    0.70,
    0.80,
    0.85,
    0.90,
    0.95,
]

ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
RESULTS_JSON_PATH = ARTIFACTS_DIR / "cache_eval_results.json"
CURVE_PNG_PATH = ARTIFACTS_DIR / "cache_threshold_curve.png"


def _evaluate_records(records: list[dict], thresholds: list[float]) -> dict:
    pos_records = [r for r in records if r["should_hit"]]
    neg_records = [r for r in records if not r["should_hit"]]
    n_pos = len(pos_records)
    n_neg = len(neg_records)

    sweep: list[dict] = []
    for t in thresholds:
        true_hits = sum(
            1
            for r in pos_records
            if r["passed_gate"] and r["score"] >= t and r["exact_doc_match"]
        )
        wrong_doc_hits = sum(
            1
            for r in pos_records
            if r["passed_gate"] and r["score"] >= t and not r["exact_doc_match"]
        )
        near_miss_false_hits = sum(
            1 for r in neg_records if r["passed_gate"] and r["score"] >= t
        )

        total_false_hits = near_miss_false_hits + wrong_doc_hits
        true_hit_rate = true_hits / max(1, n_pos)
        false_hit_rate = total_false_hits / max(1, n_neg)
        near_miss_false_hit_rate = near_miss_false_hits / max(1, n_neg)

        denom = true_hits + total_false_hits
        precision = (true_hits / denom) if denom > 0 else 1.0
        f1 = (
            (2.0 * precision * true_hit_rate / (precision + true_hit_rate))
            if (precision + true_hit_rate) > 0
            else 0.0
        )

        sweep.append(
            {
                "threshold": t,
                "true_hits": true_hits,
                "wrong_doc_hits": wrong_doc_hits,
                "near_miss_false_hits": near_miss_false_hits,
                "true_hit_rate": round(true_hit_rate, 6),
                "false_hit_rate": round(false_hit_rate, 6),
                "near_miss_false_hit_rate": round(near_miss_false_hit_rate, 6),
                "precision": round(precision, 6),
                "f1": round(f1, 6),
            }
        )

    eligible_le_2pct = [row for row in sweep if row["false_hit_rate"] <= 0.02]
    best_le_2pct_row = (
        max(
            eligible_le_2pct,
            key=lambda r: (r["true_hit_rate"], -r["false_hit_rate"], r["threshold"]),
        )
        if eligible_le_2pct
        else None
    )
    best_f1_row = max(
        sweep,
        key=lambda r: (r["f1"], -r["false_hit_rate"], r["threshold"]),
    )
    zero_fh_rows = [row for row in sweep if row["false_hit_rate"] == 0.0]
    zero_fh_row = (
        min(zero_fh_rows, key=lambda r: r["threshold"]) if zero_fh_rows else None
    )

    by_cat: dict[str, list[float]] = defaultdict(list)
    for r in records:
        by_cat[r["category"]].append(r["score"] if r["passed_gate"] else 0.0)

    category_stats: dict[str, dict[str, float]] = {}
    for cat in sorted(by_cat.keys()):
        arr = np.asarray(by_cat[cat], dtype=np.float64)
        category_stats[cat] = {
            "count": int(len(arr)),
            "mean_score": round(float(arr.mean()), 4),
            "median_score": round(float(np.median(arr)), 4),
            "min_score": round(float(arr.min()), 4),
            "max_score": round(float(arr.max()), 4),
        }

    lat_arr = np.asarray([r["latency_ms"] for r in records], dtype=np.float64)
    p50_ms = float(np.percentile(lat_arr, 50))
    p95_ms = float(np.percentile(lat_arr, 95))

    false_hits_at_best: list[dict] = []
    if best_le_2pct_row is not None:
        bt = best_le_2pct_row["threshold"]
        for r in records:
            if not (r["passed_gate"] and r["score"] >= bt):
                continue
            if not r["should_hit"]:
                false_hits_at_best.append(
                    {
                        "type": "near_miss",
                        "category": r["category"],
                        "score": round(r["score"], 4),
                        "cached_prompt": r["cached_prompt"],
                        "query_prompt": r["query_prompt"],
                        "matched_prompt": r["matched_prompt"],
                    }
                )
            elif not r["exact_doc_match"]:
                false_hits_at_best.append(
                    {
                        "type": "wrong_doc",
                        "category": r["category"],
                        "score": round(r["score"], 4),
                        "cached_prompt": r["cached_prompt"],
                        "query_prompt": r["query_prompt"],
                        "matched_prompt": r["matched_prompt"],
                    }
                )

    return {
        "n_positive": n_pos,
        "n_negative": n_neg,
        "stage1_pass_count": sum(1 for r in records if r["passed_gate"]),
        "best_threshold_le_2pct": (
            best_le_2pct_row["threshold"] if best_le_2pct_row else None
        ),
        "best_threshold_le_2pct_metrics": best_le_2pct_row,
        "best_threshold_f1": best_f1_row["threshold"],
        "best_threshold_f1_metrics": best_f1_row,
        "zero_false_hit_threshold": zero_fh_row["threshold"] if zero_fh_row else None,
        "zero_false_hit_metrics": zero_fh_row,
        "lookup_latency_ms": {
            "p50": round(p50_ms, 3),
            "p95": round(p95_ms, 3),
        },
        "category_stats": category_stats,
        "false_hits_at_best_threshold_le_2pct": false_hits_at_best,
        "sweep": sweep,
    }


def _print_sweep(title: str, result: dict) -> None:
    print(f"\n=== {title} ===")
    header = (
        f"{'Thresh':>6s} | {'THR':>7s} | {'FHR':>7s} | {'NM_FHR':>7s} | "
        f"{'TH':>3s} | {'WDH':>3s} | {'NMFH':>4s} | {'Prec':>6s} | {'F1':>6s}"
    )
    print(header)
    print("-" * len(header))
    best_t = result["best_threshold_le_2pct"]
    zero_t = result["zero_false_hit_threshold"]
    for row in result["sweep"]:
        tags = []
        if row["threshold"] == best_t:
            tags.append("*")
        if row["threshold"] == zero_t:
            tags.append("0%FHR")
        suffix = (" " + ",".join(tags)) if tags else ""
        print(
            f"{row['threshold']:6.2f} | "
            f"{100.0 * row['true_hit_rate']:6.1f}% | "
            f"{100.0 * row['false_hit_rate']:6.1f}% | "
            f"{100.0 * row['near_miss_false_hit_rate']:6.1f}% | "
            f"{row['true_hits']:3d} | "
            f"{row['wrong_doc_hits']:3d} | "
            f"{row['near_miss_false_hits']:4d} | "
            f"{row['precision']:6.3f} | "
            f"{row['f1']:6.3f}{suffix}"
        )


def _plot_two_panel(baseline: dict, two_stage: dict, verifier_model: str) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.2), dpi=150, sharey=True)

    panels = [
        (
            ax1,
            baseline,
            "Stage-1 Cosine Only\n(all-MiniLM-L6-v2)",
            "Cosine Similarity Threshold",
            (0.70, 0.985),
            "lower left",
        ),
        (
            ax2,
            two_stage,
            f"Two-Stage: ChromaDB (≥0.60) + Cross-Encoder\n({verifier_model})",
            "Bidirectional Entailment Threshold",
            (0.05, 0.96),
            "upper right",
        ),
    ]

    for ax, res, title, xlabel, xlim, legend_loc in panels:
        sweep = res["sweep"]
        xs = [r["threshold"] for r in sweep]
        thr_pct = [100.0 * r["true_hit_rate"] for r in sweep]
        fhr_pct = [100.0 * r["false_hit_rate"] for r in sweep]

        ax.plot(
            xs,
            thr_pct,
            marker="o",
            linewidth=2.2,
            markersize=5,
            color="#1f77b4",
            label="True Cache Hit Rate (Paraphrases)",
        )
        ax.plot(
            xs,
            fhr_pct,
            marker="s",
            linewidth=2.2,
            markersize=5,
            color="#d62728",
            label="False Cache Hit Rate (Near-Misses)",
        )

        best_row = res["best_threshold_le_2pct_metrics"]
        if best_row is not None:
            bt = best_row["threshold"]
            b_thr = 100.0 * best_row["true_hit_rate"]
            b_fhr = 100.0 * best_row["false_hit_rate"]
            ax.axvline(
                bt,
                color="#2ca02c",
                linestyle="--",
                linewidth=1.8,
                label=f"≤2% FHR: t={bt:.2f}",
            )
            if bt > 0.7:
                offset = (-94, 34)
            else:
                offset = (16, 18)
            ax.annotate(
                f"t = {bt:.2f}\nTHR: {b_thr:.1f}%\nFHR: {b_fhr:.1f}%",
                xy=(bt, b_thr),
                xytext=offset,
                textcoords="offset points",
                fontsize=8.5,
                bbox={
                    "boxstyle": "round,pad=0.3",
                    "fc": "white",
                    "ec": "#2ca02c",
                    "alpha": 0.94,
                },
                arrowprops={"arrowstyle": "->", "color": "#2ca02c", "lw": 1.2},
            )

        zero_row = res["zero_false_hit_metrics"]
        if zero_row is not None and (
            best_row is None or zero_row["threshold"] != best_row["threshold"]
        ):
            zt = zero_row["threshold"]
            z_thr = 100.0 * zero_row["true_hit_rate"]
            ax.axvline(
                zt,
                color="#6a3d9a",
                linestyle=":",
                linewidth=1.7,
                label=f"0% FHR: t={zt:.2f}",
            )
            ax.annotate(
                f"0% FHR\nt={zt:.2f} ({z_thr:.1f}%)",
                xy=(zt, z_thr),
                xytext=(14, 18),
                textcoords="offset points",
                fontsize=8.0,
                bbox={
                    "boxstyle": "round,pad=0.25",
                    "fc": "white",
                    "ec": "#6a3d9a",
                    "alpha": 0.92,
                },
                arrowprops={"arrowstyle": "->", "color": "#6a3d9a", "lw": 1.1},
            )

        ax.set_title(title, fontsize=11, fontweight="bold", pad=10)
        ax.set_xlabel(xlabel, fontsize=10.5)
        ax.set_xlim(*xlim)
        ax.set_ylim(0, 100)
        ax.grid(True, linestyle=":", alpha=0.6)
        ax.legend(loc=legend_loc, frameon=True, fontsize=8.5)

    ax1.set_ylabel("Rate (%)", fontsize=10.5)
    fig.suptitle(
        "RouteGate Semantic Cache Evaluation: Before vs. After Stage-2 NLI Verification",
        fontsize=13,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(CURVE_PNG_PATH, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    # Check shared cached_prompt strings across pairs
    shared = [
        (k, v)
        for k, v in Counter(" ".join(p["cached_prompt"].split()) for p in CACHE_EVAL_PAIRS).items()
        if v > 1
    ]

    # Build a single two-stage ephemeral cache (also lets us run Stage-1 only baseline)
    cache_s1 = SemanticCache(ephemeral=True, collection_name="eval_stage1", use_verifier=False)
    for i, pair in enumerate(CACHE_EVAL_PAIRS):
        cache_s1.store(
            prompt=pair["cached_prompt"],
            response=f"cached_response_{i}",
            model="eval-model",
        )
    unique_cached = cache_s1.count()

    print(
        f"Inserted {len(CACHE_EVAL_PAIRS)} pairs into ephemeral ChromaDB "
        f"({unique_cached} unique cached prompts)."
    )
    if shared:
        print(f"Shared cached_prompts (reused intentionally across categories): {shared}")

    # Baseline: Stage-1 Cosine Only
    s1_records: list[dict] = []
    for pair in CACHE_EVAL_PAIRS:
        res = cache_s1.lookup(pair["query_prompt"], threshold=0.0)
        norm_exp = cache_s1._normalize_prompt(pair["cached_prompt"])
        s1_records.append(
            {
                "cached_prompt": pair["cached_prompt"],
                "query_prompt": pair["query_prompt"],
                "should_hit": pair["should_hit"],
                "category": pair["category"],
                "score": float(res.similarity),
                "passed_gate": res.matched_prompt is not None,
                "matched_prompt": res.matched_prompt,
                "exact_doc_match": res.matched_prompt == norm_exp,
                "latency_ms": float(res.latency_ms),
            }
        )
    baseline = _evaluate_records(s1_records, STAGE1_THRESHOLDS)

    # Two-Stage: ChromaDB recall (>= candidate_threshold) + Cross-Encoder verifier
    cache_2s = SemanticCache(
        ephemeral=True, collection_name="eval_two_stage", use_verifier=True
    )
    for i, pair in enumerate(CACHE_EVAL_PAIRS):
        cache_2s.store(
            prompt=pair["cached_prompt"],
            response=f"cached_response_{i}",
            model="eval-model",
        )

    s2_records: list[dict] = []
    for idx, pair in enumerate(CACHE_EVAL_PAIRS):
        res = cache_2s.lookup(pair["query_prompt"], threshold=0.0)
        norm_exp = cache_2s._normalize_prompt(pair["cached_prompt"])
        passed_gate = s1_records[idx]["score"] >= cache_2s.candidate_threshold
        s2_records.append(
            {
                "cached_prompt": pair["cached_prompt"],
                "query_prompt": pair["query_prompt"],
                "should_hit": pair["should_hit"],
                "category": pair["category"],
                "score": float(res.similarity) if passed_gate else 0.0,
                "stage1_sim": s1_records[idx]["score"],
                "passed_gate": bool(passed_gate and res.matched_prompt is not None),
                "matched_prompt": res.matched_prompt,
                "exact_doc_match": res.matched_prompt == norm_exp,
                "latency_ms": float(res.latency_ms),
            }
        )
    two_stage = _evaluate_records(s2_records, TWO_STAGE_THRESHOLDS)

    _print_sweep("Baseline: Stage-1 Cosine Only (all-MiniLM-L6-v2)", baseline)
    _print_sweep(
        f"Two-Stage: ChromaDB (>={cache_2s.candidate_threshold:.2f}) + {cache_2s.verifier_model}",
        two_stage,
    )

    # Side-by-side summary table
    print("\n=== Side-by-Side Comparison: Baseline vs. Two-Stage ===")
    b_le2 = baseline["best_threshold_le_2pct_metrics"]
    t_le2 = two_stage["best_threshold_le_2pct_metrics"]
    b_zero = baseline["zero_false_hit_metrics"]
    t_zero = two_stage["zero_false_hit_metrics"]
    b_f1 = baseline["best_threshold_f1_metrics"]
    t_f1 = two_stage["best_threshold_f1_metrics"]

    def fmt_le2(m: dict | None) -> str:
        if not m:
            return "N/A"
        return (
            f"{100*m['true_hit_rate']:.1f}% @ t={m['threshold']:.2f} "
            f"(FHR={100*m['false_hit_rate']:.1f}%, Prec={m['precision']:.3f})"
        )

    def fmt_zero(m: dict | None) -> str:
        if not m:
            return "None (never reaches 0%)"
        return f"{100*m['true_hit_rate']:.1f}% @ t={m['threshold']:.2f} (Prec=1.000)"

    comp_rows = [
        ("THR at FHR <= 2%", fmt_le2(b_le2), fmt_le2(t_le2)),
        ("THR at FHR == 0%", fmt_zero(b_zero), fmt_zero(t_zero)),
        (
            "Best F1",
            f"{b_f1['f1']:.3f} @ t={b_f1['threshold']:.2f} (FHR={100*b_f1['false_hit_rate']:.1f}%)",
            f"{t_f1['f1']:.3f} @ t={t_f1['threshold']:.2f} (FHR={100*t_f1['false_hit_rate']:.1f}%)",
        ),
        (
            "Stage-1 Recall Gate",
            "200/200 (100%)",
            f"{two_stage['stage1_pass_count']}/200 (sim >= {cache_2s.candidate_threshold:.2f})",
        ),
        (
            "Lookup Latency p50",
            f"{baseline['lookup_latency_ms']['p50']:.2f} ms",
            f"{two_stage['lookup_latency_ms']['p50']:.2f} ms",
        ),
        (
            "Lookup Latency p95",
            f"{baseline['lookup_latency_ms']['p95']:.2f} ms",
            f"{two_stage['lookup_latency_ms']['p95']:.2f} ms",
        ),
    ]
    print(f"{'Metric':22s} | {'Stage-1 Cosine Only':38s} | {'Two-Stage (RouteGate)':38s}")
    print("-" * 104)
    for name, left, right in comp_rows:
        print(f"{name:22s} | {left:38s} | {right:38s}")

    # Per-category mean & median scores side-by-side
    print("\n=== Per-Category Scores: Baseline Cosine vs. Two-Stage Verify Score ===")
    print(
        f"{'Category':28s} | {'N':>3s} | {'S1 Mean':>7s} | {'S1 Med':>7s} | "
        f"{'2S Mean':>7s} | {'2S Med':>7s}"
    )
    print("-" * 74)
    for cat in sorted(baseline["category_stats"].keys()):
        bs = baseline["category_stats"][cat]
        ts = two_stage["category_stats"][cat]
        print(
            f"{cat:28s} | {bs['count']:3d} | "
            f"{bs['mean_score']:7.4f} | {bs['median_score']:7.4f} | "
            f"{ts['mean_score']:7.4f} | {ts['median_score']:7.4f}"
        )

    # False hits at Two-Stage best_threshold_le_2pct
    bt = two_stage["best_threshold_le_2pct"]
    print(f"\n=== Two-Stage False Hits at threshold={bt:.2f} ===")
    fhs = two_stage["false_hits_at_best_threshold_le_2pct"]
    if not fhs:
        print("  None (0 false hits).")
    else:
        for fh in fhs:
            print(
                f"  [{fh['type']} | {fh['category']} | score={fh['score']:.4f}]\n"
                f"    cached:  {fh['cached_prompt']}\n"
                f"    query:   {fh['query_prompt']}"
            )
            if fh["type"] == "wrong_doc":
                print(f"    matched: {fh['matched_prompt']}")

    results = {
        "embedding_model": cache_2s.embedding_model,
        "verifier_model": cache_2s.verifier_model,
        "candidate_threshold": cache_2s.candidate_threshold,
        "default_verifier_threshold": cache_2s.default_threshold,
        "total_pairs": len(CACHE_EVAL_PAIRS),
        "unique_cached_prompts": unique_cached,
        "shared_cached_prompts": shared,
        "baseline_stage1": baseline,
        "two_stage": two_stage,
    }
    RESULTS_JSON_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")

    _plot_two_panel(baseline, two_stage, cache_2s.verifier_model)

    print(f"\nSaved results JSON to: {RESULTS_JSON_PATH}")
    print(f"Saved 2-panel curve to: {CURVE_PNG_PATH}")


if __name__ == "__main__":
    main()
