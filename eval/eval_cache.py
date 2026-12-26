"""Evaluate 4 RouteGate semantic cache configurations and 5-fold out-of-fold CV.

Configurations:
    baseline_stage1        Stage-1 Cosine Only (all-MiniLM-L6-v2, top_k=1)
    two_stage_nli_top1     Two-Stage ChromaDB (top_k=1) + nli-deberta-v3-xsmall
    two_stage_nli_top3     Two-Stage ChromaDB (top_k=3) + nli-deberta-v3-xsmall
    two_stage_quora_top3   Two-Stage ChromaDB (top_k=3) + quora-distilroberta-base

Outputs:
    artifacts/cache_eval_results.json    4-config metrics, diagnostics & 5-fold OOF CV
    artifacts/cache_threshold_curve.png  2-panel before/after comparison curve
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
from sklearn.model_selection import StratifiedKFold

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

QUORA_THRESHOLDS: list[float] = [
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
    0.75,
    0.80,
    0.85,
    0.90,
    0.95,
    0.97,
    0.98,
    0.99,
]

ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
RESULTS_JSON_PATH = ARTIFACTS_DIR / "cache_eval_results.json"
CURVE_PNG_PATH = ARTIFACTS_DIR / "cache_threshold_curve.png"
CANDIDATE_THRESHOLD = 0.60
NLI_VERIFIER_MODEL = "cross-encoder/nli-deberta-v3-xsmall"
QUORA_VERIFIER_MODEL = "cross-encoder/quora-distilroberta-base"
CV_FOLDS = 5
CV_SEED = 42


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


def _select_threshold(
    train_records: list[dict],
    thresholds: list[float],
    max_fhr: float,
) -> tuple[float | None, dict | None]:
    """Select highest training THR subject to training FHR <= max_fhr (tie: higher t)."""
    pos = [r for r in train_records if r["should_hit"]]
    neg = [r for r in train_records if not r["should_hit"]]
    n_pos = max(1, len(pos))
    n_neg = max(1, len(neg))

    best_key: tuple[float, float] | None = None
    best_t: float | None = None
    best_stats: dict | None = None
    for t in thresholds:
        th = sum(
            1 for r in pos if r["passed_gate"] and r["score"] >= t and r["exact_doc_match"]
        )
        wdh = sum(
            1
            for r in pos
            if r["passed_gate"] and r["score"] >= t and not r["exact_doc_match"]
        )
        nmfh = sum(1 for r in neg if r["passed_gate"] and r["score"] >= t)
        fhr = (wdh + nmfh) / n_neg
        if fhr <= max_fhr:
            thr = th / n_pos
            key = (thr, float(t))
            if best_key is None or key > best_key:
                best_key = key
                best_t = float(t)
                best_stats = {
                    "threshold": float(t),
                    "true_hit_rate": round(thr, 6),
                    "false_hit_rate": round(fhr, 6),
                }
    return best_t, best_stats


def _run_stratified_oof_cv(
    records: list[dict],
    thresholds: list[float],
    n_splits: int = CV_FOLDS,
    seed: int = CV_SEED,
) -> dict:
    """Stratified 5-fold out-of-fold threshold selection on category."""
    categories = np.asarray([r["category"] for r in records])
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    splits = list(skf.split(np.zeros(len(records)), categories))

    rules = {
        "le_2pct_fhr": 0.02,
        "zero_fhr": 0.0,
    }
    output: dict[str, dict] = {}
    for rule_name, max_fhr in rules.items():
        total_th = 0
        total_wdh = 0
        total_nmfh = 0
        total_pos = 0
        total_neg = 0
        selected_thresholds: list[float | None] = []
        fold_details: list[dict] = []

        for fold_idx, (tr_idx, va_idx) in enumerate(splits):
            tr_recs = [records[int(i)] for i in tr_idx]
            va_recs = [records[int(i)] for i in va_idx]
            sel_t, tr_stats = _select_threshold(tr_recs, thresholds, max_fhr=max_fhr)
            selected_thresholds.append(sel_t)

            va_pos = [r for r in va_recs if r["should_hit"]]
            va_neg = [r for r in va_recs if not r["should_hit"]]
            th = (
                sum(
                    1
                    for r in va_pos
                    if r["passed_gate"] and r["score"] >= sel_t and r["exact_doc_match"]
                )
                if sel_t is not None
                else 0
            )
            wdh = (
                sum(
                    1
                    for r in va_pos
                    if r["passed_gate"]
                    and r["score"] >= sel_t
                    and not r["exact_doc_match"]
                )
                if sel_t is not None
                else 0
            )
            nmfh = (
                sum(1 for r in va_neg if r["passed_gate"] and r["score"] >= sel_t)
                if sel_t is not None
                else 0
            )

            total_th += th
            total_wdh += wdh
            total_nmfh += nmfh
            total_pos += len(va_pos)
            total_neg += len(va_neg)

            fold_details.append(
                {
                    "fold": fold_idx + 1,
                    "selected_threshold": sel_t,
                    "train_stats": tr_stats,
                    "val_true_hits": th,
                    "val_wrong_doc_hits": wdh,
                    "val_near_miss_false_hits": nmfh,
                    "val_thr": round(th / max(1, len(va_pos)), 6),
                    "val_fhr": round((wdh + nmfh) / max(1, len(va_neg)), 6),
                }
            )

        total_fh = total_wdh + total_nmfh
        oof_thr = total_th / max(1, total_pos)
        oof_fhr = total_fh / max(1, total_neg)
        denom = total_th + total_fh
        oof_precision = (total_th / denom) if denom > 0 else 1.0
        oof_f1 = (
            (2.0 * oof_precision * oof_thr / (oof_precision + oof_thr))
            if (oof_precision + oof_thr) > 0
            else 0.0
        )

        output[rule_name] = {
            "rule": f"max train THR s.t. train FHR <= {max_fhr:.2f} (tie: higher t)",
            "n_splits": n_splits,
            "seed": seed,
            "selected_thresholds": selected_thresholds,
            "oof_true_hits": total_th,
            "oof_wrong_doc_hits": total_wdh,
            "oof_near_miss_false_hits": total_nmfh,
            "oof_thr": round(oof_thr, 6),
            "oof_fhr": round(oof_fhr, 6),
            "oof_precision": round(oof_precision, 6),
            "oof_f1": round(oof_f1, 6),
            "folds": fold_details,
        }

    return output


def _collect_records(
    cache: SemanticCache,
    top_k: int,
    stage1_scores: list[float] | None = None,
) -> list[dict]:
    """Store all 200 pairs in cache and collect lookup records at threshold=0.0."""
    for i, pair in enumerate(CACHE_EVAL_PAIRS):
        cache.store(
            prompt=pair["cached_prompt"],
            response=f"cached_response_{i}",
            model="eval-model",
        )

    records: list[dict] = []
    for idx, pair in enumerate(CACHE_EVAL_PAIRS):
        res = cache.lookup(pair["query_prompt"], threshold=0.0, top_k=top_k)
        norm_exp = cache._normalize_prompt(pair["cached_prompt"])
        if not cache.use_verifier:
            s1_sim = float(res.similarity)
            passed_gate = res.matched_prompt is not None
            score = s1_sim
        else:
            assert stage1_scores is not None
            s1_sim = float(stage1_scores[idx])
            passed_gate = bool(
                res.matched_prompt is not None and s1_sim >= cache.candidate_threshold
            )
            score = float(res.similarity) if passed_gate else 0.0

        records.append(
            {
                "cached_prompt": pair["cached_prompt"],
                "query_prompt": pair["query_prompt"],
                "should_hit": pair["should_hit"],
                "category": pair["category"],
                "score": score,
                "stage1_sim": s1_sim,
                "passed_gate": passed_gate,
                "matched_prompt": res.matched_prompt,
                "exact_doc_match": res.matched_prompt == norm_exp,
                "latency_ms": float(res.latency_ms),
            }
        )
    return records


def _plot_two_panel(
    baseline: dict,
    two_stage_top3: dict,
    oof_cv_top3: dict,
    verifier_model: str,
) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.6), dpi=150, sharey=True)

    panels = [
        (
            ax1,
            baseline,
            "Stage-1 Cosine Only\n(all-MiniLM-L6-v2, top_k=1)",
            "Cosine Similarity Threshold",
            (0.70, 0.985),
            "lower left",
            True,
        ),
        (
            ax2,
            two_stage_top3,
            f"Two-Stage: ChromaDB (≥{CANDIDATE_THRESHOLD:.2f}, top_k=3) + Cross-Encoder\n({verifier_model})",
            "Bidirectional Entailment Threshold",
            (0.03, 0.97),
            "upper right",
            False,
        ),
    ]

    for ax, res, title, xlabel, xlim, legend_loc, is_stage1 in panels:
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
            offset = (-118, 92) if is_stage1 else (16, 10)
            ax.annotate(
                f"≤2% FHR (t={bt:.2f})\nTHR: {b_thr:.1f}%\nFHR: {b_fhr:.1f}%",
                xy=(bt, b_thr),
                xytext=offset,
                textcoords="offset points",
                fontsize=8.2,
                bbox={
                    "boxstyle": "round,pad=0.3",
                    "fc": "white",
                    "ec": "#2ca02c",
                    "alpha": 0.95,
                },
                arrowprops={"arrowstyle": "->", "color": "#2ca02c", "lw": 1.2},
                zorder=6,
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
                linewidth=1.8,
                label=f"0% FHR: t={zt:.2f}",
            )
            z_offset = (18, -38) if (best_row is not None and abs(zt - best_row["threshold"]) < 0.25) else (16, 14)
            ax.annotate(
                f"0% FHR (t={zt:.2f})\nTHR: {z_thr:.1f}%",
                xy=(zt, z_thr),
                xytext=z_offset,
                textcoords="offset points",
                fontsize=8.2,
                bbox={
                    "boxstyle": "round,pad=0.28",
                    "fc": "white",
                    "ec": "#6a3d9a",
                    "alpha": 0.95,
                },
                arrowprops={"arrowstyle": "->", "color": "#6a3d9a", "lw": 1.1},
                zorder=6,
            )

        if not is_stage1:
            le2 = oof_cv_top3["le_2pct_fhr"]
            zf = oof_cv_top3["zero_fhr"]
            note_text = (
                "5-Fold OOF CV (stratified by category):\n"
                f"• ≤2% rule: THR {100*le2['oof_thr']:.1f}%, FHR {100*le2['oof_fhr']:.1f}%, "
                f"Prec {le2['oof_precision']:.3f}\n"
                f"• 0% rule:  THR {100*zf['oof_thr']:.1f}%, FHR {100*zf['oof_fhr']:.1f}%, "
                f"Prec {zf['oof_precision']:.3f}"
            )
            ax.text(
                0.98,
                0.50,
                note_text,
                transform=ax.transAxes,
                ha="right",
                va="center",
                fontsize=8.0,
                bbox={
                    "boxstyle": "round,pad=0.4",
                    "fc": "#f8f9fa",
                    "ec": "#adb5bd",
                    "alpha": 0.96,
                },
                zorder=7,
            )

        ax.set_title(title, fontsize=10.8, fontweight="bold", pad=10)
        ax.set_xlabel(xlabel, fontsize=10.3)
        ax.set_xlim(*xlim)
        ax.set_ylim(0, 102)
        ax.grid(True, linestyle=":", alpha=0.6)
        ax.legend(loc=legend_loc, frameon=True, fontsize=8.3, framealpha=0.95)

    ax1.set_ylabel("Rate (%)", fontsize=10.3)
    fig.suptitle(
        "RouteGate Semantic Cache Evaluation: Stage-1 Cosine vs. Two-Stage Top-3 NLI Verifier",
        fontsize=12.8,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(CURVE_PNG_PATH, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    shared = [
        (k, v)
        for k, v in Counter(
            " ".join(p["cached_prompt"].split()) for p in CACHE_EVAL_PAIRS
        ).items()
        if v > 1
    ]

    # 1. Baseline: Stage-1 Cosine Only (all-MiniLM-L6-v2, top_k=1)
    cache_s1 = SemanticCache(
        ephemeral=True,
        collection_name="eval_baseline_stage1",
        use_verifier=False,
    )
    s1_records = _collect_records(cache_s1, top_k=1)
    s1_scores = [r["score"] for r in s1_records]
    unique_cached = cache_s1.count()
    print(
        f"Inserted {len(CACHE_EVAL_PAIRS)} pairs into ephemeral ChromaDB "
        f"({unique_cached} unique cached prompts)."
    )
    if shared:
        print(f"Shared cached_prompts (reused intentionally across categories): {shared}")
    baseline_stage1 = _evaluate_records(s1_records, STAGE1_THRESHOLDS)
    baseline_stage1["verifier_model"] = None
    baseline_stage1["top_k"] = 1
    baseline_stage1["candidate_threshold"] = None

    # 2. Two-Stage: ChromaDB (>=0.60, top_k=1) + nli-deberta-v3-xsmall
    cache_nli_1 = SemanticCache(
        ephemeral=True,
        collection_name="eval_two_stage_nli_top1",
        use_verifier=True,
        verifier_model=NLI_VERIFIER_MODEL,
        candidate_threshold=CANDIDATE_THRESHOLD,
    )
    nli_top1_records = _collect_records(cache_nli_1, top_k=1, stage1_scores=s1_scores)
    two_stage_nli_top1 = _evaluate_records(nli_top1_records, TWO_STAGE_THRESHOLDS)
    two_stage_nli_top1["verifier_model"] = NLI_VERIFIER_MODEL
    two_stage_nli_top1["top_k"] = 1
    two_stage_nli_top1["candidate_threshold"] = CANDIDATE_THRESHOLD

    # 3. Two-Stage: ChromaDB (>=0.60, top_k=3) + nli-deberta-v3-xsmall (production default)
    cache_nli_3 = SemanticCache(
        ephemeral=True,
        collection_name="eval_two_stage_nli_top3",
        use_verifier=True,
        verifier_model=NLI_VERIFIER_MODEL,
        candidate_threshold=CANDIDATE_THRESHOLD,
    )
    nli_top3_records = _collect_records(cache_nli_3, top_k=3, stage1_scores=s1_scores)
    two_stage_nli_top3 = _evaluate_records(nli_top3_records, TWO_STAGE_THRESHOLDS)
    two_stage_nli_top3["verifier_model"] = NLI_VERIFIER_MODEL
    two_stage_nli_top3["top_k"] = 3
    two_stage_nli_top3["candidate_threshold"] = CANDIDATE_THRESHOLD

    # 4. Two-Stage: ChromaDB (>=0.60, top_k=3) + quora-distilroberta-base
    cache_quora_3 = SemanticCache(
        ephemeral=True,
        collection_name="eval_two_stage_quora_top3",
        use_verifier=True,
        verifier_model=QUORA_VERIFIER_MODEL,
        candidate_threshold=CANDIDATE_THRESHOLD,
    )
    quora_top3_records = _collect_records(
        cache_quora_3, top_k=3, stage1_scores=s1_scores
    )
    two_stage_quora_top3 = _evaluate_records(quora_top3_records, QUORA_THRESHOLDS)
    two_stage_quora_top3["verifier_model"] = QUORA_VERIFIER_MODEL
    two_stage_quora_top3["top_k"] = 3
    two_stage_quora_top3["candidate_threshold"] = CANDIDATE_THRESHOLD

    # Stratified 5-fold OOF CV on baseline_stage1 and two_stage_nli_top3
    oof_cv = {
        "baseline_stage1": _run_stratified_oof_cv(s1_records, STAGE1_THRESHOLDS),
        "two_stage_nli_top3": _run_stratified_oof_cv(
            nli_top3_records, TWO_STAGE_THRESHOLDS
        ),
    }

    configs = {
        "baseline_stage1": baseline_stage1,
        "two_stage_nli_top1": two_stage_nli_top1,
        "two_stage_nli_top3": two_stage_nli_top3,
        "two_stage_quora_top3": two_stage_quora_top3,
    }

    _print_sweep("baseline_stage1: Stage-1 Cosine Only (top_k=1)", baseline_stage1)
    _print_sweep(
        f"two_stage_nli_top1: ChromaDB (>={CANDIDATE_THRESHOLD:.2f}, top_k=1) + {NLI_VERIFIER_MODEL}",
        two_stage_nli_top1,
    )
    _print_sweep(
        f"two_stage_nli_top3: ChromaDB (>={CANDIDATE_THRESHOLD:.2f}, top_k=3) + {NLI_VERIFIER_MODEL}",
        two_stage_nli_top3,
    )
    _print_sweep(
        f"two_stage_quora_top3: ChromaDB (>={CANDIDATE_THRESHOLD:.2f}, top_k=3) + {QUORA_VERIFIER_MODEL}",
        two_stage_quora_top3,
    )

    # Side-by-side 4-configuration comparison table
    print("\n=== Side-by-Side Comparison of All 4 Cache Configurations (N=200) ===")
    header = (
        f"{'Config':22s} | {'THR@<=2% (t, FHR)':22s} | {'THR@0% (t)':14s} | "
        f"{'Prec@<=2%':>9s} | {'p50 ms':>7s} | {'p95 ms':>7s}"
    )
    print(header)
    print("-" * len(header))
    for name, res in configs.items():
        le2 = res["best_threshold_le_2pct_metrics"]
        zero = res["zero_false_hit_metrics"]
        le2_str = (
            f"{100*le2['true_hit_rate']:.1f}% ({le2['threshold']:.2f}, {100*le2['false_hit_rate']:.1f}%)"
            if le2
            else "N/A"
        )
        zero_str = (
            f"{100*zero['true_hit_rate']:.1f}% ({zero['threshold']:.2f})"
            if zero
            else "None"
        )
        prec_str = f"{le2['precision']:.3f}" if le2 else "N/A"
        print(
            f"{name:22s} | {le2_str:22s} | {zero_str:14s} | "
            f"{prec_str:>9s} | {res['lookup_latency_ms']['p50']:7.2f} | "
            f"{res['lookup_latency_ms']['p95']:7.2f}"
        )

    # 5-fold OOF CV summary
    print("\n=== Stratified 5-Fold Out-of-Fold CV (stratified on category, seed=42) ===")
    for cfg_name in ("baseline_stage1", "two_stage_nli_top3"):
        print(f"\n[{cfg_name}]")
        for rule_name in ("le_2pct_fhr", "zero_fhr"):
            cv = oof_cv[cfg_name][rule_name]
            print(
                f"  {rule_name:12s} | fold_ts={cv['selected_thresholds']} | "
                f"OOF THR={100*cv['oof_thr']:.1f}% | "
                f"OOF FHR={100*cv['oof_fhr']:.1f}% | "
                f"OOF Prec={cv['oof_precision']:.3f} | "
                f"OOF F1={cv['oof_f1']:.3f}"
            )

    # Per-category summary comparing baseline vs production top_k=3 NLI
    print("\n=== Per-Category Scores: baseline_stage1 vs. two_stage_nli_top3 ===")
    print(
        f"{'Category':28s} | {'N':>3s} | {'S1 Mean':>7s} | {'S1 Med':>7s} | "
        f"{'NLI3 Mean':>9s} | {'NLI3 Med':>8s}"
    )
    print("-" * 77)
    for cat in sorted(baseline_stage1["category_stats"].keys()):
        bs = baseline_stage1["category_stats"][cat]
        ts = two_stage_nli_top3["category_stats"][cat]
        print(
            f"{cat:28s} | {bs['count']:3d} | "
            f"{bs['mean_score']:7.4f} | {bs['median_score']:7.4f} | "
            f"{ts['mean_score']:9.4f} | {ts['median_score']:8.4f}"
        )

    # False hits at production default (two_stage_nli_top3) best_threshold_le_2pct
    bt = two_stage_nli_top3["best_threshold_le_2pct"]
    print(f"\n=== two_stage_nli_top3 False Hits at threshold={bt:.2f} ===")
    fhs = two_stage_nli_top3["false_hits_at_best_threshold_le_2pct"]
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
        "embedding_model": cache_nli_3.embedding_model,
        "verifier_model": NLI_VERIFIER_MODEL,
        "quora_verifier_model": QUORA_VERIFIER_MODEL,
        "candidate_threshold": CANDIDATE_THRESHOLD,
        "default_verifier_threshold": cache_nli_3.default_threshold,
        "total_pairs": len(CACHE_EVAL_PAIRS),
        "unique_cached_prompts": unique_cached,
        "shared_cached_prompts": shared,
        "baseline_stage1": baseline_stage1,
        "two_stage_nli_top1": two_stage_nli_top1,
        "two_stage_nli_top3": two_stage_nli_top3,
        "two_stage_quora_top3": two_stage_quora_top3,
        "two_stage": two_stage_nli_top3,
        "oof_cv": oof_cv,
    }
    RESULTS_JSON_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")

    _plot_two_panel(
        baseline_stage1,
        two_stage_nli_top3,
        oof_cv["two_stage_nli_top3"],
        NLI_VERIFIER_MODEL,
    )

    print(f"\nSaved results JSON to: {RESULTS_JSON_PATH}")
    print(f"Saved 2-panel curve to: {CURVE_PNG_PATH}")


if __name__ == "__main__":
    main()
