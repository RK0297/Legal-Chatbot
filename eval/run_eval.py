"""Evaluate RouteGate's trained router on held-out test set (data/test.parquet).

Outputs:
    artifacts/router_eval_results.json  Test metrics, sweep, operating points & bootstrap CIs
    artifacts/pareto_curve.png          Cost-reduction vs. quality-retention Pareto curve
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import estimate_cost_usd, get_settings
from app.router import DifficultyRouter
from ml.train_router import compute_ece

ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
DATA_DIR = PROJECT_ROOT / "data"
CALIBRATION_PATH = ARTIFACTS_DIR / "calibration.json"
TRAIN_PARQUET_PATH = DATA_DIR / "train.parquet"
TEST_PARQUET_PATH = DATA_DIR / "test.parquet"
RESULTS_JSON_PATH = ARTIFACTS_DIR / "router_eval_results.json"
PARETO_PNG_PATH = ARTIFACTS_DIR / "pareto_curve.png"

BOOTSTRAP_SAMPLES = 1000
BOOTSTRAP_SEED = 42


def _predict_logits_and_probs(
    router: DifficultyRouter,
    prompts: list[str],
    batch_size: int = 32,
) -> tuple[np.ndarray, np.ndarray]:
    """Return raw logits and temperature-calibrated probabilities for a router."""
    all_logits: list[np.ndarray] = []
    with torch.inference_mode():
        for start in range(0, len(prompts), batch_size):
            chunk = prompts[start : start + batch_size]
            encoded = router.tokenizer(
                chunk,
                padding=True,
                truncation=True,
                max_length=router.max_length,
                return_tensors="pt",
            )
            logits = router.model(**encoded).logits.squeeze(-1)
            if logits.ndim == 0:
                logits = logits.unsqueeze(0)
            all_logits.append(logits.cpu().numpy().astype(np.float64))

    logits_np = np.concatenate(all_logits, axis=0)
    probs_uncal = 1.0 / (1.0 + np.exp(-np.clip(logits_np, -50.0, 50.0)))
    probs_cal = 1.0 / (
        1.0 + np.exp(-np.clip(logits_np / router.temperature, -50.0, 50.0))
    )
    return probs_uncal, probs_cal


def _extract_length_features(df: pd.DataFrame) -> np.ndarray:
    """Build length-only feature matrix: [est_input_tokens, char_len, word_len]."""
    prompts_s = df["prompt"].astype(str)
    est_in = df["est_input_tokens"].to_numpy(dtype=np.float64)
    char_len = prompts_s.str.len().to_numpy(dtype=np.float64)
    word_len = prompts_s.str.split().str.len().to_numpy(dtype=np.float64)
    return np.column_stack([est_in, char_len, word_len])


def _build_threshold_sweep(
    probs: np.ndarray,
    labels: np.ndarray,
    strong_cost: np.ndarray,
    weak_cost: np.ndarray,
) -> list[dict]:
    """Compute the 41-point threshold sweep (0.00 to 1.00, step 0.025)."""
    always_strong_cost = float(strong_cost.sum())
    thresholds = np.linspace(0.0, 1.0, 41)
    sweep: list[dict] = []
    for tau in thresholds:
        tau_f = round(float(tau), 4)
        route_strong = probs >= tau_f
        total_cost = float(np.where(route_strong, strong_cost, weak_cost).sum())
        cost_reduction_pct = (1.0 - total_cost / always_strong_cost) * 100.0
        quality_adequacy = (labels == 0) | route_strong
        quality_retention_pct = float(quality_adequacy.mean()) * 100.0
        hard_recall_pct = float(route_strong[labels == 1].mean()) * 100.0
        strong_rate_pct = float(route_strong.mean()) * 100.0

        sweep.append(
            {
                "threshold": tau_f,
                "strong_route_rate_pct": round(strong_rate_pct, 4),
                "total_cost_usd": round(total_cost, 6),
                "cost_reduction_pct": round(cost_reduction_pct, 4),
                "quality_retention_pct": round(quality_retention_pct, 4),
                "hard_prompt_recall_pct": round(hard_recall_pct, 4),
            }
        )
    return sweep


def _top_k_mask(scores: np.ndarray, k: int) -> np.ndarray:
    """Return boolean mask selecting exactly top-k indices deterministically."""
    n = len(scores)
    mask = np.zeros(n, dtype=bool)
    if k <= 0:
        return mask
    if k >= n:
        mask[:] = True
        return mask
    order = np.argsort(-scores, kind="mergesort")
    mask[order[:k]] = True
    return mask


def _paired_bootstrap_vs_random(
    labels: np.ndarray,
    route_strong: np.ndarray,
    rng: np.random.Generator,
    n_boot: int = BOOTSTRAP_SAMPLES,
) -> dict:
    """Paired bootstrap comparing RouteGate vs. cost-matched random router."""
    n = len(labels)
    q = float(route_strong.mean())
    rg_adeq = (labels == 0) | route_strong

    gains = np.empty(n_boot, dtype=np.float64)
    rg_quals = np.empty(n_boot, dtype=np.float64)
    rand_quals = np.empty(n_boot, dtype=np.float64)

    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        rg_q = float(rg_adeq[idx].mean()) * 100.0
        rand_route = rng.random(n) < q
        rand_q = float(((labels[idx] == 0) | rand_route).mean()) * 100.0
        rg_quals[b] = rg_q
        rand_quals[b] = rand_q
        gains[b] = rg_q - rand_q

    ci_low, ci_high = np.percentile(gains, [2.5, 97.5])
    return {
        "strong_route_fraction_q": round(q, 6),
        "n_bootstrap": n_boot,
        "rg_mean_quality_pct": round(float(rg_quals.mean()), 4),
        "random_mean_quality_pct": round(float(rand_quals.mean()), 4),
        "mean_gain_pp": round(float(gains.mean()), 4),
        "ci95_low_pp": round(float(ci_low), 4),
        "ci95_high_pp": round(float(ci_high), 4),
        "p_value": round(float(np.mean(gains <= 0.0)), 6),
    }


def _paired_bootstrap_auroc_delta(
    labels: np.ndarray,
    probs_rg: np.ndarray,
    probs_len: np.ndarray,
    rng: np.random.Generator,
    n_boot: int = BOOTSTRAP_SAMPLES,
) -> dict:
    """Paired bootstrap for AUROC(RouteGate INT8) - AUROC(Length-Only)."""
    n = len(labels)
    deltas: list[float] = []
    rg_aurocs: list[float] = []
    len_aurocs: list[float] = []

    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        y_b = labels[idx]
        if y_b.min() == y_b.max():
            continue
        a_rg = float(roc_auc_score(y_b, probs_rg[idx]))
        a_len = float(roc_auc_score(y_b, probs_len[idx]))
        rg_aurocs.append(a_rg)
        len_aurocs.append(a_len)
        deltas.append(a_rg - a_len)

    deltas_np = np.asarray(deltas, dtype=np.float64)
    ci_low, ci_high = np.percentile(deltas_np, [2.5, 97.5])
    return {
        "n_bootstrap": len(deltas),
        "rg_mean_auroc": round(float(np.mean(rg_aurocs)), 6),
        "length_mean_auroc": round(float(np.mean(len_aurocs)), 6),
        "mean_delta_auroc": round(float(deltas_np.mean()), 6),
        "ci95_low": round(float(ci_low), 6),
        "ci95_high": round(float(ci_high), 6),
        "p_value": round(float(np.mean(deltas_np <= 0.0)), 6),
    }


def _paired_bootstrap_matched_rate_vs_length(
    labels: np.ndarray,
    probs_rg: np.ndarray,
    probs_len: np.ndarray,
    strong_cost: np.ndarray,
    weak_cost: np.ndarray,
    q: float,
    rng: np.random.Generator,
    n_boot: int = BOOTSTRAP_SAMPLES,
) -> dict:
    """Paired bootstrap comparing RouteGate vs. Length-Only at matched strong-route rate q."""
    n = len(labels)
    k = int(round(q * n))
    always_strong_cost = float(strong_cost.sum())

    # Full-test actual metrics at exact top-k matched strong-route rate
    rg_mask_full = _top_k_mask(probs_rg, k)
    len_mask_full = _top_k_mask(probs_len, k)
    rg_cost_full = float(np.where(rg_mask_full, strong_cost, weak_cost).sum())
    len_cost_full = float(np.where(len_mask_full, strong_cost, weak_cost).sum())
    rg_cost_red_pct = (1.0 - rg_cost_full / always_strong_cost) * 100.0
    len_cost_red_pct = (1.0 - len_cost_full / always_strong_cost) * 100.0
    rg_qual_full = float(((labels == 0) | rg_mask_full).mean()) * 100.0
    len_qual_full = float(((labels == 0) | len_mask_full).mean()) * 100.0

    gains = np.empty(n_boot, dtype=np.float64)
    rg_quals = np.empty(n_boot, dtype=np.float64)
    len_quals = np.empty(n_boot, dtype=np.float64)

    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        y_b = labels[idx]
        rg_mask_b = _top_k_mask(probs_rg[idx], k)
        len_mask_b = _top_k_mask(probs_len[idx], k)
        rg_q = float(((y_b == 0) | rg_mask_b).mean()) * 100.0
        len_q = float(((y_b == 0) | len_mask_b).mean()) * 100.0
        rg_quals[b] = rg_q
        len_quals[b] = len_q
        gains[b] = rg_q - len_q

    ci_low, ci_high = np.percentile(gains, [2.5, 97.5])
    return {
        "strong_route_fraction_q": round(float(k / n), 6),
        "matched_k": k,
        "n_bootstrap": n_boot,
        "rg_quality_pct": round(rg_qual_full, 4),
        "length_quality_pct": round(len_qual_full, 4),
        "rg_cost_reduction_pct": round(rg_cost_red_pct, 4),
        "length_cost_reduction_pct": round(len_cost_red_pct, 4),
        "rg_mean_quality_pct": round(float(rg_quals.mean()), 4),
        "length_mean_quality_pct": round(float(len_quals.mean()), 4),
        "mean_gain_pp": round(float(gains.mean()), 4),
        "ci95_low_pp": round(float(ci_low), 4),
        "ci95_high_pp": round(float(ci_high), 4),
        "p_value": round(float(np.mean(gains <= 0.0)), 6),
    }


def _plot_pareto(
    sweep: list[dict],
    length_sweep: list[dict],
    random_curve: list[dict],
    always_strong_pt: dict,
    always_weak_pt: dict,
    op_90: dict | None,
    op_85: dict | None,
) -> None:
    fig, ax = plt.subplots(figsize=(9.6, 6.0), dpi=150)

    rg_x = [r["cost_reduction_pct"] for r in sweep]
    rg_y = [r["quality_retention_pct"] for r in sweep]
    len_x = [r["cost_reduction_pct"] for r in length_sweep]
    len_y = [r["quality_retention_pct"] for r in length_sweep]
    rnd_x = [r["cost_reduction_pct"] for r in random_curve]
    rnd_y = [r["quality_retention_pct"] for r in random_curve]

    ax.plot(
        rnd_x,
        rnd_y,
        linestyle=":",
        linewidth=2.0,
        color="#7f7f7f",
        label="Random Router (analytical)",
        zorder=2,
    )
    ax.plot(
        len_x,
        len_y,
        linestyle="--",
        marker="s",
        markersize=3.2,
        linewidth=1.9,
        color="#00897b",
        label="Length-Only Logistic Regression",
        zorder=3,
    )
    ax.plot(
        rg_x,
        rg_y,
        marker="o",
        markersize=4.5,
        linewidth=2.3,
        color="#1f77b4",
        label="RouteGate INT8 Router",
        zorder=4,
    )

    ax.scatter(
        [always_strong_pt["cost_reduction_pct"]],
        [always_strong_pt["quality_retention_pct"]],
        marker="*",
        s=200,
        color="#2ca02c",
        edgecolors="black",
        linewidths=0.6,
        label="Always-Strong Baseline",
        zorder=5,
    )
    ax.scatter(
        [always_weak_pt["cost_reduction_pct"]],
        [always_weak_pt["quality_retention_pct"]],
        marker="D",
        s=85,
        color="#d62728",
        edgecolors="black",
        linewidths=0.6,
        label="Always-Weak Baseline",
        zorder=5,
    )

    if op_90 is not None:
        ax.scatter(
            [op_90["cost_reduction_pct"]],
            [op_90["quality_retention_pct"]],
            s=95,
            color="#ff7f0e",
            edgecolors="black",
            linewidths=0.8,
            zorder=6,
        )
        ax.annotate(
            f"≥90% Quality (τ={op_90['threshold']:.3f})\n"
            f"Cost saved: {op_90['cost_reduction_pct']:.1f}%\n"
            f"Quality: {op_90['quality_retention_pct']:.1f}%",
            xy=(op_90["cost_reduction_pct"], op_90["quality_retention_pct"]),
            xytext=(24, 14),
            textcoords="offset points",
            fontsize=8.3,
            bbox={
                "boxstyle": "round,pad=0.32",
                "fc": "white",
                "ec": "#ff7f0e",
                "alpha": 0.95,
            },
            arrowprops={"arrowstyle": "->", "color": "#ff7f0e", "lw": 1.2},
            zorder=7,
        )

    if op_85 is not None:
        ax.scatter(
            [op_85["cost_reduction_pct"]],
            [op_85["quality_retention_pct"]],
            s=95,
            color="#9467bd",
            edgecolors="black",
            linewidths=0.8,
            zorder=6,
        )
        ax.annotate(
            f"≥85% Quality (τ={op_85['threshold']:.3f})\n"
            f"Cost saved: {op_85['cost_reduction_pct']:.1f}%\n"
            f"Quality: {op_85['quality_retention_pct']:.1f}%",
            xy=(op_85["cost_reduction_pct"], op_85["quality_retention_pct"]),
            xytext=(-148, -58),
            textcoords="offset points",
            fontsize=8.3,
            bbox={
                "boxstyle": "round,pad=0.32",
                "fc": "white",
                "ec": "#9467bd",
                "alpha": 0.95,
            },
            arrowprops={"arrowstyle": "->", "color": "#9467bd", "lw": 1.2},
            zorder=7,
        )

    max_cost_red = always_weak_pt["cost_reduction_pct"]
    min_qual = always_weak_pt["quality_retention_pct"]
    ax.set_title(
        "RouteGate Cost–Quality Pareto Curve (Held-Out HelpSteer2 Test Set, N=1,055)",
        fontsize=12,
        fontweight="bold",
        pad=12,
    )
    ax.set_xlabel("Cost Reduction vs. Always-Strong (%)", fontsize=10.5)
    ax.set_ylabel("Quality Retention (%)", fontsize=10.5)
    ax.set_xlim(-3, max(98, max_cost_red + 5))
    ax.set_ylim(max(0, min_qual - 6), 103.5)
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="lower left", frameon=True, fontsize=8.8, framealpha=0.95)
    fig.tight_layout()
    fig.savefig(PARETO_PNG_PATH, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    settings = get_settings()
    calibration = json.loads(CALIBRATION_PATH.read_text(encoding="utf-8"))
    train_df = pd.read_parquet(TRAIN_PARQUET_PATH)
    test_df = pd.read_parquet(TEST_PARQUET_PATH)

    prompts = test_df["prompt"].astype(str).tolist()
    labels = test_df["label"].to_numpy(dtype=np.int64)
    est_in = test_df["est_input_tokens"].to_numpy(dtype=np.int64)
    est_out = test_df["est_output_tokens"].to_numpy(dtype=np.int64)
    n = len(test_df)
    p_pos = float(labels.mean())

    print(
        f"Loaded train set: {len(train_df):,} prompts | "
        f"test set: {n:,} prompts (label=1: {100.0 * p_pos:.2f}%) | "
        f"calibration T={calibration['temperature']}, "
        f"is_smoke_test={calibration.get('is_smoke_test', False)}"
    )

    # Inference with both INT8 (production) and FP32 (reference)
    router_int8 = DifficultyRouter(use_int8=True)
    probs_int8_uncal, probs_int8_cal = _predict_logits_and_probs(router_int8, prompts)

    router_fp32 = DifficultyRouter(use_int8=False)
    probs_fp32_uncal, probs_fp32_cal = _predict_logits_and_probs(router_fp32, prompts)

    test_auroc_int8 = float(roc_auc_score(labels, probs_int8_cal))
    test_auroc_fp32 = float(roc_auc_score(labels, probs_fp32_cal))
    auroc_delta = test_auroc_int8 - test_auroc_fp32
    test_acc_int8 = float(
        accuracy_score(labels, (probs_int8_cal >= 0.50).astype(np.int64))
    )
    test_acc_fp32 = float(
        accuracy_score(labels, (probs_fp32_cal >= 0.50).astype(np.int64))
    )

    test_ece_uncalibrated = compute_ece(probs_int8_uncal, labels, n_bins=10)
    test_ece_calibrated = compute_ece(probs_int8_cal, labels, n_bins=10)
    test_ece_fp32_uncalibrated = compute_ece(probs_fp32_uncal, labels, n_bins=10)
    test_ece_fp32_calibrated = compute_ece(probs_fp32_cal, labels, n_bins=10)

    # Honest INT8 vs. FP32 quantization drift on calibrated test probabilities
    abs_prob_shift = np.abs(probs_int8_cal - probs_fp32_cal)
    int8_vs_fp32_mean_abs_prob_shift = float(np.mean(abs_prob_shift))
    int8_vs_fp32_max_abs_prob_shift = float(np.max(abs_prob_shift))
    int8_vs_fp32_decision_agreement_050 = float(
        np.mean((probs_int8_cal >= 0.50) == (probs_fp32_cal >= 0.50))
    )

    # Length-Only Logistic Regression baseline (fit strictly on train.parquet)
    x_train_len = _extract_length_features(train_df)
    y_train = train_df["label"].to_numpy(dtype=np.int64)
    x_test_len = _extract_length_features(test_df)

    length_pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(random_state=42)),
        ]
    )
    length_pipe.fit(x_train_len, y_train)
    p_hard_len = length_pipe.predict_proba(x_test_len)[:, 1].astype(np.float64)

    token_length_auroc = float(roc_auc_score(labels, est_in))
    length_baseline_auroc = float(roc_auc_score(labels, p_hard_len))
    length_baseline_acc_050 = float(
        accuracy_score(labels, (p_hard_len >= 0.50).astype(np.int64))
    )
    length_baseline_ece = compute_ece(p_hard_len, labels, n_bins=10)

    # Per-prompt simulated costs using live split (input, output) rates from app.config
    strong_cost = np.array(
        [
            estimate_cost_usd(settings.strong_model, int(i), int(o))
            for i, o in zip(est_in, est_out)
        ],
        dtype=np.float64,
    )
    weak_cost = np.array(
        [
            estimate_cost_usd(settings.weak_model, int(i), int(o))
            for i, o in zip(est_in, est_out)
        ],
        dtype=np.float64,
    )
    always_strong_cost = float(strong_cost.sum())
    always_weak_cost = float(weak_cost.sum())

    # Full 41-point threshold sweeps (0.00 to 1.00, step 0.025)
    sweep = _build_threshold_sweep(probs_int8_cal, labels, strong_cost, weak_cost)
    length_sweep = _build_threshold_sweep(p_hard_len, labels, strong_cost, weak_cost)

    # Analytical baselines
    always_strong_pt = {
        "name": "Always-Strong",
        "total_cost_usd": round(always_strong_cost, 6),
        "cost_reduction_pct": 0.0,
        "quality_retention_pct": 100.0,
        "hard_prompt_recall_pct": 100.0,
    }
    always_weak_pt = {
        "name": "Always-Weak",
        "total_cost_usd": round(always_weak_cost, 6),
        "cost_reduction_pct": round(
            (1.0 - always_weak_cost / always_strong_cost) * 100.0, 4
        ),
        "quality_retention_pct": round((1.0 - p_pos) * 100.0, 4),
        "hard_prompt_recall_pct": 0.0,
    }

    random_curve: list[dict] = []
    for q in np.linspace(0.0, 1.0, 41):
        exp_cost = float(q) * always_strong_cost + (1.0 - float(q)) * always_weak_cost
        random_curve.append(
            {
                "strong_route_fraction_q": round(float(q), 4),
                "cost_reduction_pct": round(
                    (1.0 - exp_cost / always_strong_cost) * 100.0, 4
                ),
                "quality_retention_pct": round(
                    (1.0 - p_pos * (1.0 - float(q))) * 100.0, 4
                ),
            }
        )

    # Key operating points (RouteGate INT8)
    cand_90 = [r for r in sweep if r["quality_retention_pct"] >= 90.0]
    op_90 = (
        max(cand_90, key=lambda r: (r["cost_reduction_pct"], r["quality_retention_pct"]))
        if cand_90
        else None
    )
    cand_85 = [r for r in sweep if r["quality_retention_pct"] >= 85.0]
    op_85 = (
        max(cand_85, key=lambda r: (r["cost_reduction_pct"], r["quality_retention_pct"]))
        if cand_85
        else None
    )
    op_default_050 = next(r for r in sweep if abs(r["threshold"] - 0.50) < 1e-9)

    # Paired bootstrap 95% CI vs. cost-matched random router
    rng_rand = np.random.default_rng(BOOTSTRAP_SEED)
    bootstrap_results: dict[str, dict] = {}
    for op_name, op in (
        ("op_90_quality", op_90),
        ("op_85_quality", op_85),
        ("op_default_050", op_default_050),
    ):
        if op is None:
            continue
        route_strong = probs_int8_cal >= op["threshold"]
        bootstrap_results[op_name] = _paired_bootstrap_vs_random(
            labels=labels,
            route_strong=route_strong,
            rng=rng_rand,
            n_boot=BOOTSTRAP_SAMPLES,
        )

    # Paired bootstrap 95% CI: RouteGate INT8 vs. Length-Only Baseline
    rng_len = np.random.default_rng(BOOTSTRAP_SEED)
    bootstrap_vs_length_auroc = _paired_bootstrap_auroc_delta(
        labels=labels,
        probs_rg=probs_int8_cal,
        probs_len=p_hard_len,
        rng=rng_len,
        n_boot=BOOTSTRAP_SAMPLES,
    )
    bootstrap_vs_length_matched: dict[str, dict] = {}
    for op_name, op in (
        ("op_90_quality", op_90),
        ("op_85_quality", op_85),
        ("op_default_050", op_default_050),
    ):
        if op is None:
            continue
        q_op = float((probs_int8_cal >= op["threshold"]).mean())
        bootstrap_vs_length_matched[op_name] = _paired_bootstrap_matched_rate_vs_length(
            labels=labels,
            probs_rg=probs_int8_cal,
            probs_len=p_hard_len,
            strong_cost=strong_cost,
            weak_cost=weak_cost,
            q=q_op,
            rng=rng_len,
            n_boot=BOOTSTRAP_SAMPLES,
        )

    # Print summary
    print("\n=== Held-Out Test Set Metrics (N=1,055) ===")
    m_header = (
        f"{'Model':32s} | {'AUROC':>7s} | {'Acc@0.50':>8s} | "
        f"{'ECE (uncal)':>11s} | {'ECE (cal)':>9s}"
    )
    print(m_header)
    print("-" * len(m_header))
    print(
        f"{'RouteGate INT8 (T=' + f'{router_int8.temperature:.3f})':32s} | "
        f"{test_auroc_int8:7.4f} | {test_acc_int8:8.4f} | "
        f"{test_ece_uncalibrated:11.4f} | {test_ece_calibrated:9.4f}"
    )
    print(
        f"{'RouteGate FP32 (T=' + f'{router_fp32.temperature:.3f})':32s} | "
        f"{test_auroc_fp32:7.4f} | {test_acc_fp32:8.4f} | "
        f"{test_ece_fp32_uncalibrated:11.4f} | {test_ece_fp32_calibrated:9.4f}"
    )
    print(
        f"{'Length-Only LogReg (3 feats)':32s} | "
        f"{length_baseline_auroc:7.4f} | {length_baseline_acc_050:8.4f} | "
        f"{'N/A':>11s} | {length_baseline_ece:9.4f}"
    )
    print(
        f"{'Raw est_input_tokens (1 feat)':32s} | "
        f"{token_length_auroc:7.4f} | {'N/A':>8s} | {'N/A':>11s} | {'N/A':>9s}"
    )
    print(f"\nINT8 vs. FP32 AUROC delta:             {auroc_delta:+.4f}")
    print(f"INT8 vs. FP32 mean |prob shift|:       {int8_vs_fp32_mean_abs_prob_shift:.6f}")
    print(f"INT8 vs. FP32 max  |prob shift|:       {int8_vs_fp32_max_abs_prob_shift:.6f}")
    print(
        f"INT8 vs. FP32 agreement @ tau=0.50:    "
        f"{int8_vs_fp32_decision_agreement_050 * 100.0:.2f}%"
    )
    print(
        f"always_strong_cost: ${always_strong_cost:.6f} | "
        f"always_weak_cost: ${always_weak_cost:.6f} "
        f"(max reduction={always_weak_pt['cost_reduction_pct']:.2f}%)"
    )

    print("\n=== Operating Points & Baselines (Live OpenRouter Pricing) ===")
    op_header = (
        f"{'Operating Point':18s} | {'Tau':>5s} | {'Strong%':>7s} | "
        f"{'CostRed%':>8s} | {'Quality%':>8s} | {'HardRec%':>8s}"
    )
    print(op_header)
    print("-" * len(op_header))
    print(
        f"{'Always-Strong':18s} | {'0.000':>5s} | {'100.0%':>7s} | "
        f"{always_strong_pt['cost_reduction_pct']:7.2f}% | "
        f"{always_strong_pt['quality_retention_pct']:7.2f}% | "
        f"{always_strong_pt['hard_prompt_recall_pct']:7.2f}%"
    )
    for label_name, op in (
        ("op_90_quality", op_90),
        ("op_85_quality", op_85),
        ("op_default_050", op_default_050),
    ):
        if op is None:
            continue
        print(
            f"{label_name:18s} | {op['threshold']:5.3f} | "
            f"{op['strong_route_rate_pct']:6.1f}% | "
            f"{op['cost_reduction_pct']:7.2f}% | "
            f"{op['quality_retention_pct']:7.2f}% | "
            f"{op['hard_prompt_recall_pct']:7.2f}%"
        )
    print(
        f"{'Always-Weak':18s} | {'1.000':>5s} | {'0.0%':>7s} | "
        f"{always_weak_pt['cost_reduction_pct']:7.2f}% | "
        f"{always_weak_pt['quality_retention_pct']:7.2f}% | "
        f"{always_weak_pt['hard_prompt_recall_pct']:7.2f}%"
    )

    print("\n=== Paired Bootstrap 95% CI vs. Cost-Matched Random Router (B=1,000) ===")
    for op_name, bres in bootstrap_results.items():
        print(
            f"  {op_name:15s} (q={bres['strong_route_fraction_q']:.3f}): "
            f"RouteGate={bres['rg_mean_quality_pct']:.2f}% vs "
            f"Random={bres['random_mean_quality_pct']:.2f}% | "
            f"gain={bres['mean_gain_pp']:+.2f} pp | "
            f"95% CI=[{bres['ci95_low_pp']:+.2f}, {bres['ci95_high_pp']:+.2f}] pp | "
            f"p={bres['p_value']:.4f}"
        )

    print("\n=== Paired Bootstrap 95% CI: RouteGate INT8 vs. Length-Only (B=1,000) ===")
    print(
        f"  AUROC delta (RG - Len): {bootstrap_vs_length_auroc['mean_delta_auroc']:+.4f} "
        f"(RG={bootstrap_vs_length_auroc['rg_mean_auroc']:.4f} vs "
        f"Len={bootstrap_vs_length_auroc['length_mean_auroc']:.4f}) | "
        f"95% CI=[{bootstrap_vs_length_auroc['ci95_low']:+.4f}, "
        f"{bootstrap_vs_length_auroc['ci95_high']:+.4f}] | "
        f"p={bootstrap_vs_length_auroc['p_value']:.4f}"
    )
    for op_name, bres in bootstrap_vs_length_matched.items():
        print(
            f"  {op_name:15s} (q={bres['strong_route_fraction_q']:.3f}, k={bres['matched_k']}): "
            f"Q_RG={bres['rg_mean_quality_pct']:.2f}% vs "
            f"Q_Len={bres['length_mean_quality_pct']:.2f}% | "
            f"gain={bres['mean_gain_pp']:+.2f} pp | "
            f"95% CI=[{bres['ci95_low_pp']:+.2f}, {bres['ci95_high_pp']:+.2f}] pp | "
            f"p={bres['p_value']:.4f} | "
            f"CostRed RG={bres['rg_cost_reduction_pct']:.2f}% vs "
            f"Len={bres['length_cost_reduction_pct']:.2f}%"
        )

    print("\n=== Threshold Sweep (step=0.05 subset for display; full 41 pts in JSON) ===")
    sw_header = (
        f"{'Tau':>5s} | {'Strong%':>7s} | {'CostRed%':>8s} | "
        f"{'Quality%':>8s} | {'HardRec%':>8s}"
    )
    print(sw_header)
    print("-" * len(sw_header))
    for row in sweep[::2]:
        print(
            f"{row['threshold']:5.3f} | "
            f"{row['strong_route_rate_pct']:6.1f}% | "
            f"{row['cost_reduction_pct']:7.2f}% | "
            f"{row['quality_retention_pct']:7.2f}% | "
            f"{row['hard_prompt_recall_pct']:7.2f}%"
        )

    results = {
        "train_rows": int(len(train_df)),
        "test_rows": n,
        "positive_rate": round(p_pos, 6),
        "strong_model": settings.strong_model,
        "weak_model": settings.weak_model,
        "temperature": round(router_int8.temperature, 6),
        "is_smoke_test": bool(calibration.get("is_smoke_test", False)),
        "test_auroc_int8": round(test_auroc_int8, 6),
        "test_auroc_fp32": round(test_auroc_fp32, 6),
        "auroc_delta": round(auroc_delta, 6),
        "test_acc_int8": round(test_acc_int8, 6),
        "test_acc_fp32": round(test_acc_fp32, 6),
        "test_ece_uncalibrated": round(test_ece_uncalibrated, 6),
        "test_ece_calibrated": round(test_ece_calibrated, 6),
        "test_ece_fp32_uncalibrated": round(test_ece_fp32_uncalibrated, 6),
        "test_ece_fp32_calibrated": round(test_ece_fp32_calibrated, 6),
        "int8_vs_fp32_mean_abs_prob_shift": round(
            int8_vs_fp32_mean_abs_prob_shift, 6
        ),
        "int8_vs_fp32_max_abs_prob_shift": round(
            int8_vs_fp32_max_abs_prob_shift, 6
        ),
        "int8_vs_fp32_decision_agreement_050": round(
            int8_vs_fp32_decision_agreement_050, 6
        ),
        "token_length_auroc": round(token_length_auroc, 6),
        "length_baseline_auroc": round(length_baseline_auroc, 6),
        "length_baseline_acc_050": round(length_baseline_acc_050, 6),
        "length_baseline_ece": round(length_baseline_ece, 6),
        "length_baseline": {
            "model": "StandardScaler + LogisticRegression(random_state=42)",
            "features": ["est_input_tokens", "char_len", "word_len"],
            "train_rows": int(len(train_df)),
            "token_length_auroc": round(token_length_auroc, 6),
            "length_baseline_auroc": round(length_baseline_auroc, 6),
            "length_baseline_acc_050": round(length_baseline_acc_050, 6),
            "length_baseline_ece": round(length_baseline_ece, 6),
            "sweep": length_sweep,
        },
        "baselines": {
            "always_strong": always_strong_pt,
            "always_weak": always_weak_pt,
            "random_curve": random_curve,
        },
        "operating_points": {
            "op_90_quality": op_90,
            "op_85_quality": op_85,
            "op_default_050": op_default_050,
        },
        "bootstrap_vs_random": bootstrap_results,
        "bootstrap_vs_length": {
            "auroc_delta": bootstrap_vs_length_auroc,
            "matched_rate": bootstrap_vs_length_matched,
        },
        "sweep": sweep,
    }
    RESULTS_JSON_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")

    _plot_pareto(
        sweep=sweep,
        length_sweep=length_sweep,
        random_curve=random_curve,
        always_strong_pt=always_strong_pt,
        always_weak_pt=always_weak_pt,
        op_90=op_90,
        op_85=op_85,
    )

    print(f"\nSaved results JSON to: {RESULTS_JSON_PATH}")
    print(f"Saved Pareto curve to: {PARETO_PNG_PATH}")


if __name__ == "__main__":
    main()
