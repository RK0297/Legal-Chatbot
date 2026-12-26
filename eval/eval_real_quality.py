"""Evaluate RouteGate on REAL OpenRouter generations with a blind LLM-as-a-judge.

Draws a deterministic stratified sample of N=100 prompts from data/test.parquet,
generates responses from both weak (8B) and strong (70B) models via OpenRouter,
runs a position-debiased blind judge (openai/gpt-4o-mini), and compares real
output quality and real USD cost across routing policies.

Outputs:
    artifacts/real_quality_generations.jsonl  Resumable per-prompt records
    artifacts/real_quality_eval.json          Summary tables, latency, spend & CIs
    artifacts/real_quality_curve.png          2-panel quality/cost & judge breakdown
"""

from __future__ import annotations

import asyncio
import json
import random
import re
import sys
import time
from pathlib import Path
from typing import Any

import httpx
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import estimate_cost_usd, get_settings
from app.router import DifficultyRouter

ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
DATA_DIR = PROJECT_ROOT / "data"
TRAIN_PARQUET_PATH = DATA_DIR / "train.parquet"
TEST_PARQUET_PATH = DATA_DIR / "test.parquet"
GENERATIONS_JSONL_PATH = ARTIFACTS_DIR / "real_quality_generations.jsonl"
EVAL_JSON_PATH = ARTIFACTS_DIR / "real_quality_eval.json"
CURVE_PNG_PATH = ARTIFACTS_DIR / "real_quality_curve.png"

SAMPLE_SIZE = 100
SAMPLE_SEED = 42
JUDGE_MODEL = "openai/gpt-4o-mini"
CONCURRENCY = 4
MAX_RETRIES = 4
BOOTSTRAP_SAMPLES = 1000
BOOTSTRAP_SEED = 42
KEY_THRESHOLDS = (0.40, 0.45, 0.50)

JUDGE_SYSTEM_PROMPT = (
    "You are an impartial, strict AI response quality judge. "
    "Given a user prompt and two candidate responses (Response A and Response B), "
    "evaluate both on accuracy, completeness, and instruction following using an "
    "integer scale from 1 (very poor) to 5 (excellent). Choose the better response "
    'as "A", "B", or "tie" if they are practically equal in quality. '
    "Return ONLY valid JSON with this exact schema:\n"
    '{"score_a": <int 1-5>, "score_b": <int 1-5>, '
    '"winner": "<A|B|tie>", "reason": "<1 short sentence under 30 words>"}'
)


def _validate_api_key(api_key: str) -> str:
    cleaned = (api_key or "").strip()
    lowered = cleaned.lower()
    if (
        not cleaned
        or "your_" in lowered
        or "placeholder" in lowered
        or "changeme" in lowered
        or cleaned.endswith("_here")
    ):
        raise SystemExit(
            "ERROR: LLM_API_KEY is missing or still a placeholder in .env. "
            "Set a valid OpenRouter API key before running eval/eval_real_quality.py."
        )
    return cleaned


def _extract_length_features(df: pd.DataFrame) -> np.ndarray:
    prompts_s = df["prompt"].astype(str)
    est_in = df["est_input_tokens"].to_numpy(dtype=np.float64)
    char_len = prompts_s.str.len().to_numpy(dtype=np.float64)
    word_len = prompts_s.str.split().str.len().to_numpy(dtype=np.float64)
    return np.column_stack([est_in, char_len, word_len])


def _top_k_mask(scores: np.ndarray, k: int) -> np.ndarray:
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


def _parse_judge_json(raw_text: str) -> dict[str, Any]:
    text = raw_text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if not match:
            raise ValueError(f"Judge output is not JSON: {raw_text[:200]!r}")
        obj = json.loads(match.group(0))

    if not isinstance(obj, dict):
        raise ValueError(f"Judge JSON is not an object: {type(obj)}")

    score_a = int(obj["score_a"])
    score_b = int(obj["score_b"])
    if not (1 <= score_a <= 5 and 1 <= score_b <= 5):
        raise ValueError(f"Judge scores out of 1-5 range: {score_a}, {score_b}")

    winner = str(obj["winner"]).strip()
    winner_lower = winner.lower()
    if winner_lower == "a":
        winner_norm = "A"
    elif winner_lower == "b":
        winner_norm = "B"
    elif winner_lower == "tie":
        winner_norm = "tie"
    else:
        raise ValueError(f"Invalid judge winner: {winner!r}")

    reason = str(obj.get("reason", "")).strip()
    return {
        "score_a": score_a,
        "score_b": score_b,
        "winner": winner_norm,
        "reason": reason,
    }


def _retry_delay_s(attempt: int, retry_after_header: str | None = None) -> float:
    if retry_after_header:
        try:
            parsed = float(retry_after_header.strip())
            if parsed > 0:
                return min(30.0, parsed)
        except ValueError:
            pass
    return min(30.0, (2.0**attempt) + random.uniform(0.0, 0.5))


async def _call_openrouter(
    client: httpx.AsyncClient,
    url: str,
    headers: dict[str, str],
    payload: dict[str, Any],
    label: str,
    json_validator: bool = False,
) -> dict[str, Any]:
    last_err: Exception | None = None
    for attempt in range(MAX_RETRIES + 1):
        t0 = time.perf_counter()
        try:
            resp = await client.post(url, headers=headers, json=payload)
            latency_ms = (time.perf_counter() - t0) * 1000.0

            if resp.status_code == 429 or resp.status_code >= 500:
                delay = _retry_delay_s(attempt, resp.headers.get("Retry-After"))
                last_err = RuntimeError(
                    f"[{label}] HTTP {resp.status_code}: {resp.text[:240]}"
                )
                if attempt < MAX_RETRIES:
                    print(
                        f"  Retry {attempt + 1}/{MAX_RETRIES} for {label} "
                        f"after HTTP {resp.status_code} ({delay:.1f}s)...",
                        flush=True,
                    )
                    await asyncio.sleep(delay)
                    continue
                raise last_err

            if resp.is_error:
                raise RuntimeError(
                    f"[{label}] Non-retryable HTTP {resp.status_code}: {resp.text[:300]}"
                )

            data = resp.json()
            choices = data.get("choices") or []
            if not choices:
                raise ValueError(f"[{label}] Missing choices in response.")
            content = (choices[0].get("message") or {}).get("content")
            if not isinstance(content, str) or not content.strip():
                raise ValueError(f"[{label}] Empty or non-string message content.")

            usage = data.get("usage") or {}
            prompt_tokens = int(usage.get("prompt_tokens") or 0)
            completion_tokens = int(usage.get("completion_tokens") or 0)
            if prompt_tokens <= 0 or completion_tokens <= 0:
                raise ValueError(
                    f"[{label}] Missing real token usage: {usage!r}"
                )

            parsed_json = _parse_judge_json(content) if json_validator else None
            return {
                "content": content,
                "parsed_json": parsed_json,
                "model": str(data.get("model") or payload["model"]),
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "latency_ms": latency_ms,
            }
        except (httpx.TimeoutException, httpx.HTTPError, ValueError, KeyError) as exc:
            last_err = exc
            if attempt < MAX_RETRIES:
                delay = _retry_delay_s(attempt)
                print(
                    f"  Retry {attempt + 1}/{MAX_RETRIES} for {label} "
                    f"after {type(exc).__name__}: {str(exc)[:120]} ({delay:.1f}s)...",
                    flush=True,
                )
                await asyncio.sleep(delay)
                continue
            raise RuntimeError(f"[{label}] Failed after {MAX_RETRIES + 1} attempts: {exc}") from exc

    raise RuntimeError(f"[{label}] Failed: {last_err}")


def _load_existing_jsonl(path: Path) -> dict[int, dict[str, Any]]:
    records: dict[int, dict[str, Any]] = {}
    if not path.exists():
        return records
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        rec = json.loads(stripped)
        records[int(rec["test_index"])] = rec
    return records


async def _run_generations(
    sample_rows: list[dict[str, Any]],
    existing: dict[int, dict[str, Any]],
) -> list[dict[str, Any]]:
    settings = get_settings()
    api_key = _validate_api_key(settings.llm_api_key)
    url = f"{settings.llm_api_base_url.rstrip('/')}/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": settings.openrouter_site_url,
        "X-Title": settings.openrouter_app_name,
    }

    pending = [r for r in sample_rows if r["test_index"] not in existing]
    print(
        f"Sample size: {len(sample_rows)} | Already saved: {len(existing)} | "
        f"To generate: {len(pending)} (concurrency={CONCURRENCY})",
        flush=True,
    )
    if not pending:
        return [existing[r["test_index"]] for r in sample_rows]

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    sem = asyncio.Semaphore(CONCURRENCY)
    write_lock = asyncio.Lock()
    completed_count = len(existing)
    total_count = len(sample_rows)
    results_map = dict(existing)

    timeout = httpx.Timeout(90.0, connect=15.0)
    async with httpx.AsyncClient(timeout=timeout) as client:
        with GENERATIONS_JSONL_PATH.open("a", encoding="utf-8") as fout:

            async def process_row(row: dict[str, Any]) -> None:
                nonlocal completed_count
                tidx = int(row["test_index"])
                prompt = str(row["prompt"])
                async with sem:
                    weak_payload = {
                        "model": settings.weak_model,
                        "messages": [{"role": "user", "content": prompt}],
                        "temperature": 0.0,
                        "max_tokens": 512,
                    }
                    strong_payload = {
                        "model": settings.strong_model,
                        "messages": [{"role": "user", "content": prompt}],
                        "temperature": 0.0,
                        "max_tokens": 512,
                    }
                    weak_res = await _call_openrouter(
                        client, url, headers, weak_payload, label=f"idx={tidx}/weak"
                    )
                    strong_res = await _call_openrouter(
                        client, url, headers, strong_payload, label=f"idx={tidx}/strong"
                    )

                    # Deterministic per-prompt coin flip to remove position bias
                    a_is_strong = random.Random(f"{SAMPLE_SEED}:{tidx}").random() < 0.5
                    if a_is_strong:
                        resp_a, resp_b = strong_res["content"], weak_res["content"]
                    else:
                        resp_a, resp_b = weak_res["content"], strong_res["content"]

                    judge_user = (
                        f"User Prompt:\n{prompt}\n\n"
                        f"--- Response A ---\n{resp_a}\n\n"
                        f"--- Response B ---\n{resp_b}\n\n"
                        "Judge both responses and output strictly the requested JSON."
                    )
                    judge_payload = {
                        "model": JUDGE_MODEL,
                        "messages": [
                            {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
                            {"role": "user", "content": judge_user},
                        ],
                        "temperature": 0.0,
                        "max_tokens": 200,
                        "response_format": {"type": "json_object"},
                    }
                    judge_res = await _call_openrouter(
                        client,
                        url,
                        headers,
                        judge_payload,
                        label=f"idx={tidx}/judge",
                        json_validator=True,
                    )

                    parsed = judge_res["parsed_json"]
                    assert parsed is not None
                    if a_is_strong:
                        strong_score = int(parsed["score_a"])
                        weak_score = int(parsed["score_b"])
                        winner_map = {"A": "strong", "B": "weak", "tie": "tie"}
                    else:
                        weak_score = int(parsed["score_a"])
                        strong_score = int(parsed["score_b"])
                        winner_map = {"A": "weak", "B": "strong", "tie": "tie"}
                    judge_winner = winner_map[parsed["winner"]]

                    weak_cost = estimate_cost_usd(
                        settings.weak_model,
                        weak_res["prompt_tokens"],
                        weak_res["completion_tokens"],
                    )
                    strong_cost = estimate_cost_usd(
                        settings.strong_model,
                        strong_res["prompt_tokens"],
                        strong_res["completion_tokens"],
                    )
                    judge_cost = estimate_cost_usd(
                        JUDGE_MODEL,
                        judge_res["prompt_tokens"],
                        judge_res["completion_tokens"],
                    )

                    rec = {
                        "test_index": tidx,
                        "label": int(row["label"]),
                        "avg_complexity": float(row["avg_complexity"]),
                        "est_input_tokens": int(row["est_input_tokens"]),
                        "est_output_tokens": int(row["est_output_tokens"]),
                        "p_hard_int8": float(row["p_hard_int8"]),
                        "p_hard_len": float(row["p_hard_len"]),
                        "prompt": prompt,
                        "weak_model": settings.weak_model,
                        "weak_response": weak_res["content"],
                        "weak_prompt_tokens": weak_res["prompt_tokens"],
                        "weak_completion_tokens": weak_res["completion_tokens"],
                        "weak_latency_ms": round(weak_res["latency_ms"], 3),
                        "weak_cost_usd": round(weak_cost, 8),
                        "strong_model": settings.strong_model,
                        "strong_response": strong_res["content"],
                        "strong_prompt_tokens": strong_res["prompt_tokens"],
                        "strong_completion_tokens": strong_res["completion_tokens"],
                        "strong_latency_ms": round(strong_res["latency_ms"], 3),
                        "strong_cost_usd": round(strong_cost, 8),
                        "judge_model": JUDGE_MODEL,
                        "position_a_is_strong": a_is_strong,
                        "judge_score_a": int(parsed["score_a"]),
                        "judge_score_b": int(parsed["score_b"]),
                        "judge_raw_winner": parsed["winner"],
                        "weak_score": weak_score,
                        "strong_score": strong_score,
                        "judge_winner": judge_winner,
                        "judge_reason": parsed["reason"],
                        "judge_prompt_tokens": judge_res["prompt_tokens"],
                        "judge_completion_tokens": judge_res["completion_tokens"],
                        "judge_latency_ms": round(judge_res["latency_ms"], 3),
                        "judge_cost_usd": round(judge_cost, 8),
                    }

                    async with write_lock:
                        fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        fout.flush()
                        results_map[tidx] = rec
                        completed_count += 1
                        if completed_count % 10 == 0 or completed_count == total_count:
                            print(
                                f"  Progress: {completed_count}/{total_count} prompts judged "
                                f"(last idx={tidx}, winner={judge_winner}, "
                                f"W={weak_score}/S={strong_score})",
                                flush=True,
                            )

            await asyncio.gather(*(process_row(row) for row in pending))

    return [results_map[r["test_index"]] for r in sample_rows]


def _evaluate_policy(
    name: str,
    route_strong: np.ndarray,
    weak_scores: np.ndarray,
    strong_scores: np.ndarray,
    weak_at_parity: np.ndarray,
    weak_costs: np.ndarray,
    strong_costs: np.ndarray,
    threshold: float | None = None,
) -> dict[str, Any]:
    always_strong_cost = float(strong_costs.sum())
    mean_strong_score = float(strong_scores.mean())
    served_scores = np.where(route_strong, strong_scores, weak_scores)
    mean_score = float(served_scores.mean())
    norm_retention_pct = (mean_score / mean_strong_score) * 100.0
    parity_pct = float((route_strong | weak_at_parity).mean()) * 100.0
    total_cost = float(np.where(route_strong, strong_costs, weak_costs).sum())
    cost_reduction_pct = (1.0 - total_cost / always_strong_cost) * 100.0
    strong_k = int(route_strong.sum())
    return {
        "policy": name,
        "threshold": None if threshold is None else round(float(threshold), 4),
        "strong_count": strong_k,
        "strong_rate_pct": round(float(route_strong.mean()) * 100.0, 2),
        "total_cost_usd": round(total_cost, 6),
        "cost_reduction_pct": round(cost_reduction_pct, 4),
        "mean_judge_score": round(mean_score, 4),
        "normalized_judge_retention_pct": round(norm_retention_pct, 4),
        "strong_parity_rate_pct": round(parity_pct, 4),
    }


def _build_real_sweep(
    probs: np.ndarray,
    weak_scores: np.ndarray,
    strong_scores: np.ndarray,
    weak_at_parity: np.ndarray,
    weak_costs: np.ndarray,
    strong_costs: np.ndarray,
) -> list[dict[str, Any]]:
    rows = []
    for tau in np.linspace(0.0, 1.0, 41):
        tau_f = round(float(tau), 4)
        mask = probs >= tau_f
        rows.append(
            _evaluate_policy(
                name=f"tau={tau_f:.3f}",
                route_strong=mask,
                weak_scores=weak_scores,
                strong_scores=strong_scores,
                weak_at_parity=weak_at_parity,
                weak_costs=weak_costs,
                strong_costs=strong_costs,
                threshold=tau_f,
            )
        )
    return rows


def _paired_bootstrap_vs_random_real(
    route_strong: np.ndarray,
    weak_scores: np.ndarray,
    strong_scores: np.ndarray,
    weak_at_parity: np.ndarray,
    rng: np.random.Generator,
    n_boot: int = BOOTSTRAP_SAMPLES,
) -> dict[str, Any]:
    n = len(route_strong)
    q = float(route_strong.mean())
    rg_scores = np.where(route_strong, strong_scores, weak_scores)
    rg_parity = route_strong | weak_at_parity

    score_deltas = np.empty(n_boot, dtype=np.float64)
    parity_deltas = np.empty(n_boot, dtype=np.float64)
    rg_score_means = np.empty(n_boot, dtype=np.float64)
    rnd_score_means = np.empty(n_boot, dtype=np.float64)
    rg_par_means = np.empty(n_boot, dtype=np.float64)
    rnd_par_means = np.empty(n_boot, dtype=np.float64)

    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        rnd_mask = rng.random(n) < q

        rg_s = float(rg_scores[idx].mean())
        rnd_s = float(np.where(rnd_mask, strong_scores[idx], weak_scores[idx]).mean())
        rg_p = float(rg_parity[idx].mean()) * 100.0
        rnd_p = float((rnd_mask | weak_at_parity[idx]).mean()) * 100.0

        rg_score_means[b] = rg_s
        rnd_score_means[b] = rnd_s
        rg_par_means[b] = rg_p
        rnd_par_means[b] = rnd_p
        score_deltas[b] = rg_s - rnd_s
        parity_deltas[b] = rg_p - rnd_p

    s_lo, s_hi = np.percentile(score_deltas, [2.5, 97.5])
    p_lo, p_hi = np.percentile(parity_deltas, [2.5, 97.5])
    return {
        "strong_route_fraction_q": round(q, 6),
        "n_bootstrap": n_boot,
        "mean_judge_score": {
            "rg_mean": round(float(rg_score_means.mean()), 4),
            "random_mean": round(float(rnd_score_means.mean()), 4),
            "mean_delta": round(float(score_deltas.mean()), 4),
            "ci95_low": round(float(s_lo), 4),
            "ci95_high": round(float(s_hi), 4),
            "p_value": round(float(np.mean(score_deltas <= 0.0)), 6),
        },
        "strong_parity_rate_pct": {
            "rg_mean_pct": round(float(rg_par_means.mean()), 4),
            "random_mean_pct": round(float(rnd_par_means.mean()), 4),
            "mean_delta_pp": round(float(parity_deltas.mean()), 4),
            "ci95_low_pp": round(float(p_lo), 4),
            "ci95_high_pp": round(float(p_hi), 4),
            "p_value": round(float(np.mean(parity_deltas <= 0.0)), 6),
        },
    }


def _paired_bootstrap_vs_length_real(
    p_int8: np.ndarray,
    p_len: np.ndarray,
    k: int,
    weak_scores: np.ndarray,
    strong_scores: np.ndarray,
    weak_at_parity: np.ndarray,
    rng: np.random.Generator,
    n_boot: int = BOOTSTRAP_SAMPLES,
) -> dict[str, Any]:
    n = len(p_int8)
    score_deltas = np.empty(n_boot, dtype=np.float64)
    parity_deltas = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        rg_m = _top_k_mask(p_int8[idx], k)
        ln_m = _top_k_mask(p_len[idx], k)
        ws, ss, wp = weak_scores[idx], strong_scores[idx], weak_at_parity[idx]
        score_deltas[b] = float(np.where(rg_m, ss, ws).mean()) - float(
            np.where(ln_m, ss, ws).mean()
        )
        parity_deltas[b] = (
            float((rg_m | wp).mean()) - float((ln_m | wp).mean())
        ) * 100.0

    s_lo, s_hi = np.percentile(score_deltas, [2.5, 97.5])
    p_lo, p_hi = np.percentile(parity_deltas, [2.5, 97.5])
    return {
        "matched_k": k,
        "n_bootstrap": n_boot,
        "mean_judge_score_delta": round(float(score_deltas.mean()), 4),
        "score_ci95_low": round(float(s_lo), 4),
        "score_ci95_high": round(float(s_hi), 4),
        "score_p_value": round(float(np.mean(score_deltas <= 0.0)), 6),
        "strong_parity_delta_pp": round(float(parity_deltas.mean()), 4),
        "parity_ci95_low_pp": round(float(p_lo), 4),
        "parity_ci95_high_pp": round(float(p_hi), 4),
        "parity_p_value": round(float(np.mean(parity_deltas <= 0.0)), 6),
    }


def _plot_real_quality(
    rg_sweep: list[dict[str, Any]],
    len_sweep: list[dict[str, Any]],
    random_curve: list[dict[str, Any]],
    always_strong: dict[str, Any],
    always_weak: dict[str, Any],
    rg_tau_40: dict[str, Any],
    rg_tau_50: dict[str, Any],
    label_breakdown: dict[str, dict[str, Any]],
) -> None:
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(13.8, 5.7), dpi=150, gridspec_kw={"width_ratios": [1.28, 0.92]}
    )

    # Panel 1: Real Cost Reduction (%) vs. Strong-Parity Rate (%)
    ax1.plot(
        [r["cost_reduction_pct"] for r in random_curve],
        [r["strong_parity_rate_pct"] for r in random_curve],
        linestyle=":",
        linewidth=2.0,
        color="#7f7f7f",
        label="Random Router (analytical)",
        zorder=2,
    )
    ax1.plot(
        [r["cost_reduction_pct"] for r in len_sweep],
        [r["strong_parity_rate_pct"] for r in len_sweep],
        linestyle="--",
        marker="s",
        markersize=3.2,
        linewidth=1.8,
        color="#00897b",
        label="Length-Only LogReg",
        zorder=3,
    )
    ax1.plot(
        [r["cost_reduction_pct"] for r in rg_sweep],
        [r["strong_parity_rate_pct"] for r in rg_sweep],
        marker="o",
        markersize=4.3,
        linewidth=2.3,
        color="#1f77b4",
        label="RouteGate INT8 Router",
        zorder=4,
    )
    ax1.scatter(
        [always_strong["cost_reduction_pct"]],
        [always_strong["strong_parity_rate_pct"]],
        marker="*",
        s=200,
        color="#2ca02c",
        edgecolors="black",
        linewidths=0.6,
        label="Always-Strong (70B)",
        zorder=5,
    )
    ax1.scatter(
        [always_weak["cost_reduction_pct"]],
        [always_weak["strong_parity_rate_pct"]],
        marker="D",
        s=85,
        color="#d62728",
        edgecolors="black",
        linewidths=0.6,
        label="Always-Weak (8B)",
        zorder=5,
    )

    for pt, color, txt, offset in (
        (
            rg_tau_40,
            "#ff7f0e",
            f"τ=0.40\nCost saved: {rg_tau_40['cost_reduction_pct']:.1f}%\nParity: {rg_tau_40['strong_parity_rate_pct']:.1f}%",
            (28, 34),
        ),
        (
            rg_tau_50,
            "#9467bd",
            f"τ=0.50\nCost saved: {rg_tau_50['cost_reduction_pct']:.1f}%\nParity: {rg_tau_50['strong_parity_rate_pct']:.1f}%",
            (-118, -56),
        ),
    ):
        ax1.scatter(
            [pt["cost_reduction_pct"]],
            [pt["strong_parity_rate_pct"]],
            s=95,
            color=color,
            edgecolors="black",
            linewidths=0.8,
            zorder=6,
        )
        ax1.annotate(
            txt,
            xy=(pt["cost_reduction_pct"], pt["strong_parity_rate_pct"]),
            xytext=offset,
            textcoords="offset points",
            fontsize=8.2,
            bbox={
                "boxstyle": "round,pad=0.3",
                "fc": "white",
                "ec": color,
                "alpha": 0.95,
            },
            arrowprops={"arrowstyle": "->", "color": color, "lw": 1.2},
            zorder=7,
        )

    min_parity = min(
        always_weak["strong_parity_rate_pct"],
        min(r["strong_parity_rate_pct"] for r in rg_sweep),
        min(r["strong_parity_rate_pct"] for r in len_sweep),
    )
    ax1.set_title(
        "Real Cost Reduction vs. Strong-Parity Rate\n(Live OpenRouter, N=100 Stratified Test Prompts)",
        fontsize=11,
        fontweight="bold",
        pad=10,
    )
    ax1.set_xlabel("Real Cost Reduction vs. Always-Strong (%)", fontsize=10.2)
    ax1.set_ylabel("Strong-Parity Rate (%)", fontsize=10.2)
    ax1.set_xlim(-3, max(98, always_weak["cost_reduction_pct"] + 5))
    ax1.set_ylim(max(0, min_parity - 8), 103.5)
    ax1.grid(True, linestyle=":", alpha=0.6)
    ax1.legend(loc="lower left", frameon=True, fontsize=8.3, framealpha=0.95)

    # Panel 2: Stacked bar chart of judge outcomes on Easy vs. Hard
    groups = ["easy_label_0", "hard_label_1"]
    x_labels = [
        f"Easy (label=0)\nn={label_breakdown['easy_label_0']['count']}\nΔ={label_breakdown['easy_label_0']['mean_score_gap_strong_minus_weak']:+.2f}",
        f"Hard (label=1)\nn={label_breakdown['hard_label_1']['count']}\nΔ={label_breakdown['hard_label_1']['mean_score_gap_strong_minus_weak']:+.2f}",
    ]
    strong_wins = np.array(
        [label_breakdown[g]["strong_win_rate_pct"] for g in groups], dtype=np.float64
    )
    ties = np.array(
        [label_breakdown[g]["tie_rate_pct"] for g in groups], dtype=np.float64
    )
    weak_wins = np.array(
        [label_breakdown[g]["weak_win_rate_pct"] for g in groups], dtype=np.float64
    )

    x = np.arange(len(groups))
    width = 0.56
    ax2.bar(x, strong_wins, width=width, color="#1f77b4", label="70B Wins (Strong)")
    ax2.bar(
        x,
        ties,
        width=width,
        bottom=strong_wins,
        color="#c7c7c7",
        label="Tie",
    )
    ax2.bar(
        x,
        weak_wins,
        width=width,
        bottom=strong_wins + ties,
        color="#ff7f0e",
        label="8B Wins (Weak)",
    )

    for i in range(len(groups)):
        if strong_wins[i] >= 7.0:
            ax2.text(
                x[i],
                strong_wins[i] / 2.0,
                f"{strong_wins[i]:.1f}%",
                ha="center",
                va="center",
                color="white",
                fontweight="bold",
                fontsize=9.2,
            )
        if ties[i] >= 7.0:
            ax2.text(
                x[i],
                strong_wins[i] + ties[i] / 2.0,
                f"{ties[i]:.1f}%",
                ha="center",
                va="center",
                color="#222222",
                fontweight="bold",
                fontsize=9.2,
            )
        if weak_wins[i] >= 7.0:
            ax2.text(
                x[i],
                strong_wins[i] + ties[i] + weak_wins[i] / 2.0,
                f"{weak_wins[i]:.1f}%",
                ha="center",
                va="center",
                color="white",
                fontweight="bold",
                fontsize=9.2,
            )

    ax2.set_title(
        "Blind Judge Win / Tie / Loss Breakdown\n(gpt-4o-mini, Position-Debiased)",
        fontsize=11,
        fontweight="bold",
        pad=10,
    )
    ax2.set_xticks(x)
    ax2.set_xticklabels(x_labels, fontsize=9.2)
    ax2.set_ylabel("Share of Prompts (%)", fontsize=10.2)
    ax2.set_ylim(0, 108)
    ax2.grid(axis="y", linestyle=":", alpha=0.6)
    ax2.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 1.0),
        ncol=3,
        frameon=True,
        fontsize=7.9,
        columnspacing=0.9,
    )

    fig.suptitle(
        "RouteGate Live End-to-End Quality Validation (Llama 3.1 8B vs. Llama 3.3 70B)",
        fontsize=12.8,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(CURVE_PNG_PATH, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    settings = get_settings()
    _validate_api_key(settings.llm_api_key)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_parquet(TRAIN_PARQUET_PATH)
    test_df = pd.read_parquet(TEST_PARQUET_PATH)

    # Deterministic stratified sample of N=100 from data/test.parquet
    splitter = StratifiedShuffleSplit(
        n_splits=1, test_size=SAMPLE_SIZE, random_state=SAMPLE_SEED
    )
    _, sample_pos = next(splitter.split(test_df, test_df["label"]))
    sample_pos = np.sort(sample_pos)
    sample_df = test_df.iloc[sample_pos].copy()
    sample_prompts = sample_df["prompt"].astype(str).tolist()

    print(
        f"Selected stratified sample: N={len(sample_df)} from {len(test_df)} test rows "
        f"(label=1: {int(sample_df['label'].sum())}, label=0: {int((sample_df['label'] == 0).sum())})",
        flush=True,
    )

    # Score with INT8 DifficultyRouter and train-only Length-Only Logistic Regression
    router_int8 = DifficultyRouter(use_int8=True)
    p_hard_int8 = router_int8.predict_proba_batch(sample_prompts)

    x_train_len = _extract_length_features(train_df)
    y_train = train_df["label"].to_numpy(dtype=np.int64)
    x_sample_len = _extract_length_features(sample_df)
    length_pipe = Pipeline(
        [("scaler", StandardScaler()), ("clf", LogisticRegression(random_state=42))]
    )
    length_pipe.fit(x_train_len, y_train)
    p_hard_len = length_pipe.predict_proba(x_sample_len)[:, 1].astype(np.float64)

    sample_rows: list[dict[str, Any]] = []
    for i, orig_idx in enumerate(sample_pos):
        r = sample_df.iloc[i]
        sample_rows.append(
            {
                "test_index": int(orig_idx),
                "label": int(r["label"]),
                "avg_complexity": float(r["avg_complexity"]),
                "est_input_tokens": int(r["est_input_tokens"]),
                "est_output_tokens": int(r["est_output_tokens"]),
                "prompt": str(r["prompt"]),
                "p_hard_int8": float(p_hard_int8[i]),
                "p_hard_len": float(p_hard_len[i]),
            }
        )

    existing = _load_existing_jsonl(GENERATIONS_JSONL_PATH)
    records = asyncio.run(_run_generations(sample_rows, existing))

    # Refresh router/length scores from the deterministic run (same exact sample)
    for rec, row in zip(records, sample_rows):
        rec["p_hard_int8"] = row["p_hard_int8"]
        rec["p_hard_len"] = row["p_hard_len"]

    # Arrays for real output quality & real cost evaluation
    labels = np.array([int(r["label"]) for r in records], dtype=np.int64)
    p_int8 = np.array([float(r["p_hard_int8"]) for r in records], dtype=np.float64)
    p_len = np.array([float(r["p_hard_len"]) for r in records], dtype=np.float64)
    weak_scores = np.array([int(r["weak_score"]) for r in records], dtype=np.float64)
    strong_scores = np.array([int(r["strong_score"]) for r in records], dtype=np.float64)
    winners = np.array([str(r["judge_winner"]) for r in records])
    weak_at_parity = (weak_scores >= strong_scores) & (winners != "strong")

    # Recompute real costs via app.config.estimate_cost_usd on ACTUAL OpenRouter tokens
    weak_costs = np.array(
        [
            estimate_cost_usd(
                settings.weak_model,
                int(r["weak_prompt_tokens"]),
                int(r["weak_completion_tokens"]),
            )
            for r in records
        ],
        dtype=np.float64,
    )
    strong_costs = np.array(
        [
            estimate_cost_usd(
                settings.strong_model,
                int(r["strong_prompt_tokens"]),
                int(r["strong_completion_tokens"]),
            )
            for r in records
        ],
        dtype=np.float64,
    )
    judge_costs = np.array(
        [
            estimate_cost_usd(
                JUDGE_MODEL,
                int(r["judge_prompt_tokens"]),
                int(r["judge_completion_tokens"]),
            )
            for r in records
        ],
        dtype=np.float64,
    )

    weak_lat = np.array([float(r["weak_latency_ms"]) for r in records], dtype=np.float64)
    strong_lat = np.array(
        [float(r["strong_latency_ms"]) for r in records], dtype=np.float64
    )
    judge_lat = np.array(
        [float(r["judge_latency_ms"]) for r in records], dtype=np.float64
    )

    latency_summary = {
        "weak_8b": {
            "p50_ms": round(float(np.percentile(weak_lat, 50)), 2),
            "p95_ms": round(float(np.percentile(weak_lat, 95)), 2),
            "mean_ms": round(float(weak_lat.mean()), 2),
        },
        "strong_70b": {
            "p50_ms": round(float(np.percentile(strong_lat, 50)), 2),
            "p95_ms": round(float(np.percentile(strong_lat, 95)), 2),
            "mean_ms": round(float(strong_lat.mean()), 2),
        },
        "judge_gpt4o_mini": {
            "p50_ms": round(float(np.percentile(judge_lat, 50)), 2),
            "p95_ms": round(float(np.percentile(judge_lat, 95)), 2),
            "mean_ms": round(float(judge_lat.mean()), 2),
        },
    }

    spend_summary = {
        "weak_8b_usd": round(float(weak_costs.sum()), 6),
        "strong_70b_usd": round(float(strong_costs.sum()), 6),
        "judge_gpt4o_mini_usd": round(float(judge_costs.sum()), 6),
        "total_openrouter_spend_usd": round(
            float(weak_costs.sum() + strong_costs.sum() + judge_costs.sum()), 6
        ),
        "avg_weak_prompt_tokens": round(
            float(np.mean([r["weak_prompt_tokens"] for r in records])), 2
        ),
        "avg_weak_completion_tokens": round(
            float(np.mean([r["weak_completion_tokens"] for r in records])), 2
        ),
        "avg_strong_prompt_tokens": round(
            float(np.mean([r["strong_prompt_tokens"] for r in records])), 2
        ),
        "avg_strong_completion_tokens": round(
            float(np.mean([r["strong_completion_tokens"] for r in records])), 2
        ),
    }

    # Diagnostic breakdown: HelpSteer2 labels vs. real judge outcomes
    label_breakdown: dict[str, dict[str, Any]] = {}
    for key, val in (("easy_label_0", 0), ("hard_label_1", 1), ("overall", None)):
        mask = np.ones(len(records), dtype=bool) if val is None else (labels == val)
        cnt = int(mask.sum())
        w_sub = winners[mask]
        gap = strong_scores[mask] - weak_scores[mask]
        label_breakdown[key] = {
            "count": cnt,
            "strong_wins": int((w_sub == "strong").sum()),
            "ties": int((w_sub == "tie").sum()),
            "weak_wins": int((w_sub == "weak").sum()),
            "strong_win_rate_pct": round(float((w_sub == "strong").mean()) * 100.0, 2),
            "tie_rate_pct": round(float((w_sub == "tie").mean()) * 100.0, 2),
            "weak_win_rate_pct": round(float((w_sub == "weak").mean()) * 100.0, 2),
            "mean_weak_score": round(float(weak_scores[mask].mean()), 4),
            "mean_strong_score": round(float(strong_scores[mask].mean()), 4),
            "mean_score_gap_strong_minus_weak": round(float(gap.mean()), 4),
            "weak_at_parity_rate_pct": round(
                float(weak_at_parity[mask].mean()) * 100.0, 2
            ),
        }

    # Sweeps & analytical random baseline
    n = len(records)
    always_strong_cost = float(strong_costs.sum())
    always_weak_cost = float(weak_costs.sum())
    mean_strong_score = float(strong_scores.mean())
    mean_weak_score = float(weak_scores.mean())
    mean_weak_parity = float(weak_at_parity.mean())

    rg_sweep = _build_real_sweep(
        p_int8, weak_scores, strong_scores, weak_at_parity, weak_costs, strong_costs
    )
    len_sweep = _build_real_sweep(
        p_len, weak_scores, strong_scores, weak_at_parity, weak_costs, strong_costs
    )
    random_curve: list[dict[str, Any]] = []
    for q in np.linspace(0.0, 1.0, 41):
        qf = float(q)
        exp_cost = qf * always_strong_cost + (1.0 - qf) * always_weak_cost
        exp_score = qf * mean_strong_score + (1.0 - qf) * mean_weak_score
        random_curve.append(
            {
                "strong_route_fraction_q": round(qf, 4),
                "cost_reduction_pct": round(
                    (1.0 - exp_cost / always_strong_cost) * 100.0, 4
                ),
                "mean_judge_score": round(exp_score, 4),
                "normalized_judge_retention_pct": round(
                    (exp_score / mean_strong_score) * 100.0, 4
                ),
                "strong_parity_rate_pct": round(
                    (qf + (1.0 - qf) * mean_weak_parity) * 100.0, 4
                ),
            }
        )

    # Policy comparison table
    always_strong_pt = _evaluate_policy(
        "Always-Strong (70B)",
        np.ones(n, dtype=bool),
        weak_scores,
        strong_scores,
        weak_at_parity,
        weak_costs,
        strong_costs,
        threshold=0.0,
    )
    always_weak_pt = _evaluate_policy(
        "Always-Weak (8B)",
        np.zeros(n, dtype=bool),
        weak_scores,
        strong_scores,
        weak_at_parity,
        weak_costs,
        strong_costs,
        threshold=1.0,
    )

    policies: list[dict[str, Any]] = [always_strong_pt]
    rg_key_pts: dict[str, dict[str, Any]] = {}
    bootstrap_vs_random: dict[str, dict[str, Any]] = {}
    bootstrap_vs_length: dict[str, dict[str, Any]] = {}

    rng_rand = np.random.default_rng(BOOTSTRAP_SEED)
    rng_len = np.random.default_rng(BOOTSTRAP_SEED)

    for tau in KEY_THRESHOLDS:
        rg_mask = p_int8 >= tau
        k = int(rg_mask.sum())
        q = float(rg_mask.mean())
        op_key = f"tau_{int(round(tau * 100)):03d}"

        rg_pt = _evaluate_policy(
            f"RouteGate INT8 (tau={tau:.2f})",
            rg_mask,
            weak_scores,
            strong_scores,
            weak_at_parity,
            weak_costs,
            strong_costs,
            threshold=tau,
        )
        len_mask = _top_k_mask(p_len, k)
        len_pt = _evaluate_policy(
            f"Length-Only (matched k={k})",
            len_mask,
            weak_scores,
            strong_scores,
            weak_at_parity,
            weak_costs,
            strong_costs,
            threshold=None,
        )
        exp_cost = q * always_strong_cost + (1.0 - q) * always_weak_cost
        exp_score = q * mean_strong_score + (1.0 - q) * mean_weak_score
        rnd_pt = {
            "policy": f"Random (analytical q={q:.2f})",
            "threshold": None,
            "strong_count": k,
            "strong_rate_pct": round(q * 100.0, 2),
            "total_cost_usd": round(exp_cost, 6),
            "cost_reduction_pct": round(
                (1.0 - exp_cost / always_strong_cost) * 100.0, 4
            ),
            "mean_judge_score": round(exp_score, 4),
            "normalized_judge_retention_pct": round(
                (exp_score / mean_strong_score) * 100.0, 4
            ),
            "strong_parity_rate_pct": round(
                (q + (1.0 - q) * mean_weak_parity) * 100.0, 4
            ),
        }

        rg_key_pts[op_key] = rg_pt
        policies.extend([rg_pt, len_pt, rnd_pt])

        bootstrap_vs_random[op_key] = _paired_bootstrap_vs_random_real(
            rg_mask, weak_scores, strong_scores, weak_at_parity, rng_rand
        )
        bootstrap_vs_length[op_key] = _paired_bootstrap_vs_length_real(
            p_int8,
            p_len,
            k,
            weak_scores,
            strong_scores,
            weak_at_parity,
            rng_len,
        )

    policies.append(always_weak_pt)

    # Print summary tables
    print("\n=== OpenRouter API Spend (N=100 Prompts) ===")
    print(f"  weak_8b ({settings.weak_model}):     ${spend_summary['weak_8b_usd']:.6f} (avg {spend_summary['avg_weak_prompt_tokens']:.1f} in / {spend_summary['avg_weak_completion_tokens']:.1f} out)")
    print(f"  strong_70b ({settings.strong_model}): ${spend_summary['strong_70b_usd']:.6f} (avg {spend_summary['avg_strong_prompt_tokens']:.1f} in / {spend_summary['avg_strong_completion_tokens']:.1f} out)")
    print(f"  judge ({JUDGE_MODEL}):               ${spend_summary['judge_gpt4o_mini_usd']:.6f}")
    print(f"  TOTAL OPENROUTER SPEND:              ${spend_summary['total_openrouter_spend_usd']:.6f}")

    print("\n=== Live Observed Upstream Latency (ms) ===")
    for kname, stats in latency_summary.items():
        print(
            f"  {kname:18s}: p50={stats['p50_ms']:7.1f} ms | "
            f"p95={stats['p95_ms']:7.1f} ms | mean={stats['mean_ms']:7.1f} ms"
        )

    print("\n=== HelpSteer2 Label vs. Blind Judge Outcome (openai/gpt-4o-mini) ===")
    print(
        f"{'Slice':14s} | {'N':>3s} | {'70B Win%':>8s} | {'Tie%':>6s} | {'8B Win%':>7s} | "
        f"{'8B Score':>8s} | {'70B Score':>9s} | {'Gap (S-W)':>9s} | {'8B Parity%':>10s}"
    )
    print("-" * 98)
    for kname in ("easy_label_0", "hard_label_1", "overall"):
        b = label_breakdown[kname]
        print(
            f"{kname:14s} | {b['count']:3d} | {b['strong_win_rate_pct']:7.2f}% | "
            f"{b['tie_rate_pct']:5.2f}% | {b['weak_win_rate_pct']:6.2f}% | "
            f"{b['mean_weak_score']:8.3f} | {b['mean_strong_score']:9.3f} | "
            f"{b['mean_score_gap_strong_minus_weak']:+9.3f} | {b['weak_at_parity_rate_pct']:9.2f}%"
        )

    print("\n=== Policy Comparison on Real Outputs & Real Costs (N=100) ===")
    print(
        f"{'Policy':30s} | {'Strong%':>7s} | {'Cost($)':>8s} | {'CostRed%':>8s} | "
        f"{'Score':>6s} | {'NormRet%':>8s} | {'Parity%':>7s}"
    )
    print("-" * 91)
    for p in policies:
        print(
            f"{p['policy']:30s} | {p['strong_rate_pct']:6.1f}% | "
            f"{p['total_cost_usd']:8.5f} | {p['cost_reduction_pct']:7.2f}% | "
            f"{p['mean_judge_score']:6.3f} | {p['normalized_judge_retention_pct']:7.2f}% | "
            f"{p['strong_parity_rate_pct']:6.2f}%"
        )

    print("\n=== Paired Bootstrap 95% CI: RouteGate INT8 vs. Cost-Matched Random (B=1,000) ===")
    for op_key, bres in bootstrap_vs_random.items():
        ms = bres["mean_judge_score"]
        sp = bres["strong_parity_rate_pct"]
        print(
            f"  {op_key} (q={bres['strong_route_fraction_q']:.2f}): "
            f"Score Δ={ms['mean_delta']:+.3f} [{ms['ci95_low']:+.3f}, {ms['ci95_high']:+.3f}] p={ms['p_value']:.4f} | "
            f"Parity Δ={sp['mean_delta_pp']:+.2f} pp [{sp['ci95_low_pp']:+.2f}, {sp['ci95_high_pp']:+.2f}] p={sp['p_value']:.4f}"
        )

    print("\n=== Paired Bootstrap 95% CI: RouteGate INT8 vs. Length-Only (Matched k, B=1,000) ===")
    for op_key, bres in bootstrap_vs_length.items():
        print(
            f"  {op_key} (k={bres['matched_k']}): "
            f"Score Δ={bres['mean_judge_score_delta']:+.3f} [{bres['score_ci95_low']:+.3f}, {bres['score_ci95_high']:+.3f}] p={bres['score_p_value']:.4f} | "
            f"Parity Δ={bres['strong_parity_delta_pp']:+.2f} pp [{bres['parity_ci95_low_pp']:+.2f}, {bres['parity_ci95_high_pp']:+.2f}] p={bres['parity_p_value']:.4f}"
        )

    eval_results = {
        "sample_size": n,
        "sample_seed": SAMPLE_SEED,
        "strong_model": settings.strong_model,
        "weak_model": settings.weak_model,
        "judge_model": JUDGE_MODEL,
        "spend_summary": spend_summary,
        "latency_ms": latency_summary,
        "label_vs_judge_breakdown": label_breakdown,
        "policies": policies,
        "bootstrap_vs_random": bootstrap_vs_random,
        "bootstrap_vs_length": bootstrap_vs_length,
        "sweeps": {
            "routegate_int8": rg_sweep,
            "length_only": len_sweep,
            "random_analytical": random_curve,
        },
    }
    EVAL_JSON_PATH.write_text(json.dumps(eval_results, indent=2), encoding="utf-8")

    _plot_real_quality(
        rg_sweep=rg_sweep,
        len_sweep=len_sweep,
        random_curve=random_curve,
        always_strong=always_strong_pt,
        always_weak=always_weak_pt,
        rg_tau_40=rg_key_pts["tau_040"],
        rg_tau_50=rg_key_pts["tau_050"],
        label_breakdown=label_breakdown,
    )

    print(f"\nSaved generations JSONL to: {GENERATIONS_JSONL_PATH}")
    print(f"Saved evaluation JSON to:   {EVAL_JSON_PATH}")
    print(f"Saved 2-panel plot to:      {CURVE_PNG_PATH}")


if __name__ == "__main__":
    main()
