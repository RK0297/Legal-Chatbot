"""Train, calibrate, and INT8-benchmark a DistilBERT LLM difficulty router.

Outputs:
    <output-dir>/router_model/       Best FP32 checkpoint & tokenizer
    <output-dir>/calibration.json    Validation metrics, temperature & INT8 benchmark
"""

from __future__ import annotations

import argparse
import io
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    PreTrainedTokenizerBase,
    get_linear_schedule_with_warmup,
)

LOG_T_MIN = math.log(0.2)
LOG_T_MAX = math.log(10.0)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train RouteGate binary router.")
    parser.add_argument("--data-dir", type=str, default="data")
    parser.add_argument("--output-dir", type=str, default="artifacts")
    parser.add_argument("--model-name", type=str, default="distilbert-base-uncased")
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Override to 64 train / 32 val rows, 1 epoch, batch_size=16, max_length=128.",
    )
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class PromptDataset(Dataset):
    """Tokenized prompt dataset for binary sequence classification."""

    def __init__(
        self,
        prompts: list[str],
        labels: list[float],
        tokenizer: PreTrainedTokenizerBase,
        max_length: int,
    ) -> None:
        encoded = tokenizer(
            prompts,
            truncation=True,
            max_length=max_length,
            padding=False,
        )
        self.input_ids: list[list[int]] = encoded["input_ids"]
        self.attention_mask: list[list[int]] = encoded["attention_mask"]
        self.labels: list[float] = labels

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return {
            "input_ids": self.input_ids[idx],
            "attention_mask": self.attention_mask[idx],
            "labels": self.labels[idx],
        }


def compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> float:
    """Compute Expected Calibration Error across equally spaced bins in [0, 1]."""
    probs = np.asarray(probs, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.float64)
    if len(probs) == 0:
        return 0.0

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(probs)
    for i in range(n_bins):
        low, high = bin_edges[i], bin_edges[i + 1]
        if i == 0:
            mask = (probs >= low) & (probs <= high)
        else:
            mask = (probs > low) & (probs <= high)
        count = int(mask.sum())
        if count == 0:
            continue
        avg_conf = float(probs[mask].mean())
        avg_acc = float(labels[mask].mean())
        ece += (count / n) * abs(avg_acc - avg_conf)
    return float(ece)


@torch.no_grad()
def evaluate(
    model: torch.nn.Module,
    loader: DataLoader,
    criterion: torch.nn.Module,
    device: torch.device,
    use_amp: bool,
) -> tuple[float, float, float, np.ndarray, np.ndarray]:
    """Run validation and return loss, AUROC, accuracy, logits, and labels."""
    model.eval()
    total_loss = 0.0
    total_samples = 0
    all_logits: list[np.ndarray] = []
    all_labels: list[np.ndarray] = []

    for batch in loader:
        input_ids = batch["input_ids"].to(device, non_blocking=device.type == "cuda")
        attention_mask = batch["attention_mask"].to(
            device, non_blocking=device.type == "cuda"
        )
        labels = batch["labels"].to(
            device, dtype=torch.float32, non_blocking=device.type == "cuda"
        )

        with torch.amp.autocast("cuda", enabled=use_amp):
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            logits = outputs.logits.squeeze(-1)
            loss = criterion(logits, labels)

        bs = labels.size(0)
        total_loss += float(loss.item()) * bs
        total_samples += bs
        all_logits.append(logits.detach().float().cpu().numpy())
        all_labels.append(labels.detach().float().cpu().numpy())

    logits_np = np.concatenate(all_logits, axis=0)
    labels_np = np.concatenate(all_labels, axis=0)
    probs_np = 1.0 / (1.0 + np.exp(-np.clip(logits_np, -50.0, 50.0)))
    preds_np = (probs_np >= 0.5).astype(np.int64)

    val_loss = total_loss / max(1, total_samples)
    if len(np.unique(labels_np)) < 2:
        val_auroc = float("nan")
    else:
        val_auroc = float(roc_auc_score(labels_np, probs_np))
    val_acc = float(accuracy_score(labels_np.astype(np.int64), preds_np))
    return val_loss, val_auroc, val_acc, logits_np, labels_np


def fit_temperature(logits: np.ndarray, labels: np.ndarray) -> float:
    """Fit scalar temperature T = exp(log_T) via LBFGS minimizing BCE loss."""
    logits_t = torch.tensor(logits, dtype=torch.float32)
    labels_t = torch.tensor(labels, dtype=torch.float32)
    criterion = torch.nn.BCEWithLogitsLoss()

    log_t = torch.nn.Parameter(torch.zeros(1, dtype=torch.float32))
    optimizer = torch.optim.LBFGS(
        [log_t],
        lr=0.1,
        max_iter=100,
        line_search_fn="strong_wolfe",
    )

    def closure() -> torch.Tensor:
        optimizer.zero_grad()
        temperature = torch.exp(log_t.clamp(LOG_T_MIN, LOG_T_MAX))
        loss = criterion(logits_t / temperature, labels_t)
        loss.backward()
        return loss

    optimizer.step(closure)
    fitted_t = float(torch.exp(log_t.clamp(LOG_T_MIN, LOG_T_MAX)).item())
    return fitted_t


def state_dict_size_mb(model: torch.nn.Module) -> float:
    buffer = io.BytesIO()
    torch.save(model.state_dict(), buffer)
    return float(buffer.tell() / (1024 * 1024))


@torch.no_grad()
def benchmark_cpu_model(
    model: torch.nn.Module,
    samples: list[dict[str, torch.Tensor]],
    temperature: float,
    warmup_runs: int = 5,
) -> tuple[float, np.ndarray]:
    """Benchmark batch-size-1 CPU latency and return calibrated probabilities."""
    model.eval()
    for i in range(warmup_runs):
        inp = samples[i % len(samples)]
        _ = model(input_ids=inp["input_ids"], attention_mask=inp["attention_mask"])

    probs: list[float] = []
    start = time.perf_counter()
    for inp in samples:
        logits = model(
            input_ids=inp["input_ids"],
            attention_mask=inp["attention_mask"],
        ).logits.squeeze(-1)
        prob = torch.sigmoid(logits / temperature).item()
        probs.append(float(prob))
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    ms_per_prompt = elapsed_ms / max(1, len(samples))
    return float(ms_per_prompt), np.asarray(probs, dtype=np.float64)


def main() -> None:
    args = parse_args()

    if args.smoke_test:
        batch_size = 16
        epochs = 1
        max_length = 128
        train_limit = 64
        val_limit = 32
    else:
        batch_size = args.batch_size
        epochs = args.epochs
        max_length = args.max_length
        train_limit = None
        val_limit = None

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"

    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)
    model_dir = output_dir / "router_model"

    print(
        f"Config: model={args.model_name}, device={device}, amp={use_amp}, "
        f"epochs={epochs}, batch_size={batch_size}, max_length={max_length}, "
        f"lr={args.lr}, smoke_test={args.smoke_test}"
    )

    train_df = pd.read_parquet(data_dir / "train.parquet")
    val_df = pd.read_parquet(data_dir / "val.parquet")
    if train_limit is not None:
        train_df = train_df.head(train_limit).reset_index(drop=True)
    if val_limit is not None:
        val_df = val_df.head(val_limit).reset_index(drop=True)

    print(f"Loaded train={len(train_df):,} rows, val={len(val_df):,} rows")

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    collate_fn = DataCollatorWithPadding(tokenizer)

    train_ds = PromptDataset(
        prompts=train_df["prompt"].astype(str).tolist(),
        labels=train_df["label"].astype(float).tolist(),
        tokenizer=tokenizer,
        max_length=max_length,
    )
    val_ds = PromptDataset(
        prompts=val_df["prompt"].astype(str).tolist(),
        labels=val_df["label"].astype(float).tolist(),
        tokenizer=tokenizer,
        max_length=max_length,
    )

    pin_memory = device.type == "cuda"
    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        generator=generator,
        num_workers=0,
        pin_memory=pin_memory,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=0,
        pin_memory=pin_memory,
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name,
        num_labels=1,
    )
    if hasattr(model, "use_kernels"):
        model.use_kernels = False
    model.to(device)

    criterion = torch.nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    total_steps = max(1, len(train_loader) * epochs)
    warmup_steps = int(0.10 * total_steps)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp) if use_amp else None

    best_val_auroc = -1.0
    best_val_acc = 0.0
    best_state_dict: dict[str, torch.Tensor] | None = None

    num_batches = len(train_loader)
    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        seen = 0
        epoch_start = time.perf_counter()
        print(
            f"Starting Epoch {epoch}/{epochs} ({num_batches} batches)...",
            flush=True,
        )

        for step, batch in enumerate(train_loader, start=1):
            input_ids = batch["input_ids"].to(device, non_blocking=pin_memory)
            attention_mask = batch["attention_mask"].to(
                device, non_blocking=pin_memory
            )
            labels = batch["labels"].to(
                device, dtype=torch.float32, non_blocking=pin_memory
            )

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                outputs = model(input_ids=input_ids, attention_mask=attention_mask)
                logits = outputs.logits.squeeze(-1)
                loss = criterion(logits, labels)

            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

            scheduler.step()
            bs = labels.size(0)
            running_loss += float(loss.item()) * bs
            seen += bs

            if step % 50 == 0 or step == num_batches:
                avg_loss = running_loss / max(1, seen)
                elapsed = time.perf_counter() - epoch_start
                print(
                    f"Epoch {epoch}/{epochs} | step {step}/{num_batches} | "
                    f"avg_loss={avg_loss:.4f} | elapsed={elapsed:.1f}s",
                    flush=True,
                )

        train_loss = running_loss / max(1, seen)
        val_loss, val_auroc, val_acc, _, _ = evaluate(
            model=model,
            loader=val_loader,
            criterion=criterion,
            device=device,
            use_amp=use_amp,
        )
        print(
            f"Epoch {epoch}/{epochs} | train_loss={train_loss:.4f} | "
            f"val_loss={val_loss:.4f} | val_auroc={val_auroc:.4f} | val_acc={val_acc:.4f}",
            flush=True,
        )

        auroc_for_select = val_auroc if not np.isnan(val_auroc) else -1.0
        if best_state_dict is None or auroc_for_select > best_val_auroc:
            best_val_auroc = auroc_for_select
            best_val_acc = val_acc
            best_state_dict = {
                k: v.detach().cpu().clone() for k, v in model.state_dict().items()
            }

    assert best_state_dict is not None
    model.load_state_dict(best_state_dict)
    model.to(device)

    # Post-hoc temperature scaling on validation logits from best checkpoint
    _, final_val_auroc, final_val_acc, val_logits, val_labels = evaluate(
        model=model,
        loader=val_loader,
        criterion=criterion,
        device=device,
        use_amp=use_amp,
    )
    probs_before = 1.0 / (1.0 + np.exp(-np.clip(val_logits, -50.0, 50.0)))
    val_ece_before = compute_ece(probs_before, val_labels, n_bins=10)

    temperature = fit_temperature(val_logits, val_labels)
    scaled_logits = val_logits / temperature
    probs_after = 1.0 / (1.0 + np.exp(-np.clip(scaled_logits, -50.0, 50.0)))
    val_ece_after = compute_ece(probs_after, val_labels, n_bins=10)

    print(
        f"Calibration | T={temperature:.4f} | "
        f"ECE before={val_ece_before:.4f} | ECE after={val_ece_after:.4f}"
    )

    # CPU dynamic INT8 quantization benchmark (32 val prompts, batch size 1)
    model_cpu = model.to("cpu").eval()
    bench_prompts = val_df["prompt"].astype(str).tolist()[:32]
    bench_samples = [
        tokenizer(
            prompt,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        for prompt in bench_prompts
    ]

    fp32_size_mb = state_dict_size_mb(model_cpu)
    fp32_ms, fp32_probs = benchmark_cpu_model(
        model_cpu, bench_samples, temperature=temperature, warmup_runs=5
    )

    model_int8 = torch.ao.quantization.quantize_dynamic(
        model_cpu, {torch.nn.Linear}, dtype=torch.qint8
    )
    int8_size_mb = state_dict_size_mb(model_int8)
    int8_ms, int8_probs = benchmark_cpu_model(
        model_int8, bench_samples, temperature=temperature, warmup_runs=5
    )
    int8_mean_prob_diff = float(np.mean(np.abs(fp32_probs - int8_probs)))

    print(
        f"CPU Benchmark ({len(bench_samples)} prompts, bs=1) | "
        f"FP32: {fp32_size_mb:.2f} MB, {fp32_ms:.2f} ms/prompt | "
        f"INT8: {int8_size_mb:.2f} MB, {int8_ms:.2f} ms/prompt | "
        f"mean |Δp|={int8_mean_prob_diff:.6f}"
    )

    # Save best FP32 model, tokenizer, and calibration metadata
    output_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)
    model_cpu.save_pretrained(model_dir)
    tokenizer.save_pretrained(model_dir)

    calibration = {
        "base_model": args.model_name,
        "max_length": max_length,
        "temperature": round(temperature, 6),
        "best_val_auroc": None if np.isnan(final_val_auroc) else round(final_val_auroc, 6),
        "best_val_acc": round(final_val_acc, 6),
        "val_ece_before": round(val_ece_before, 6),
        "val_ece_after": round(val_ece_after, 6),
        "fp32_size_mb": round(fp32_size_mb, 4),
        "int8_size_mb": round(int8_size_mb, 4),
        "fp32_ms_per_prompt": round(fp32_ms, 4),
        "int8_ms_per_prompt": round(int8_ms, 4),
        "int8_mean_prob_diff": round(int8_mean_prob_diff, 6),
        "is_smoke_test": bool(args.smoke_test),
    }
    calibration_path = output_dir / "calibration.json"
    calibration_path.write_text(json.dumps(calibration, indent=2), encoding="utf-8")

    print(f"Saved model & tokenizer to {model_dir}", flush=True)
    print(f"Saved calibration metadata to {calibration_path}", flush=True)
    best_auroc_str = "nan" if np.isnan(final_val_auroc) else f"{final_val_auroc:.4f}"
    print(f"Training complete. Best val_auroc={best_auroc_str}", flush=True)


if __name__ == "__main__":
    main()
