"""Calibrated DistilBERT difficulty router with optional CPU dynamic INT8 quantization."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from app.config import get_settings


@dataclass
class RouteDecision:
    tier: Literal["strong", "weak"]
    target_model: str
    p_hard: float
    raw_logit: float
    threshold: float
    latency_ms: float


class DifficultyRouter:
    """Routes prompts to strong or weak LLM tiers using calibrated difficulty scores."""

    def __init__(
        self,
        artifact_dir: Path | str | None = None,
        default_threshold: float | None = None,
        use_int8: bool = True,
    ) -> None:
        settings = get_settings()
        self.artifact_dir = Path(
            settings.router_artifact_dir if artifact_dir is None else artifact_dir
        )
        self.default_threshold = (
            settings.router_threshold
            if default_threshold is None
            else float(default_threshold)
        )
        self.strong_model = settings.strong_model
        self.weak_model = settings.weak_model
        self.use_int8 = use_int8

        model_dir = self.artifact_dir / "router_model"
        calibration_path = self.artifact_dir / "calibration.json"
        if not model_dir.exists() or not calibration_path.exists():
            raise FileNotFoundError(
                f"Router artifacts missing in '{self.artifact_dir}'. "
                "Run `python ml/train_router.py` first to generate "
                "`router_model/` and `calibration.json`."
            )

        calibration = json.loads(calibration_path.read_text(encoding="utf-8"))
        self.temperature = max(1e-6, float(calibration.get("temperature", 1.0)))
        self.max_length = int(calibration.get("max_length", 256))
        self.is_smoke_test = bool(calibration.get("is_smoke_test", False))

        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        model = AutoModelForSequenceClassification.from_pretrained(model_dir)
        model.to("cpu").eval()

        if self.use_int8:
            model = torch.ao.quantization.quantize_dynamic(
                model, {torch.nn.Linear}, dtype=torch.qint8
            )
            model.eval()

        self.model = model

    def predict_proba(self, prompt: str) -> tuple[float, float]:
        encoded = self.tokenizer(
            prompt,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        with torch.inference_mode():
            logit = self.model(**encoded).logits.squeeze(-1).squeeze(0)
            raw_logit = float(logit.item())
            p_hard = float(torch.sigmoid(logit / self.temperature).item())
        return p_hard, raw_logit

    def predict_proba_batch(
        self,
        prompts: list[str],
        batch_size: int = 32,
    ) -> np.ndarray:
        if not prompts:
            return np.empty(0, dtype=np.float64)

        all_probs: list[np.ndarray] = []
        with torch.inference_mode():
            for start in range(0, len(prompts), batch_size):
                chunk = prompts[start : start + batch_size]
                encoded = self.tokenizer(
                    chunk,
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                )
                logits = self.model(**encoded).logits.squeeze(-1)
                if logits.ndim == 0:
                    logits = logits.unsqueeze(0)
                probs = torch.sigmoid(logits / self.temperature)
                all_probs.append(probs.cpu().numpy().astype(np.float64))

        return np.concatenate(all_probs, axis=0)

    def route(self, prompt: str, threshold: float | None = None) -> RouteDecision:
        t0 = time.perf_counter()
        active_threshold = (
            self.default_threshold if threshold is None else float(threshold)
        )
        p_hard, raw_logit = self.predict_proba(prompt)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        if p_hard >= active_threshold:
            tier: Literal["strong", "weak"] = "strong"
            target_model = self.strong_model
        else:
            tier = "weak"
            target_model = self.weak_model

        return RouteDecision(
            tier=tier,
            target_model=target_model,
            p_hard=p_hard,
            raw_logit=raw_logit,
            threshold=active_threshold,
            latency_ms=elapsed_ms,
        )
