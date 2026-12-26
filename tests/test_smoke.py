"""Fast clean-clone smoke tests for RouteGate.

Runs with zero model weights, zero parquet files, zero OpenRouter API calls,
and zero writes to ./chroma_db or ./telemetry.db.
"""

from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass
from unittest.mock import patch

import httpx
import pytest
from fastapi.testclient import TestClient

import app.main as main_mod
from app.cache import CacheResult
from app.config import Settings, estimate_cost_usd
from app.providers import OpenRouterProvider
from app.telemetry import TelemetryLogger


class _FakeCache:
    """In-memory stub replacing SemanticCache (no embeddings, no disk I/O)."""

    def __init__(self) -> None:
        self._store: dict[tuple[str, str], tuple[str, str]] = {}

    def count(self) -> int:
        return len(self._store)

    def lookup(
        self,
        prompt: str,
        threshold: float | None = None,
        scope: str = "default",
        top_k: int = 3,
    ) -> CacheResult:
        entry = self._store.get((scope, prompt))
        if entry is not None:
            resp_text, model = entry
            return CacheResult(
                hit=True,
                similarity=1.0,
                response=resp_text,
                matched_prompt=prompt,
                original_model=model,
                latency_ms=0.5,
            )
        return CacheResult(hit=False, similarity=0.0, latency_ms=0.5)

    def store(
        self,
        prompt: str,
        response: str,
        model: str,
        input_tokens: int = 0,
        output_tokens: int = 0,
        scope: str = "default",
    ) -> None:
        self._store[(scope, prompt)] = (response, model)


@dataclass
class _FakeRouteDecision:
    tier: str
    target_model: str
    p_hard: float
    raw_logit: float
    threshold: float
    latency_ms: float


class _FakeStrongRouter:
    def __init__(self, strong_model: str) -> None:
        self._strong_model = strong_model

    def route(self, prompt: str, threshold: float | None = None) -> _FakeRouteDecision:
        return _FakeRouteDecision(
            tier="strong",
            target_model=self._strong_model,
            p_hard=0.91,
            raw_logit=2.3,
            threshold=0.50 if threshold is None else threshold,
            latency_ms=1.0,
        )


def _mock_chat_response(model: str, content: str) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "id": "mock-cmpl-1",
            "model": model,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": content},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": 16,
                "completion_tokens": 12,
                "total_tokens": 28,
            },
        },
    )


def _build_client(
    settings: Settings,
    router_factory,
    transport_handler,
):
    return (
        patch.object(main_mod, "get_settings", return_value=settings),
        patch.object(main_mod, "SemanticCache", side_effect=_FakeCache),
        patch.object(main_mod, "DifficultyRouter", side_effect=router_factory),
        patch.object(
            main_mod,
            "OpenRouterProvider",
            side_effect=lambda: OpenRouterProvider(
                api_key="mock-key",
                transport=httpx.MockTransport(transport_handler),
            ),
        ),
        patch.object(
            main_mod,
            "TelemetryLogger",
            side_effect=lambda: TelemetryLogger(db_path=":memory:"),
        ),
    )


def test_estimate_cost_usd_split_free_and_unknown(caplog: pytest.LogCaptureFixture) -> None:
    strong = "meta-llama/llama-3.3-70b-instruct"
    weak = "meta-llama/llama-3.1-8b-instruct"

    strong_in = estimate_cost_usd(strong, 1_000_000, 0)
    strong_out = estimate_cost_usd(strong, 0, 1_000_000)
    weak_in = estimate_cost_usd(weak, 1_000_000, 0)
    weak_out = estimate_cost_usd(weak, 0, 1_000_000)

    assert math.isclose(strong_in, 0.59)
    assert math.isclose(strong_out, 0.79)
    assert strong_in != strong_out
    assert math.isclose(weak_in, 0.02)
    assert math.isclose(weak_out, 0.04)
    assert weak_in != weak_out

    assert estimate_cost_usd(f"{strong}:free", 1_000_000, 1_000_000) == 0.0

    with caplog.at_level(logging.WARNING, logger="app.config"):
        unknown_cost = estimate_cost_usd("unknown/fake-model", 100_000, 100_000)
    assert unknown_cost == 0.0
    assert any("unknown/fake-model" in rec.message for rec in caplog.records)

    with pytest.raises(ValueError, match="Unknown model pricing: unknown/fake-model"):
        estimate_cost_usd("unknown/fake-model", 100_000, 100_000, strict=True)


def test_clean_clone_degraded_boot_and_fail_open() -> None:
    settings = Settings(routegate_api_key=None)
    seen_models: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen_models.append(body["model"])
        return _mock_chat_response(body["model"], "fail-open reply")

    def missing_router():
        raise FileNotFoundError("router_model missing")

    patches = _build_client(settings, missing_router, handler)
    with patches[0], patches[1], patches[2], patches[3], patches[4]:
        with TestClient(main_mod.app) as client:
            health = client.get("/health")
            assert health.status_code == 200
            hdata = health.json()
            assert hdata["status"] == "degraded"
            assert hdata["router_loaded"] is False

            resp = client.post(
                "/v1/chat/completions",
                json={
                    "model": "auto",
                    "messages": [{"role": "user", "content": "hello world"}],
                },
            )
            assert resp.status_code == 200
            data = resp.json()
            assert seen_models == [settings.strong_model]
            assert data["routegate"]["tier"] == "strong"
            assert data["routegate"]["p_hard"] is None
            assert resp.headers.get("X-RouteGate-Fallback") == "router-unavailable"


def test_explicit_model_passthrough() -> None:
    settings = Settings(routegate_api_key=None)
    seen_models: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen_models.append(body["model"])
        return _mock_chat_response(body["model"], "direct reply")

    def missing_router():
        raise FileNotFoundError("router not needed for direct model")

    patches = _build_client(settings, missing_router, handler)
    with patches[0], patches[1], patches[2], patches[3], patches[4]:
        with TestClient(main_mod.app) as client:
            resp = client.post(
                "/v1/chat/completions",
                json={
                    "model": "openai/gpt-4o-mini",
                    "messages": [{"role": "user", "content": "direct request"}],
                },
            )
            assert resp.status_code == 200
            data = resp.json()
            assert seen_models == ["openai/gpt-4o-mini"]
            assert data["routegate"]["tier"] == "direct"
            assert data["routegate"]["p_hard"] is None
            assert resp.headers.get("X-RouteGate-Tier") == "direct"
            assert "X-RouteGate-Fallback" not in resp.headers


def test_optional_api_key_auth() -> None:
    settings = Settings(routegate_api_key="secret123")

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        return _mock_chat_response(body["model"], "authed reply")

    def missing_router():
        raise FileNotFoundError("no weights")

    patches = _build_client(settings, missing_router, handler)
    with patches[0], patches[1], patches[2], patches[3], patches[4]:
        with TestClient(main_mod.app) as client:
            assert client.get("/health").status_code == 200
            assert client.get("/metrics").status_code == 401
            assert (
                client.post(
                    "/v1/chat/completions",
                    json={
                        "model": "auto",
                        "messages": [{"role": "user", "content": "unauth"}],
                    },
                ).status_code
                == 401
            )
            assert (
                client.post(
                    "/v1/chat/completions",
                    headers={"X-API-Key": "secret123"},
                    json={
                        "model": "auto",
                        "messages": [{"role": "user", "content": "x-api-key"}],
                    },
                ).status_code
                == 200
            )
            assert (
                client.post(
                    "/v1/chat/completions",
                    headers={"Authorization": "Bearer secret123"},
                    json={
                        "model": "auto",
                        "messages": [{"role": "user", "content": "bearer"}],
                    },
                ).status_code
                == 200
            )
            assert (
                client.get(
                    "/metrics",
                    headers={"Authorization": "Bearer secret123"},
                ).status_code
                == 200
            )


def test_429_rate_limit_fallback_to_weak_model() -> None:
    settings = Settings(routegate_api_key=None)
    called_models: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        called_models.append(body["model"])
        if body["model"] == settings.strong_model:
            return httpx.Response(429, json={"error": {"message": "Rate limited"}})
        return _mock_chat_response(body["model"], "weak fallback reply")

    patches = _build_client(
        settings,
        lambda: _FakeStrongRouter(settings.strong_model),
        handler,
    )
    with patches[0], patches[1], patches[2], patches[3], patches[4]:
        with TestClient(main_mod.app) as client:
            resp = client.post(
                "/v1/chat/completions",
                json={
                    "model": "auto",
                    "messages": [{"role": "user", "content": "trigger 429"}],
                },
            )
            assert resp.status_code == 200
            data = resp.json()
            assert called_models == [settings.strong_model, settings.weak_model]
            assert data["model"] == settings.weak_model
            assert data["routegate"]["tier"] == "weak"
            assert resp.headers.get("X-RouteGate-Tier") == "weak"
            assert resp.headers.get("X-RouteGate-Fallback") == "rate-limit-weak"
