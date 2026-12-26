"""OpenAI-compatible request/response schemas and RouteGate operational models."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str = Field(min_length=1)


class ChatCompletionRequest(BaseModel):
    model: str = "auto"
    messages: list[ChatMessage] = Field(min_length=1)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    max_tokens: int | None = Field(default=512, ge=1, le=4096)
    router_threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    cache_threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    bypass_cache: bool = False

    def extract_user_prompt(self) -> str:
        for msg in reversed(self.messages):
            if msg.role == "user":
                return msg.content
        return self.messages[-1].content


class UsageInfo(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


class ChatChoice(BaseModel):
    index: int = 0
    message: ChatMessage
    finish_reason: str = "stop"


class RouteGateMeta(BaseModel):
    cache_hit: bool
    cache_similarity: float
    tier: Literal["cache", "weak", "strong", "direct"]
    p_hard: float | None = None
    router_threshold: float
    proxy_overhead_ms: float
    upstream_latency_ms: float
    estimated_cost_usd: float
    cost_saved_usd: float


class ChatCompletionResponse(BaseModel):
    id: str
    object: Literal["chat.completion"] = "chat.completion"
    created: int
    model: str
    choices: list[ChatChoice]
    usage: UsageInfo
    routegate: RouteGateMeta


class MetricsResponse(BaseModel):
    total_requests: int
    cache_hits: int
    cache_hit_rate: float
    weak_routes: int
    strong_routes: int
    avg_proxy_overhead_ms: float
    avg_upstream_latency_ms: float
    total_cost_usd: float
    total_baseline_cost_usd: float
    total_savings_usd: float
    savings_pct: float


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    cache_entries: int
    router_loaded: bool
    strong_model: str
    weak_model: str
