"""FastAPI OpenAI-compatible proxy for RouteGate (semantic cache + difficulty router)."""

from __future__ import annotations

import time
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Response
from fastapi.concurrency import run_in_threadpool

from app.cache import SemanticCache
from app.config import estimate_cost_usd, get_settings
from app.providers import OpenRouterProvider, ProviderError
from app.router import DifficultyRouter
from app.schemas import (
    ChatChoice,
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatMessage,
    HealthResponse,
    MetricsResponse,
    RouteGateMeta,
    UsageInfo,
)
from app.telemetry import TelemetryLogger


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    app.state.settings = settings
    app.state.cache = SemanticCache()
    app.state.router = DifficultyRouter()
    app.state.provider = OpenRouterProvider()
    app.state.telemetry = TelemetryLogger()
    try:
        yield
    finally:
        await app.state.provider.aclose()
        app.state.telemetry.close()


app = FastAPI(title="RouteGate", lifespan=lifespan)


@app.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    settings = app.state.settings
    router_loaded = getattr(app.state, "router", None) is not None
    cache = getattr(app.state, "cache", None)
    cache_ok = False
    cache_entries = 0
    if cache is not None:
        try:
            cache_entries = await run_in_threadpool(cache.count)
            cache_ok = True
        except Exception:
            cache_ok = False

    status = "ok" if (router_loaded and cache_ok) else "degraded"
    return HealthResponse(
        status=status,
        cache_entries=cache_entries,
        router_loaded=router_loaded,
        strong_model=settings.strong_model,
        weak_model=settings.weak_model,
    )


@app.get("/metrics", response_model=MetricsResponse)
async def metrics() -> MetricsResponse:
    return app.state.telemetry.get_metrics()


@app.post("/v1/chat/completions", response_model=ChatCompletionResponse)
async def chat_completions(
    request: ChatCompletionRequest,
    response: Response,
) -> ChatCompletionResponse:
    settings = app.state.settings
    cache: SemanticCache = app.state.cache
    router: DifficultyRouter = app.state.router
    provider: OpenRouterProvider = app.state.provider
    telemetry: TelemetryLogger = app.state.telemetry

    prompt = request.extract_user_prompt()
    active_router_threshold = (
        settings.router_threshold
        if request.router_threshold is None
        else request.router_threshold
    )

    cache_latency_ms = 0.0
    cache_similarity = 0.0

    # Layer 1: Semantic Cache
    if not request.bypass_cache:
        cache_res = await run_in_threadpool(
            cache.lookup, prompt, request.cache_threshold
        )
        cache_latency_ms = cache_res.latency_ms
        cache_similarity = cache_res.similarity

        if cache_res.hit:
            proxy_overhead_ms = cache_res.latency_ms
            upstream_latency_ms = 0.0
            served_model = cache_res.original_model or settings.weak_model
            cached_text = cache_res.response or ""

            est_in = max(1, len(prompt) // 4)
            est_out = max(1, len(cached_text) // 4)
            baseline_cost = estimate_cost_usd(settings.strong_model, est_in, est_out)
            actual_cost = 0.0
            cost_saved = baseline_cost

            telemetry.log_request(
                prompt=prompt,
                cache_hit=True,
                cache_similarity=cache_res.similarity,
                tier="cache",
                routed_model=served_model,
                p_hard=None,
                proxy_overhead_ms=proxy_overhead_ms,
                upstream_latency_ms=upstream_latency_ms,
                input_tokens=0,
                output_tokens=0,
                estimated_cost_usd=actual_cost,
                baseline_cost_usd=baseline_cost,
            )

            response.headers["X-RouteGate-Tier"] = "cache"
            response.headers["X-RouteGate-Cache-Hit"] = "true"
            response.headers["X-RouteGate-Model"] = served_model
            response.headers["X-RouteGate-Overhead-Ms"] = f"{proxy_overhead_ms:.2f}"

            return ChatCompletionResponse(
                id=f"chatcmpl-{uuid.uuid4().hex[:12]}",
                created=int(time.time()),
                model=served_model,
                choices=[
                    ChatChoice(
                        index=0,
                        message=ChatMessage(role="assistant", content=cached_text),
                        finish_reason="stop",
                    )
                ],
                usage=UsageInfo(prompt_tokens=0, completion_tokens=0, total_tokens=0),
                routegate=RouteGateMeta(
                    cache_hit=True,
                    cache_similarity=cache_res.similarity,
                    tier="cache",
                    p_hard=None,
                    router_threshold=active_router_threshold,
                    proxy_overhead_ms=proxy_overhead_ms,
                    upstream_latency_ms=upstream_latency_ms,
                    estimated_cost_usd=actual_cost,
                    cost_saved_usd=cost_saved,
                ),
            )

    # Layer 2: Calibrated Difficulty Router + OpenRouter Upstream
    route_dec = await run_in_threadpool(
        router.route, prompt, request.router_threshold
    )
    proxy_overhead_ms = cache_latency_ms + route_dec.latency_ms

    try:
        prov_res = await provider.generate(
            model=route_dec.target_model,
            messages=request.messages,
            temperature=request.temperature,
            max_tokens=request.max_tokens,
        )
    except ProviderError as exc:
        raise HTTPException(
            status_code=exc.status_code or 502,
            detail=exc.message,
        ) from exc

    actual_cost = estimate_cost_usd(
        route_dec.target_model, prov_res.prompt_tokens, prov_res.completion_tokens
    )
    baseline_cost = estimate_cost_usd(
        settings.strong_model, prov_res.prompt_tokens, prov_res.completion_tokens
    )
    cost_saved = max(0.0, baseline_cost - actual_cost)

    if not request.bypass_cache:
        await run_in_threadpool(
            cache.store,
            prompt,
            prov_res.content,
            route_dec.target_model,
            prov_res.prompt_tokens,
            prov_res.completion_tokens,
        )

    telemetry.log_request(
        prompt=prompt,
        cache_hit=False,
        cache_similarity=cache_similarity,
        tier=route_dec.tier,
        routed_model=route_dec.target_model,
        p_hard=route_dec.p_hard,
        proxy_overhead_ms=proxy_overhead_ms,
        upstream_latency_ms=prov_res.latency_ms,
        input_tokens=prov_res.prompt_tokens,
        output_tokens=prov_res.completion_tokens,
        estimated_cost_usd=actual_cost,
        baseline_cost_usd=baseline_cost,
    )

    response.headers["X-RouteGate-Tier"] = route_dec.tier
    response.headers["X-RouteGate-Cache-Hit"] = "false"
    response.headers["X-RouteGate-Model"] = route_dec.target_model
    response.headers["X-RouteGate-Overhead-Ms"] = f"{proxy_overhead_ms:.2f}"

    return ChatCompletionResponse(
        id=f"chatcmpl-{uuid.uuid4().hex[:12]}",
        created=int(time.time()),
        model=route_dec.target_model,
        choices=[
            ChatChoice(
                index=0,
                message=ChatMessage(role="assistant", content=prov_res.content),
                finish_reason=prov_res.finish_reason,
            )
        ],
        usage=UsageInfo(
            prompt_tokens=prov_res.prompt_tokens,
            completion_tokens=prov_res.completion_tokens,
            total_tokens=prov_res.total_tokens,
        ),
        routegate=RouteGateMeta(
            cache_hit=False,
            cache_similarity=cache_similarity,
            tier=route_dec.tier,
            p_hard=route_dec.p_hard,
            router_threshold=route_dec.threshold,
            proxy_overhead_ms=proxy_overhead_ms,
            upstream_latency_ms=prov_res.latency_ms,
            estimated_cost_usd=actual_cost,
            cost_saved_usd=cost_saved,
        ),
    )
