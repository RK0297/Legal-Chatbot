"""FastAPI OpenAI-compatible proxy for RouteGate (semantic cache + difficulty router)."""

from __future__ import annotations

import hashlib
import json
import logging
import secrets
import time
import uuid
from contextlib import asynccontextmanager

from fastapi import BackgroundTasks, Depends, FastAPI, HTTPException, Request, Response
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

logger = logging.getLogger(__name__)


def _extract_prompt_index(messages: list[ChatMessage]) -> int:
    for idx in range(len(messages) - 1, -1, -1):
        if messages[idx].role == "user":
            return idx
    return len(messages) - 1


def _compute_cache_scope(request: ChatCompletionRequest) -> str:
    target_idx = _extract_prompt_index(request.messages)
    context_messages = [
        {"role": msg.role, "content": msg.content}
        for idx, msg in enumerate(request.messages)
        if idx != target_idx
    ]
    payload = {
        "model": request.model.strip().lower(),
        "temperature": round(request.temperature, 2),
        "context": context_messages,
    }
    canonical = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def verify_api_key(request: Request) -> None:
    settings = getattr(request.app.state, "settings", None) or get_settings()
    expected_key = settings.routegate_api_key
    if not expected_key:
        return

    candidates: list[str] = []
    x_api_key = request.headers.get("X-API-Key")
    if x_api_key:
        candidates.append(x_api_key.strip())

    auth_header = request.headers.get("Authorization")
    if auth_header:
        parts = auth_header.split(None, 1)
        if len(parts) == 2 and parts[0].lower() == "bearer":
            candidates.append(parts[1].strip())

    expected_bytes = expected_key.encode("utf-8")
    if any(
        secrets.compare_digest(candidate.encode("utf-8"), expected_bytes)
        for candidate in candidates
    ):
        return

    raise HTTPException(
        status_code=401,
        detail="Invalid or missing API key.",
        headers={"WWW-Authenticate": "Bearer"},
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    app.state.settings = settings
    app.state.cache = SemanticCache()
    try:
        app.state.router = DifficultyRouter()
    except FileNotFoundError as exc:
        logger.warning(
            "DifficultyRouter artifacts not found; starting in degraded fail-open mode: %s",
            exc,
        )
        app.state.router = None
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


@app.get(
    "/metrics",
    response_model=MetricsResponse,
    dependencies=[Depends(verify_api_key)],
)
async def metrics() -> MetricsResponse:
    return await run_in_threadpool(app.state.telemetry.get_metrics)


@app.post(
    "/v1/chat/completions",
    response_model=ChatCompletionResponse,
    dependencies=[Depends(verify_api_key)],
)
async def chat_completions(
    request: ChatCompletionRequest,
    response: Response,
    background_tasks: BackgroundTasks,
) -> ChatCompletionResponse:
    settings = app.state.settings
    cache: SemanticCache = app.state.cache
    router: DifficultyRouter | None = getattr(app.state, "router", None)
    provider: OpenRouterProvider = app.state.provider
    telemetry: TelemetryLogger = app.state.telemetry

    prompt = request.extract_user_prompt()
    scope_key = _compute_cache_scope(request)
    is_auto = request.model.strip().lower() == "auto"
    active_router_threshold = (
        settings.router_threshold
        if request.router_threshold is None
        else request.router_threshold
    )

    cache_latency_ms = 0.0
    cache_similarity = 0.0

    # Layer 1: Scoped Top-K Semantic Cache
    if not request.bypass_cache:
        cache_res = await run_in_threadpool(
            cache.lookup,
            prompt,
            request.cache_threshold,
            scope_key,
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

            await run_in_threadpool(
                telemetry.log_request,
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

    # Layer 2: Explicit Pass-Through, Fail-Open, or Calibrated Difficulty Router
    fallback_header: str | None = None
    p_hard: float | None = None
    route_threshold = active_router_threshold
    route_latency_ms = 0.0

    if not is_auto:
        tier = "direct"
        target_model = request.model
    elif router is None:
        logger.warning(
            "DifficultyRouter unavailable; failing open to strong model %s.",
            settings.strong_model,
        )
        tier = "strong"
        target_model = settings.strong_model
        fallback_header = "router-unavailable"
    else:
        route_dec = await run_in_threadpool(
            router.route, prompt, request.router_threshold
        )
        tier = route_dec.tier
        target_model = route_dec.target_model
        p_hard = route_dec.p_hard
        route_threshold = route_dec.threshold
        route_latency_ms = route_dec.latency_ms

    proxy_overhead_ms = cache_latency_ms + route_latency_ms

    try:
        prov_res = await provider.generate(
            model=target_model,
            messages=request.messages,
            temperature=request.temperature,
            max_tokens=request.max_tokens,
        )
    except ProviderError as exc:
        if (
            is_auto
            and target_model == settings.strong_model
            and exc.status_code == 429
        ):
            logger.warning(
                "Upstream 429 on strong model %s; retrying once with weak model %s.",
                target_model,
                settings.weak_model,
            )
            target_model = settings.weak_model
            tier = "weak"
            fallback_header = "rate-limit-weak"
            try:
                prov_res = await provider.generate(
                    model=target_model,
                    messages=request.messages,
                    temperature=request.temperature,
                    max_tokens=request.max_tokens,
                )
            except ProviderError as retry_exc:
                raise HTTPException(
                    status_code=retry_exc.status_code or 502,
                    detail=retry_exc.message,
                ) from retry_exc
        else:
            raise HTTPException(
                status_code=exc.status_code or 502,
                detail=exc.message,
            ) from exc

    actual_cost = estimate_cost_usd(
        target_model, prov_res.prompt_tokens, prov_res.completion_tokens
    )
    baseline_cost = estimate_cost_usd(
        settings.strong_model, prov_res.prompt_tokens, prov_res.completion_tokens
    )
    cost_saved = max(0.0, baseline_cost - actual_cost)

    if not request.bypass_cache:
        background_tasks.add_task(
            cache.store,
            prompt=prompt,
            response=prov_res.content,
            model=target_model,
            input_tokens=prov_res.prompt_tokens,
            output_tokens=prov_res.completion_tokens,
            scope=scope_key,
        )

    await run_in_threadpool(
        telemetry.log_request,
        prompt=prompt,
        cache_hit=False,
        cache_similarity=cache_similarity,
        tier=tier,
        routed_model=target_model,
        p_hard=p_hard,
        proxy_overhead_ms=proxy_overhead_ms,
        upstream_latency_ms=prov_res.latency_ms,
        input_tokens=prov_res.prompt_tokens,
        output_tokens=prov_res.completion_tokens,
        estimated_cost_usd=actual_cost,
        baseline_cost_usd=baseline_cost,
    )

    response.headers["X-RouteGate-Tier"] = tier
    response.headers["X-RouteGate-Cache-Hit"] = "false"
    response.headers["X-RouteGate-Model"] = target_model
    response.headers["X-RouteGate-Overhead-Ms"] = f"{proxy_overhead_ms:.2f}"
    if fallback_header is not None:
        response.headers["X-RouteGate-Fallback"] = fallback_header

    return ChatCompletionResponse(
        id=f"chatcmpl-{uuid.uuid4().hex[:12]}",
        created=int(time.time()),
        model=target_model,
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
            tier=tier,
            p_hard=p_hard,
            router_threshold=route_threshold,
            proxy_overhead_ms=proxy_overhead_ms,
            upstream_latency_ms=prov_res.latency_ms,
            estimated_cost_usd=actual_cost,
            cost_saved_usd=cost_saved,
        ),
    )
