"""Async OpenRouter (OpenAI-compatible) LLM provider client."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import httpx

from app.config import get_settings
from app.schemas import ChatMessage


class ProviderError(RuntimeError):
    """Raised when an upstream LLM provider call fails or returns an invalid payload."""

    def __init__(self, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code


@dataclass
class ProviderResponse:
    content: str
    model: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    finish_reason: str = "stop"
    latency_ms: float = 0.0


def _estimate_tokens(text: str) -> int:
    return max(1, len(text) // 4)


def _extract_error_detail(response: httpx.Response) -> str:
    try:
        payload = response.json()
    except ValueError:
        snippet = response.text.strip()[:300]
        return snippet or f"HTTP {response.status_code}"

    if isinstance(payload, dict):
        err = payload.get("error")
        if isinstance(err, dict) and err.get("message"):
            return str(err["message"])
        if err:
            return str(err)
        if payload.get("message"):
            return str(payload["message"])
    return f"HTTP {response.status_code}"


class OpenRouterProvider:
    """Async client for OpenRouter's OpenAI-compatible `/chat/completions` endpoint."""

    def __init__(
        self,
        base_url: str | None = None,
        api_key: str | None = None,
        site_url: str | None = None,
        app_name: str | None = None,
        timeout_s: float = 60.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        settings = get_settings()
        raw_base_url = settings.llm_api_base_url if base_url is None else base_url
        self.base_url = raw_base_url.rstrip("/")
        self.api_key = settings.llm_api_key if api_key is None else api_key
        self.site_url = settings.openrouter_site_url if site_url is None else site_url
        self.app_name = settings.openrouter_app_name if app_name is None else app_name
        self._has_custom_transport = transport is not None

        default_headers = {
            "Content-Type": "application/json",
            "HTTP-Referer": self.site_url,
            "X-Title": self.app_name,
        }
        self._client = httpx.AsyncClient(
            timeout=timeout_s,
            transport=transport,
            headers=default_headers,
        )

    @staticmethod
    def _serialize_messages(
        messages: list[ChatMessage] | list[dict[str, str]],
    ) -> list[dict[str, str]]:
        serialized: list[dict[str, str]] = []
        for msg in messages:
            if isinstance(msg, ChatMessage):
                serialized.append({"role": msg.role, "content": msg.content})
            else:
                serialized.append(
                    {"role": str(msg["role"]), "content": str(msg["content"])}
                )
        return serialized

    async def generate(
        self,
        *,
        model: str,
        messages: list[ChatMessage] | list[dict[str, str]],
        temperature: float = 0.7,
        max_tokens: int | None = 512,
    ) -> ProviderResponse:
        if not self.api_key and not self._has_custom_transport:
            raise ProviderError("LLM_API_KEY is not configured.", status_code=500)

        serialized_messages = self._serialize_messages(messages)
        payload: dict[str, Any] = {
            "model": model,
            "messages": serialized_messages,
            "temperature": temperature,
        }
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens

        url = f"{self.base_url}/chat/completions"
        headers = {"Authorization": f"Bearer {self.api_key}"}

        t0 = time.perf_counter()
        try:
            response = await self._client.post(url, json=payload, headers=headers)
        except httpx.TimeoutException as exc:
            raise ProviderError(
                f"Upstream request timed out: {exc}", status_code=504
            ) from exc
        except httpx.HTTPError as exc:
            raise ProviderError(
                f"Upstream HTTP error: {exc}", status_code=502
            ) from exc
        latency_ms = (time.perf_counter() - t0) * 1000.0

        if response.is_error:
            detail = _extract_error_detail(response)
            raise ProviderError(
                f"Upstream error ({response.status_code}): {detail}",
                status_code=response.status_code,
            )

        try:
            data = response.json()
        except ValueError as exc:
            raise ProviderError(
                "Upstream returned malformed JSON.", status_code=502
            ) from exc

        choices = data.get("choices") if isinstance(data, dict) else None
        if not isinstance(choices, list) or not choices:
            raise ProviderError(
                "Upstream response missing choices.", status_code=502
            )

        first_choice = choices[0] if isinstance(choices[0], dict) else {}
        message = first_choice.get("message") if isinstance(first_choice, dict) else None
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, str):
            raise ProviderError(
                "Upstream response missing message content.", status_code=502
            )

        finish_reason = str(first_choice.get("finish_reason") or "stop")
        served_model = str(data.get("model") or model)

        usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
        prompt_tokens = int(usage.get("prompt_tokens") or 0)
        completion_tokens = int(usage.get("completion_tokens") or 0)
        total_tokens = int(usage.get("total_tokens") or 0)

        estimated = False
        if prompt_tokens <= 0:
            joined_prompt = " ".join(m["content"] for m in serialized_messages)
            prompt_tokens = _estimate_tokens(joined_prompt)
            estimated = True
        if completion_tokens <= 0:
            completion_tokens = _estimate_tokens(content)
            estimated = True
        if estimated or total_tokens <= 0:
            total_tokens = prompt_tokens + completion_tokens

        return ProviderResponse(
            content=content,
            model=served_model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            finish_reason=finish_reason,
            latency_ms=latency_ms,
        )

    async def aclose(self) -> None:
        await self._client.aclose()
