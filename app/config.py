import logging
from functools import lru_cache

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

logger = logging.getLogger(__name__)

# (input_per_1m, output_per_1m) in USD.
# Source: live OpenRouter API (https://openrouter.ai/api/v1/models), fetched 2026-12-26.
# Note: anthropic/claude-3.5-sonnet is no longer listed in the live catalog on that date;
# its entry uses the documented historical OpenRouter rate ($3.00 / $15.00 per 1M tokens).
MODEL_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "meta-llama/llama-3.3-70b-instruct": (0.59, 0.79),
    "meta-llama/llama-3.1-8b-instruct": (0.02, 0.04),
    "openai/gpt-4o": (2.50, 10.00),
    "openai/gpt-4o-mini": (0.15, 0.60),
    "anthropic/claude-3.5-sonnet": (3.00, 15.00),
}


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    llm_api_base_url: str = "https://openrouter.ai/api/v1"
    llm_api_key: str = ""
    routegate_api_key: str | None = None
    strong_model: str = "meta-llama/llama-3.3-70b-instruct"
    weak_model: str = "meta-llama/llama-3.1-8b-instruct"
    openrouter_site_url: str = "http://localhost:8000"
    openrouter_app_name: str = "RouteGate"

    cache_similarity_threshold: float = 0.20
    cache_candidate_threshold: float = 0.60
    cache_verifier_model: str = "cross-encoder/nli-deberta-v3-xsmall"
    router_threshold: float = 0.50

    chroma_persist_dir: str = "./chroma_db"
    telemetry_db_path: str = "./telemetry.db"
    router_artifact_dir: str = "./artifacts"

    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    router_base_model: str = "distilbert-base-uncased"

    @field_validator("routegate_api_key", mode="before")
    @classmethod
    def _empty_key_to_none(cls, value: str | None) -> str | None:
        if isinstance(value, str) and not value.strip():
            return None
        return value


def estimate_cost_usd(
    model: str,
    input_tokens: int,
    output_tokens: int,
    *,
    strict: bool = False,
) -> float:
    normalized = model.strip().lower()
    if normalized.endswith(":free"):
        return 0.0

    rates = MODEL_PRICING_PER_1M.get(normalized)
    if rates is None:
        if strict:
            raise ValueError(f"Unknown model pricing: {model}")
        logger.warning("Unknown model pricing for %r; returning 0.0 USD.", model)
        return 0.0

    input_rate, output_rate = rates
    return float((input_tokens * input_rate + output_tokens * output_rate) / 1_000_000)


@lru_cache
def get_settings() -> Settings:
    return Settings()
