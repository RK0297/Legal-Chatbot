from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict

MODEL_PRICING_PER_1M: dict[str, dict[str, float]] = {
    "meta-llama/llama-3.3-70b-instruct": {"input": 0.40, "output": 0.40},
    "meta-llama/llama-3.1-8b-instruct": {"input": 0.05, "output": 0.05},
    "meta-llama/llama-3.2-3b-instruct": {"input": 0.02, "output": 0.02},
    "gpt-4o": {"input": 2.50, "output": 10.00},
    "gpt-4o-mini": {"input": 0.15, "output": 0.60},
}

DEFAULT_FALLBACK_MODEL = "meta-llama/llama-3.1-8b-instruct"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    llm_api_base_url: str = "https://openrouter.ai/api/v1"
    llm_api_key: str = ""
    strong_model: str = "meta-llama/llama-3.3-70b-instruct"
    weak_model: str = "meta-llama/llama-3.1-8b-instruct"
    openrouter_site_url: str = "http://localhost:8000"
    openrouter_app_name: str = "RouteGate"

    cache_similarity_threshold: float = 0.10
    cache_candidate_threshold: float = 0.60
    cache_verifier_model: str = "cross-encoder/nli-deberta-v3-xsmall"
    router_threshold: float = 0.50

    chroma_persist_dir: str = "./chroma_db"
    telemetry_db_path: str = "./telemetry.db"
    router_artifact_dir: str = "./artifacts"

    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    router_base_model: str = "distilbert-base-uncased"


def estimate_cost_usd(model: str, input_tokens: int, output_tokens: int) -> float:
    normalized = model.strip().removesuffix(":free")
    rates = MODEL_PRICING_PER_1M.get(
        normalized, MODEL_PRICING_PER_1M[DEFAULT_FALLBACK_MODEL]
    )
    return float(
        (input_tokens * rates["input"] + output_tokens * rates["output"]) / 1_000_000
    )


@lru_cache
def get_settings() -> Settings:
    return Settings()
