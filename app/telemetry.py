"""Thread-safe SQLite telemetry logger and cost/savings metrics aggregator."""

from __future__ import annotations

import hashlib
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path

from app.config import get_settings
from app.schemas import MetricsResponse

_CREATE_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS request_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    prompt_hash TEXT NOT NULL,
    cache_hit INTEGER NOT NULL,
    cache_similarity REAL NOT NULL,
    tier TEXT NOT NULL,
    routed_model TEXT NOT NULL,
    p_hard REAL,
    proxy_overhead_ms REAL NOT NULL,
    upstream_latency_ms REAL NOT NULL,
    input_tokens INTEGER NOT NULL,
    output_tokens INTEGER NOT NULL,
    estimated_cost_usd REAL NOT NULL,
    baseline_cost_usd REAL NOT NULL
);
"""

_INSERT_LOG_SQL = """
INSERT INTO request_logs (
    created_at,
    prompt_hash,
    cache_hit,
    cache_similarity,
    tier,
    routed_model,
    p_hard,
    proxy_overhead_ms,
    upstream_latency_ms,
    input_tokens,
    output_tokens,
    estimated_cost_usd,
    baseline_cost_usd
) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
"""

_AGGREGATE_METRICS_SQL = """
SELECT
    COUNT(*),
    COALESCE(SUM(CASE WHEN cache_hit = 1 THEN 1 ELSE 0 END), 0),
    COALESCE(SUM(CASE WHEN tier = 'weak' THEN 1 ELSE 0 END), 0),
    COALESCE(SUM(CASE WHEN tier = 'strong' THEN 1 ELSE 0 END), 0),
    COALESCE(AVG(proxy_overhead_ms), 0.0),
    COALESCE(AVG(upstream_latency_ms), 0.0),
    COALESCE(SUM(estimated_cost_usd), 0.0),
    COALESCE(SUM(baseline_cost_usd), 0.0)
FROM request_logs;
"""


class TelemetryLogger:
    """Stores privacy-preserving per-request routing telemetry in SQLite."""

    def __init__(self, db_path: Path | str | None = None) -> None:
        settings = get_settings()
        raw_path = settings.telemetry_db_path if db_path is None else str(db_path)
        self.is_memory = raw_path == ":memory:"
        self.db_path = raw_path

        if not self.is_memory:
            path_obj = Path(raw_path)
            path_obj.parent.mkdir(parents=True, exist_ok=True)
            self.db_path = str(path_obj)

        self._lock = threading.Lock()
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)

        with self._lock:
            if not self.is_memory:
                self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute(_CREATE_TABLE_SQL)
            self._conn.commit()

    @staticmethod
    def _hash_prompt(prompt: str) -> str:
        return hashlib.sha256(prompt.encode("utf-8")).hexdigest()

    def log_request(
        self,
        *,
        prompt: str,
        cache_hit: bool,
        cache_similarity: float,
        tier: str,
        routed_model: str,
        p_hard: float | None,
        proxy_overhead_ms: float,
        upstream_latency_ms: float,
        input_tokens: int,
        output_tokens: int,
        estimated_cost_usd: float,
        baseline_cost_usd: float,
    ) -> int:
        created_at = datetime.now(timezone.utc).isoformat()
        prompt_hash = self._hash_prompt(prompt)

        with self._lock:
            cursor = self._conn.execute(
                _INSERT_LOG_SQL,
                (
                    created_at,
                    prompt_hash,
                    int(bool(cache_hit)),
                    float(cache_similarity),
                    tier,
                    routed_model,
                    None if p_hard is None else float(p_hard),
                    float(proxy_overhead_ms),
                    float(upstream_latency_ms),
                    int(input_tokens),
                    int(output_tokens),
                    float(estimated_cost_usd),
                    float(baseline_cost_usd),
                ),
            )
            self._conn.commit()
            return int(cursor.lastrowid)

    def get_metrics(self) -> MetricsResponse:
        with self._lock:
            row = self._conn.execute(_AGGREGATE_METRICS_SQL).fetchone()

        total_requests = int(row[0]) if row else 0
        if total_requests == 0:
            return MetricsResponse(
                total_requests=0,
                cache_hits=0,
                cache_hit_rate=0.0,
                weak_routes=0,
                strong_routes=0,
                avg_proxy_overhead_ms=0.0,
                avg_upstream_latency_ms=0.0,
                total_cost_usd=0.0,
                total_baseline_cost_usd=0.0,
                total_savings_usd=0.0,
                savings_pct=0.0,
            )

        cache_hits = int(row[1])
        weak_routes = int(row[2])
        strong_routes = int(row[3])
        avg_proxy_overhead_ms = float(row[4])
        avg_upstream_latency_ms = float(row[5])
        total_cost_usd = float(row[6])
        total_baseline_cost_usd = float(row[7])

        cache_hit_rate = cache_hits / total_requests
        total_savings_usd = max(0.0, total_baseline_cost_usd - total_cost_usd)
        savings_pct = (
            (total_savings_usd / total_baseline_cost_usd) * 100.0
            if total_baseline_cost_usd > 0.0
            else 0.0
        )

        return MetricsResponse(
            total_requests=total_requests,
            cache_hits=cache_hits,
            cache_hit_rate=cache_hit_rate,
            weak_routes=weak_routes,
            strong_routes=strong_routes,
            avg_proxy_overhead_ms=avg_proxy_overhead_ms,
            avg_upstream_latency_ms=avg_upstream_latency_ms,
            total_cost_usd=total_cost_usd,
            total_baseline_cost_usd=total_baseline_cost_usd,
            total_savings_usd=total_savings_usd,
            savings_pct=savings_pct,
        )

    def clear(self) -> None:
        with self._lock:
            self._conn.execute("DELETE FROM request_logs;")
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()
