"""Two-stage ChromaDB semantic cache with optional Cross-Encoder equivalence verifier."""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass
from pathlib import Path

import chromadb
import numpy as np
from sentence_transformers import CrossEncoder, SentenceTransformer

from app.config import get_settings


@dataclass
class CacheResult:
    hit: bool
    similarity: float
    response: str | None = None
    matched_prompt: str | None = None
    original_model: str | None = None
    latency_ms: float = 0.0


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=-1, keepdims=True)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -50.0, 50.0)))


class SemanticCache:
    """Two-stage semantic cache: ChromaDB cosine recall + optional Cross-Encoder verifier."""

    def __init__(
        self,
        persist_dir: Path | str | None = None,
        collection_name: str = "routegate_cache",
        embedding_model: str | None = None,
        default_threshold: float | None = None,
        ephemeral: bool = False,
        use_verifier: bool = True,
        verifier_model: str | None = None,
        candidate_threshold: float | None = None,
    ) -> None:
        settings = get_settings()
        self.persist_dir = Path(
            settings.chroma_persist_dir if persist_dir is None else persist_dir
        )
        self.collection_name = collection_name
        self.embedding_model = (
            settings.embedding_model if embedding_model is None else embedding_model
        )
        self.default_threshold = (
            settings.cache_similarity_threshold
            if default_threshold is None
            else float(default_threshold)
        )
        self.ephemeral = ephemeral
        self.use_verifier = use_verifier
        self.verifier_model = (
            settings.cache_verifier_model if verifier_model is None else verifier_model
        )
        self.candidate_threshold = (
            settings.cache_candidate_threshold
            if candidate_threshold is None
            else float(candidate_threshold)
        )

        self.encoder = SentenceTransformer(self.embedding_model, device="cpu")
        self.verifier: CrossEncoder | None = None
        self._entailment_idx: int | None = None

        if self.use_verifier:
            self.verifier = CrossEncoder(self.verifier_model, device="cpu")
            id2label = getattr(self.verifier.model.config, "id2label", {}) or {}
            for idx, label in id2label.items():
                if "entail" in str(label).lower():
                    self._entailment_idx = int(idx)
                    break

        if self.ephemeral:
            self.client = chromadb.EphemeralClient()
        else:
            self.persist_dir.mkdir(parents=True, exist_ok=True)
            self.client = chromadb.PersistentClient(path=str(self.persist_dir))

        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    @staticmethod
    def _normalize_prompt(prompt: str) -> str:
        return " ".join(prompt.split())

    @classmethod
    def _prompt_id(cls, prompt: str, scope: str = "default") -> str:
        normalized = cls._normalize_prompt(prompt)
        return hashlib.sha256(f"{scope}::{normalized}".encode("utf-8")).hexdigest()

    def embed(self, text: str) -> list[float]:
        normalized = self._normalize_prompt(text)
        vector = self.encoder.encode(normalized, normalize_embeddings=True)
        return [float(x) for x in vector.tolist()]

    def verify_equivalence_batch(
        self, cached_prompts: list[str], query_prompt: str
    ) -> list[float]:
        """Score mutual equivalence in [0.0, 1.0] for multiple candidates in one batch."""
        if self.verifier is None:
            raise RuntimeError("Verifier is not loaded (use_verifier=False).")
        if not cached_prompts:
            return []

        norm_query = self._normalize_prompt(query_prompt)

        if self._entailment_idx is not None:
            # Bidirectional NLI entailment: 2 * K pairs in one Cross-Encoder call.
            pairs: list[tuple[str, str]] = []
            for cached_prompt in cached_prompts:
                norm_cached = self._normalize_prompt(cached_prompt)
                pairs.append((norm_cached, norm_query))
                pairs.append((norm_query, norm_cached))

            logits = np.asarray(
                self.verifier.predict(pairs, apply_softmax=False),
                dtype=np.float64,
            )
            probs = _softmax(logits)
            scores: list[float] = []
            for idx in range(len(cached_prompts)):
                score = min(
                    float(probs[2 * idx, self._entailment_idx]),
                    float(probs[2 * idx + 1, self._entailment_idx]),
                )
                scores.append(max(0.0, min(1.0, score)))
            return scores

        pairs = [
            (self._normalize_prompt(cached_prompt), norm_query)
            for cached_prompt in cached_prompts
        ]
        raw = np.asarray(
            self.verifier.predict(pairs, apply_softmax=False),
            dtype=np.float64,
        )
        scores = []
        if raw.ndim == 2 and raw.shape[1] > 1:
            probs = _softmax(raw)
            for idx in range(len(cached_prompts)):
                scores.append(max(0.0, min(1.0, float(probs[idx, -1]))))
        else:
            vals = raw.reshape(-1)
            for val in vals:
                fval = float(val)
                score = fval if (0.0 <= fval <= 1.0) else float(_sigmoid(np.array(fval)))
                scores.append(max(0.0, min(1.0, score)))
        return scores

    def verify_equivalence(self, cached_prompt: str, query_prompt: str) -> float:
        """Score mutual equivalence in [0.0, 1.0] using the Stage-2 Cross-Encoder."""
        return self.verify_equivalence_batch([cached_prompt], query_prompt)[0]

    def lookup(
        self,
        prompt: str,
        threshold: float | None = None,
        scope: str = "default",
        top_k: int = 3,
    ) -> CacheResult:
        t0 = time.perf_counter()
        active_threshold = (
            self.default_threshold if threshold is None else float(threshold)
        )

        total_count = self.count()
        if total_count == 0:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return CacheResult(hit=False, similarity=0.0, latency_ms=elapsed_ms)

        n_results = min(max(1, int(top_k)), total_count)
        normalized_query = self._normalize_prompt(prompt)
        query_embedding = self.embed(normalized_query)
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results,
            where={"scope": scope},
            include=["metadatas", "documents", "distances"],
        )

        distances = (results.get("distances") or [[]])[0]
        documents = (results.get("documents") or [[]])[0]
        metadatas = (results.get("metadatas") or [[]])[0]
        if not distances:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return CacheResult(hit=False, similarity=0.0, latency_ms=elapsed_ms)

        candidates: list[tuple[float, str | None, dict]] = []
        for idx, dist in enumerate(distances):
            doc = documents[idx] if idx < len(documents) else None
            meta = (metadatas[idx] if idx < len(metadatas) else None) or {}
            stage1_sim = max(0.0, min(1.0, 1.0 - float(dist)))
            candidates.append((stage1_sim, doc, meta))

        best_stage1_sim, best_stage1_doc, best_stage1_meta = candidates[0]

        # Stage-1 only mode (baseline / legacy behavior)
        if not self.use_verifier:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            if best_stage1_sim >= active_threshold:
                return CacheResult(
                    hit=True,
                    similarity=best_stage1_sim,
                    response=best_stage1_meta["response"],
                    matched_prompt=best_stage1_doc,
                    original_model=best_stage1_meta.get("model"),
                    latency_ms=elapsed_ms,
                )
            return CacheResult(
                hit=False,
                similarity=best_stage1_sim,
                matched_prompt=best_stage1_doc,
                latency_ms=elapsed_ms,
            )

        # Two-stage mode: collect all qualifying Stage-1 candidates up to top_k
        qualifying = [
            (sim, doc, meta)
            for sim, doc, meta in candidates
            if doc is not None and sim >= self.candidate_threshold
        ]
        if not qualifying:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return CacheResult(
                hit=False,
                similarity=best_stage1_sim,
                matched_prompt=best_stage1_doc,
                latency_ms=elapsed_ms,
            )

        verify_scores = self.verify_equivalence_batch(
            [doc for _, doc, _ in qualifying], normalized_query
        )
        best_idx = 0
        best_verify_score = verify_scores[0]
        for idx in range(1, len(verify_scores)):
            if verify_scores[idx] > best_verify_score:
                best_verify_score = verify_scores[idx]
                best_idx = idx

        _, best_doc, best_meta = qualifying[best_idx]
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        if best_verify_score >= active_threshold:
            return CacheResult(
                hit=True,
                similarity=best_verify_score,
                response=best_meta["response"],
                matched_prompt=best_doc,
                original_model=best_meta.get("model"),
                latency_ms=elapsed_ms,
            )

        return CacheResult(
            hit=False,
            similarity=best_verify_score,
            matched_prompt=best_doc,
            latency_ms=elapsed_ms,
        )

    def store(
        self,
        prompt: str,
        response: str,
        model: str,
        input_tokens: int = 0,
        output_tokens: int = 0,
        scope: str = "default",
    ) -> None:
        normalized = self._normalize_prompt(prompt)
        doc_id = self._prompt_id(normalized, scope=scope)
        embedding = self.embed(normalized)
        self.collection.upsert(
            ids=[doc_id],
            embeddings=[embedding],
            documents=[normalized],
            metadatas=[
                {
                    "scope": scope,
                    "response": response,
                    "model": model,
                    "input_tokens": int(input_tokens),
                    "output_tokens": int(output_tokens),
                }
            ],
        )

    def count(self) -> int:
        return int(self.collection.count())

    def clear(self) -> None:
        self.client.delete_collection(name=self.collection_name)
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )
