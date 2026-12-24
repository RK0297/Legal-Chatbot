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
    def _prompt_id(cls, prompt: str) -> str:
        normalized = cls._normalize_prompt(prompt)
        return hashlib.sha256(normalized.encode("utf-8")).hexdigest()

    def embed(self, text: str) -> list[float]:
        normalized = self._normalize_prompt(text)
        vector = self.encoder.encode(normalized, normalize_embeddings=True)
        return [float(x) for x in vector.tolist()]

    def verify_equivalence(self, cached_prompt: str, query_prompt: str) -> float:
        """Score mutual equivalence in [0.0, 1.0] using the Stage-2 Cross-Encoder."""
        if self.verifier is None:
            raise RuntimeError("Verifier is not loaded (use_verifier=False).")

        norm_cached = self._normalize_prompt(cached_prompt)
        norm_query = self._normalize_prompt(query_prompt)

        if self._entailment_idx is not None:
            # Bidirectional NLI entailment: min(P_entail(A -> B), P_entail(B -> A))
            logits = np.asarray(
                self.verifier.predict(
                    [(norm_cached, norm_query), (norm_query, norm_cached)],
                    apply_softmax=False,
                ),
                dtype=np.float64,
            )
            probs = _softmax(logits)
            score = min(
                float(probs[0, self._entailment_idx]),
                float(probs[1, self._entailment_idx]),
            )
            return max(0.0, min(1.0, score))

        raw = np.asarray(
            self.verifier.predict([(norm_cached, norm_query)], apply_softmax=False),
            dtype=np.float64,
        )
        if raw.ndim == 2 and raw.shape[1] > 1:
            score = float(_softmax(raw)[0, -1])
        else:
            val = float(raw.reshape(-1)[0])
            score = val if (0.0 <= val <= 1.0) else float(_sigmoid(np.array(val)))
        return max(0.0, min(1.0, score))

    def lookup(self, prompt: str, threshold: float | None = None) -> CacheResult:
        t0 = time.perf_counter()
        active_threshold = (
            self.default_threshold if threshold is None else float(threshold)
        )

        if self.count() == 0:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return CacheResult(hit=False, similarity=0.0, latency_ms=elapsed_ms)

        normalized_query = self._normalize_prompt(prompt)
        query_embedding = self.embed(normalized_query)
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=1,
            include=["metadatas", "documents", "distances"],
        )

        distances = results.get("distances") or [[]]
        documents = results.get("documents") or [[]]
        metadatas = results.get("metadatas") or [[]]
        if not distances[0]:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return CacheResult(hit=False, similarity=0.0, latency_ms=elapsed_ms)

        distance = float(distances[0][0])
        doc = documents[0][0] if documents[0] else None
        meta = metadatas[0][0] if metadatas[0] else {}
        stage1_sim = max(0.0, min(1.0, 1.0 - distance))

        # Stage-1 only mode (baseline / legacy behavior)
        if not self.use_verifier:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            if stage1_sim >= active_threshold:
                return CacheResult(
                    hit=True,
                    similarity=stage1_sim,
                    response=meta["response"],
                    matched_prompt=doc,
                    original_model=meta.get("model"),
                    latency_ms=elapsed_ms,
                )
            return CacheResult(
                hit=False,
                similarity=stage1_sim,
                matched_prompt=doc,
                latency_ms=elapsed_ms,
            )

        # Two-stage mode: short-circuit low-recall candidates before Cross-Encoder
        if doc is None or stage1_sim < self.candidate_threshold:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return CacheResult(
                hit=False,
                similarity=stage1_sim,
                matched_prompt=doc,
                latency_ms=elapsed_ms,
            )

        verify_score = self.verify_equivalence(doc, normalized_query)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        if verify_score >= active_threshold:
            return CacheResult(
                hit=True,
                similarity=verify_score,
                response=meta["response"],
                matched_prompt=doc,
                original_model=meta.get("model"),
                latency_ms=elapsed_ms,
            )

        return CacheResult(
            hit=False,
            similarity=verify_score,
            matched_prompt=doc,
            latency_ms=elapsed_ms,
        )

    def store(
        self,
        prompt: str,
        response: str,
        model: str,
        input_tokens: int = 0,
        output_tokens: int = 0,
    ) -> None:
        normalized = self._normalize_prompt(prompt)
        doc_id = self._prompt_id(normalized)
        embedding = self.embed(normalized)
        self.collection.upsert(
            ids=[doc_id],
            embeddings=[embedding],
            documents=[normalized],
            metadatas=[
                {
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
