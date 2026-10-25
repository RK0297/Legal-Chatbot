import json
import random
import statistics
import os
import sys
from datetime import date
from pathlib import Path

from dotenv import load_dotenv
from server.db.hybrid_search import CrossEncoderReranker, HybridSearchEngine
from server.db.vector_store import VectorStore
from server.services.groq_service import GroqService
from server.services.self_query_service import SelfQueryService


CONFIGS = {
    "R1": ("dense", False, False),
    "R2": ("bm25", False, False),
    "R3": ("hybrid", False, False),
    "R4": ("hybrid", False, True),
    "R5": ("dense", True, False),
    "R6": ("bm25", True, False),
    "R7": ("hybrid", True, False),
    "R8": ("hybrid", True, True),
}


def metrics(ids, gold):
    return {
        f"recall@{k}": float(gold in ids[:k]) for k in (1, 3, 5, 10)
    } | {"mrr@10": 1 / (ids.index(gold) + 1) if gold in ids[:10] else 0.0}


def ci(values, seed=42):
    rng = random.Random(seed)
    samples = []
    for _ in range(1000):
        samples.append(statistics.mean(rng.choices(values, k=len(values))))
    samples.sort()
    return [samples[25], samples[975]]


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
    load_dotenv(Path("server/.env"))
    load_dotenv(Path(".env"))
    testset_path = Path("server/evaluation/testset/kanoon_testset_v1.json")
    cases = json.loads(testset_path.read_text(encoding="utf-8"))
    cache_path = Path("server/evaluation/results/reformulations.json")
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {}
    store = VectorStore()
    engine = HybridSearchEngine(store, reranker=CrossEncoderReranker())
    sq = SelfQueryService(GroqService())
    all_results = {}
    raw_by_config = {}
    for name, (kind, reformulate, rerank) in CONFIGS.items():
        rows = []
        for case in cases:
            query = case["query"]
            if reformulate:
                key = json.dumps([query, os.getenv("GROQ_MODEL", "default")])
                if key not in cache:
                    cache[key] = sq.reformulate_and_extract(query)
                search_query = cache[key]["reformulated_query"]
            else:
                search_query = query
            if kind == "dense":
                result = engine.vector_store.search(search_query, n_results=30)
                ids = result["ids"][0]
            elif kind == "bm25":
                ids = [x["id"] for x in engine.bm25_index.search(search_query, top_k=30)]
            else:
                dense = engine.vector_store.search(search_query, n_results=30)
                dense_rows = [
                    {"id": i, "content": d, "metadata": m}
                    for i, d, m in zip(dense["ids"][0], dense["documents"][0], dense["metadatas"][0])
                ]
                sparse_rows = engine.bm25_index.search(search_query, top_k=30)
                merged = engine.reciprocal_rank_fusion(dense_rows, sparse_rows, limit=30)
                if rerank:
                    merged = engine.reranker.rerank(search_query, merged, top_k=10)
                ids = [x["id"] for x in merged]
            m = metrics(ids, case["gold_id"])
            rows.append({**case, "search_query": search_query, "ids": ids, **m})
        raw_by_config[name] = rows
        summary = {}
        for lang in ["English", "Hinglish", "Hindi", "overall"]:
            selected = rows if lang == "overall" else [r for r in rows if r["lang"] == lang]
            summary[lang] = {
                "n": len(selected),
                **{f"recall@{k}": sum(r[f"recall@{k}"] for r in selected) / len(selected) for k in (1, 3, 5, 10)},
                "mrr@10": sum(r["mrr@10"] for r in selected) / len(selected),
                "recall@5_ci95": ci([r["recall@5"] for r in selected]),
                "mrr@10_ci95": ci([r["mrr@10"] for r in selected]),
            } if selected else {"n": 0}
        all_results[name] = summary
    cache_path.write_text(json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8")
    failures = [
        {k: row[k] for k in ("query", "search_query", "source_instruction")}
        | {"top1_retrieved_question": row["ids"][0] if row["ids"] else None}
        for row in raw_by_config["R8"] if not row["recall@5"]
    ][:15]
    result = {"configs": all_results, "r8_failures": failures}
    stamp = date.today().isoformat()
    json_path = Path(f"server/evaluation/results/ablation_{stamp}.json")
    md_path = Path(f"server/evaluation/results/ablation_{stamp}.md")
    json_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    lines = ["# Retrieval ablation", "", "| Config | Language | n | R@1 | R@3 | R@5 | R@10 | MRR@10 |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for config, languages in all_results.items():
        for lang, values in languages.items():
            lines.append(f"| {config} | {lang} | {values['n']} | {values.get('recall@1', 0):.4f} | {values.get('recall@3', 0):.4f} | {values.get('recall@5', 0):.4f} | {values.get('recall@10', 0):.4f} | {values.get('mrr@10', 0):.4f} |")
    md_path.write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
