import json
import os
import statistics
import time
from pathlib import Path

from dotenv import load_dotenv

from server.db.hybrid_search import CrossEncoderReranker, HybridSearchEngine
from server.db.vector_store import VectorStore
from server.services.groq_service import GroqService
from server.services.self_query_service import SelfQueryService


def _metrics(ids, gold_ids):
    rank = next((index + 1 for index, doc_id in enumerate(ids[:10]) if doc_id in gold_ids), None)
    return {
        "recall@3": float(any(doc_id in gold_ids for doc_id in ids[:3])),
        "recall@5": float(any(doc_id in gold_ids for doc_id in ids[:5])),
        "recall@10": float(any(doc_id in gold_ids for doc_id in ids[:10])),
        "mrr": 1 / rank if rank else 0.0,
    }
def _search(engine, query, kind, rerank):
    if kind == "dense":
        return engine.vector_store.search(query, n_results=30)["ids"][0]
    if kind == "bm25":
        return [row["id"] for row in engine.bm25_index.search(query, top_k=30)]
    dense = engine.vector_store.search(query, n_results=30)
    dense_rows = [
        {"id": doc_id, "content": content, "metadata": metadata}
        for doc_id, content, metadata in zip(
            dense["ids"][0], dense["documents"][0], dense["metadatas"][0]
        )
    ]
    sparse_rows = engine.bm25_index.search(query, top_k=30)
    merged = engine.reciprocal_rank_fusion(dense_rows, sparse_rows, limit=30)
    if rerank:
        merged = engine.reranker.rerank(query, merged, top_k=10)
    return [row["id"] for row in merged]


def main():
    """Run deterministic dense, sparse, hybrid, reranked, and Hinglish ablations."""
    load_dotenv(Path("server/.env"))
    load_dotenv(Path(".env"))
    cases = json.loads(Path("data/eval_queries.json").read_text(encoding="utf-8"))
    store = VectorStore()
    engine = HybridSearchEngine(store, reranker=CrossEncoderReranker())
    reformulations_path = Path("server/data/eval_reformulations.json")
    reformulations = (
        json.loads(reformulations_path.read_text(encoding="utf-8"))
        if reformulations_path.exists()
        else {}
    )
    configs = {
        "A": ("Dense only", "dense", False, False),
        "B": ("BM25 only", "bm25", False, False),
        "C": ("Hybrid RRF", "hybrid", False, False),
        "D": ("Hybrid + Cross-Encoder", "hybrid", False, True),
        "E": ("Full Pipeline (all queries)", "hybrid", True, True),
    }
    results = {}
    for name, (label, kind, reformulate, rerank) in configs.items():
        selected = cases
        rows = []
        for case in selected:
            query = case["query"]
            search_query = query
            if reformulate:
                key = json.dumps([query, os.getenv("GROQ_MODEL", "default")])
                if key not in reformulations:
                    reformulations[key] = SelfQueryService(
                        GroqService()
                    ).reformulate_and_extract(query)
                reformulated_query = reformulations[key]["reformulated_query"]
                search_query = f"{query} {reformulated_query}"
            started = time.perf_counter()
            ids = _search(engine, search_query, kind, rerank)
            elapsed_ms = (time.perf_counter() - started) * 1000
            rows.append(
                {
                    "query": query,
                    "gold_ids": case.get("gold_ids", [case["gold_id"]]),
                    "ids": ids,
                    "latency_ms": elapsed_ms,
                    **_metrics(ids, case.get("gold_ids", [case["gold_id"]])),
                }
            )
        results[name] = {
            "label": label,
            "n": len(rows),
            "recall@3": statistics.mean(row["recall@3"] for row in rows),
            "recall@5": statistics.mean(row["recall@5"] for row in rows),
            "recall@10": statistics.mean(row["recall@10"] for row in rows),
            "mrr": statistics.mean(row["mrr"] for row in rows),
            "mean_latency_ms": statistics.mean(row["latency_ms"] for row in rows),
            "rows": rows,
        }
        if name == "E":
            hinglish_rows = [
                row for row, case in zip(rows, selected) if case["lang"] == "Hinglish"
            ]
            results["E_hinglish"] = {
                "label": "Full Pipeline (Hinglish subset)",
                "n": len(hinglish_rows),
                "recall@3": statistics.mean(row["recall@3"] for row in hinglish_rows),
                "recall@5": statistics.mean(row["recall@5"] for row in hinglish_rows),
                "recall@10": statistics.mean(row["recall@10"] for row in hinglish_rows),
                "mrr": statistics.mean(row["mrr"] for row in hinglish_rows),
                "mean_latency_ms": statistics.mean(row["latency_ms"] for row in hinglish_rows),
                "rows": hinglish_rows,
            }
    reformulations_path.write_text(
        json.dumps(reformulations, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    output = {
        "dataset": "data/eval_queries.json",
        "query_count": len(cases),
        "configs": {
            key: {field: value for field, value in result.items() if field != "rows"}
            for key, result in results.items()
        },
        "details": results,
    }
    output_path = Path("server/data/eval_ablation_results.json")
    output_path.write_text(
        json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    lines = [
        "| Configuration | Recall@3 | Recall@5 | Recall@10 | MRR | Mean retrieval latency (ms) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for key, result in results.items():
        lines.append(
            f"| Config {key}: {result['label']} (n={result['n']}) | "
            f"{result['recall@3']:.4f} | {result['recall@5']:.4f} | "
            f"{result['recall@10']:.4f} | {result['mrr']:.4f} | "
            f"{result['mean_latency_ms']:.2f} |"
        )
    print("\n".join(lines))


if __name__ == "__main__":
    main()
