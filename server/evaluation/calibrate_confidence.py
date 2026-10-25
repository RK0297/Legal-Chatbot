import json
import math
from pathlib import Path

from server.db.hybrid_search import HybridSearchEngine
from server.db.vector_store import VectorStore


def main() -> None:
    cases = json.loads(Path("server/evaluation/testset/kanoon_testset_v1.json").read_text(encoding="utf-8"))
    store = VectorStore()
    engine = HybridSearchEngine(store)
    rows = []
    for case in cases:
        dense = store.search(case["query"], n_results=30)
        dense_rows = [
            {"id": i, "content": d, "metadata": m}
            for i, d, m in zip(dense["ids"][0], dense["documents"][0], dense["metadatas"][0])
        ]
        sparse = engine.bm25_index.search(case["query"], top_k=30)
        merged = engine.reciprocal_rank_fusion(dense_rows, sparse, limit=30)
        reranked = engine.reranker.rerank(case["query"], merged, top_k=10)
        score = reranked[0]["rerank_score"] if reranked else float("-inf")
        rows.append({"score": score, "top1_gold": bool(reranked and reranked[0]["id"] == case["gold_id"]), "gold_top5": any(x["id"] == case["gold_id"] for x in reranked[:5])})
    observed = [x["score"] for x in rows if math.isfinite(x["score"])]
    if not observed:
        print("no_scores")
        return
    start, end = math.floor(min(observed)), math.ceil(max(observed))
    print("| threshold | answered | top1_precision | recall_at_5 |")
    print("|---:|---:|---:|---:|")
    for threshold in range(start, end + 1):
        answered = [x for x in rows if x["score"] >= threshold]
        if answered:
            print(f"| {threshold} | {len(answered)} | {sum(x['top1_gold'] for x in answered) / len(answered):.4f} | {sum(x['gold_top5'] for x in answered) / len(answered):.4f} |")


if __name__ == "__main__":
    main()
