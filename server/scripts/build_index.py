import argparse
import json
import logging
import time
from pathlib import Path

from server.db.hybrid_search import BM25Index
from server.db.vector_store import VectorStore


logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reset", action="store_true")
    args = parser.parse_args()
    started = time.perf_counter()
    raw_path = Path("server/data/raw/legal_data_all.json")
    rows = json.loads(raw_path.read_text(encoding="utf-8"))
    valid = []
    dropped = {}
    for row in rows:
        instruction = str(row.get("Instruction", "")).strip()
        answer = str(row.get("Response", "")).strip()
        if not instruction:
            dropped["empty_instruction"] = dropped.get("empty_instruction", 0) + 1
        elif not answer:
            dropped["empty_answer"] = dropped.get("empty_answer", 0) + 1
        else:
            valid.append(row)

    store = VectorStore()
    if args.reset:
        try:
            store.client.delete_collection(name=store.collection_name)
        except Exception:
            pass
        store.collection = store.client.create_collection(
            name=store.collection_name,
            metadata={
                "description": "Indian Law Q&A Dataset - Instruction-Response pairs",
                "hnsw:space": "cosine",
            },
        )

    batch_size = 256
    for start in range(0, len(valid), batch_size):
        batch = valid[start : start + batch_size]
        ids = [f"qa_{row['id']}" for row in batch]
        documents = [
            f"Question: {row['Instruction']}\n\nAnswer: {row['Response']}"
            for row in batch
        ]
        metadata = [
            {
                "id": str(row["id"]),
                "title": str(row["Instruction"])[:70],
                "source": "Indian Law Q&A Corpus",
                "category": "Constitution & Precedents",
                "url": "",
                "instruction": str(row["Instruction"])[:500],
                "response": str(row["Response"])[:500],
                "instruction_length": str(len(str(row["Instruction"]))),
                "response_length": str(len(str(row["Response"]))),
            }
            for row in batch
        ]
        embeddings = store.generate_embeddings(documents)
        store.collection.upsert(
            ids=ids, documents=documents, metadatas=metadata, embeddings=embeddings
        )

    bm25_records = [
        {
            "id": f"qa_{row['id']}",
            "content": f"Question: {row['Instruction']}\n\nAnswer: {row['Response']}",
            "metadata": {"id": str(row["id"]), "title": str(row["Instruction"])[:70]},
        }
        for row in valid
    ]
    bm25 = BM25Index()
    bm25.build_index(bm25_records)
    elapsed = time.perf_counter() - started
    device = str(getattr(store.embedding_model, "device", "unknown"))
    print("json_rows", len(rows))
    print("rows_dropped", sum(dropped.values()))
    print("drop_reasons", json.dumps(dropped, sort_keys=True))
    print("chroma_count", store.collection.count())
    print("bm25_count", len(bm25.corpus_ids))
    print("elapsed_seconds", elapsed)
    print("embedding_device", device)
    assert store.collection.count() == len(valid)
    assert len(bm25.corpus_ids) == len(valid)


if __name__ == "__main__":
    main()
