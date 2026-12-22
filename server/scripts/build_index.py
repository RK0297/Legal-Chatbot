import argparse
import json
import logging
import time
from pathlib import Path

from server.db.hybrid_search import BM25Index
from server.db.vector_store import VectorStore


logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

DEFAULT_RAW_PATH = Path("server/data/raw/legal_data_all.json")


def _load_rows(raw_path):
    rows = json.loads(Path(raw_path).read_text(encoding="utf-8"))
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
    return rows, valid, dropped


def build_all(store, bm25, raw_path=DEFAULT_RAW_PATH, reset=False):
    """Index the raw corpus into ChromaDB and rebuild the BM25 index.

    Shared by the CLI below and by server startup, so a fresh clone answers
    questions instead of returning "no matching precedent" for everything.
    """
    started = time.perf_counter()
    rows, valid, dropped = _load_rows(raw_path)

    if reset:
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
    bm25.build_index(bm25_records)

    return {
        "json_rows": len(rows),
        "rows_dropped": sum(dropped.values()),
        "drop_reasons": dropped,
        "chroma_count": store.collection.count(),
        "bm25_count": len(bm25.corpus_ids),
        "elapsed_seconds": round(time.perf_counter() - started, 1),
        "embedding_device": str(getattr(store.embedding_model, "device", "unknown")),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reset", action="store_true")
    args = parser.parse_args()

    store = VectorStore()
    bm25 = BM25Index()
    stats = build_all(store, bm25, reset=args.reset)

    print("json_rows", stats["json_rows"])
    print("rows_dropped", stats["rows_dropped"])
    print("drop_reasons", json.dumps(stats["drop_reasons"], sort_keys=True))
    print("chroma_count", stats["chroma_count"])
    print("bm25_count", stats["bm25_count"])
    print("elapsed_seconds", stats["elapsed_seconds"])
    print("embedding_device", stats["embedding_device"])
    assert stats["chroma_count"] == stats["json_rows"] - stats["rows_dropped"]
    assert stats["bm25_count"] == stats["json_rows"] - stats["rows_dropped"]


if __name__ == "__main__":
    main()
