import json
from collections import Counter
from pathlib import Path

from server.ingestion.dataset_loader import IndianLawDatasetLoader


raw_path = Path("server/data/raw/legal_data_all.json")
with raw_path.open(encoding="utf-8") as handle:
    stored = json.load(handle)

print("stored_count", len(stored))
print("stored_exact_duplicate_instructions", sum(v - 1 for v in Counter(x.get("Instruction", "") for x in stored).values() if v > 1))
print("stored_empty_answers", sum(not str(x.get("Response", "")).strip() for x in stored))

loader = IndianLawDatasetLoader()
try:
    dataset = loader.load_dataset()
    raw_count = sum(len(dataset[split]) for split in dataset)
    converted = loader.process_and_save_all
    count_after = sum(
        len(loader.convert_to_json(split=split))
        for split in dataset
    )
    print("raw_count", raw_count)
    print("loader_count", count_after)
except Exception as exc:
    print("network_load_error", type(exc).__name__, str(exc))
