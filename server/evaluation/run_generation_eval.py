import json
from pathlib import Path


def main() -> None:
    cases = json.loads(Path("server/evaluation/testset/kanoon_testset_v1.json").read_text(encoding="utf-8"))
    counts = {lang: sum(x["lang"] == lang for x in cases) for lang in ("English", "Hinglish", "Hindi")}
    print("available_counts", counts)
    if any(counts[lang] < 10 for lang in counts):
        print("cannot_run", "requires 10 cases per language")
        return
    print("NOT FOUND: generation evaluation implementation requires a complete 100-query testset.")


if __name__ == "__main__":
    main()
