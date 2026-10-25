import json
import random
import sys
import time
from pathlib import Path

from dotenv import load_dotenv

from server.services.groq_service import GroqService


def main() -> None:
    load_dotenv(Path("server/.env"))
    load_dotenv(Path(".env"))
    sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
    rng = random.Random(42)
    rows = json.loads(Path("server/data/raw/legal_data_all.json").read_text(encoding="utf-8"))
    counts = {}
    candidates = []
    for row in rows:
        instruction = str(row.get("Instruction", "")).strip()
        answer = str(row.get("Response", "")).strip()
        counts[instruction] = counts.get(instruction, 0) + 1
        if answer and len(answer) >= 200:
            candidates.append(row)
    candidates = [row for row in candidates if counts[str(row.get("Instruction", "")).strip()] == 1]
    rng.shuffle(candidates)
    selected = candidates[:100]
    languages = ["English"] * 40 + ["Hinglish"] * 40 + ["Hindi"] * 20
    rng.shuffle(languages)
    groq = GroqService()
    output = []
    failures = 0
    for row, language in zip(selected, languages):
        prompt = (
            "Write exactly one citizen-style legal query based on the source question below. "
            "Do not copy wording from the source question and do not include the answer. "
            f"Write it in {language}. Return only the query.\n\nSOURCE QUESTION:\n{row['Instruction']}"
        )
        generated = None
        for attempt in range(3):
            try:
                query = groq.generate_chat_completion(
                    [{"role": "user", "content": prompt}], temperature=0.4, max_tokens=180
                ).strip()
                if not query or any(
                    marker in query
                    for marker in (
                        "Groq API key is not configured",
                        "I encountered an error communicating",
                        "unexpected error occurred",
                        "response generation timed out",
                    )
                ):
                    raise ValueError("invalid generation response")
                generated = query
                break
            except Exception as exc:
                if attempt == 2:
                    failures += 1
                    print("generation_failure", type(exc).__name__, str(exc))
                time.sleep(1 + attempt)
        if generated:
            output.append({
                "id": f"test_{len(output):03d}",
                "lang": language,
                "query": generated,
                "gold_id": f"qa_{row['id']}",
                "source_instruction": row["Instruction"],
                "reviewed": False,
            })

    path = Path("server/evaluation/testset/kanoon_testset_v1.json")
    path.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print("selected", len(selected))
    print("succeeded", len(output))
    print("failed", failures)
    print("hinglish_examples")
    for item in rng.sample([x for x in output if x["lang"] == "Hinglish"], min(10, len([x for x in output if x["lang"] == "Hinglish"]))):
        print(item["query"])
    print("hindi_examples")
    for item in rng.sample([x for x in output if x["lang"] == "Hindi"], min(5, len([x for x in output if x["lang"] == "Hindi"]))):
        print(item["query"])


if __name__ == "__main__":
    main()
