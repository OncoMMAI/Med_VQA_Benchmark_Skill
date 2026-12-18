"""
Shuffle answer option positions across all VQA JSON files in subfolders.
Each question's choices are randomly reordered; correct_answer is updated accordingly.
"""

import json
import random
import os
import argparse
from collections import Counter
from pathlib import Path

LABELS = "ABCDEFGHIJ"


def shuffle_question(q):
    choices = q.get("choices", {})
    if not choices:
        return q

    labels = list(choices.keys())
    texts = list(choices.values())
    correct_value = q.get("correct_value")

    # Shuffle texts in place
    random.shuffle(texts)

    # Rebuild choices with original label order (A, B, C, ...)
    q["choices"] = {labels[i]: texts[i] for i in range(len(labels))}

    # Update correct_answer to wherever correct_value landed
    for label, text in q["choices"].items():
        if text == correct_value:
            q["correct_answer"] = label
            break

    return q


def process_file(path):
    with open(path) as f:
        data = json.load(f)

    items = data.get("data", [])
    if not items:
        print(f"  [skip] no data: {path}")
        return

    before = Counter()
    after = Counter()

    for item in items:
        for q in item.get("questions", []):
            before[q.get("correct_answer", "?")] += 1
            shuffle_question(q)
            after[q.get("correct_answer", "?")] += 1

    with open(path, "w") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)

    total = sum(before.values())
    print(f"  {os.path.basename(path)}  ({total} questions)")
    print(f"    before: { {k: before[k] for k in sorted(before)} }")
    print(f"    after:  { {k: after[k] for k in sorted(after)} }")


def main():
    datasets = Path(os.getenv("VQA_DATASETS_DIR", Path(__file__).resolve().parents[1] / "datasets"))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "target",
        nargs="?",
        type=Path,
        default=datasets,
        help="MCQ JSON file or directory (default: all datasets/*/mcq/*.json)",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    random.seed(args.seed)

    target = args.target.resolve()
    if target.is_file():
        json_files = [target]
        base = target.parent
    elif target == datasets.resolve():
        json_files = sorted(target.glob("*/mcq/*.json"))
        base = target
    else:
        json_files = sorted(target.rglob("*.json"))
        base = target

    if not json_files:
        print("No JSON files found.")
        return

    print(f"Found {len(json_files)} file(s):\n")
    for path in json_files:
        print(f"Processing: {os.path.relpath(path, base)}")
        process_file(path)
        print()

    print("Done.")


if __name__ == "__main__":
    main()
