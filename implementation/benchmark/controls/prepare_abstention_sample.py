"""Freeze one specific benchmark question per additional patient for text-only replay."""
from benchmark import DEFAULT_SEED
from pathlib import Path

import hashlib
import json
import os
import random
from collections import Counter, defaultdict

from benchmark.controls import evaluate_abstention as base

OUTPUT = Path(os.getenv("VQA_ARTIFACTS_DIR", base.experiment.ROOT / "artifacts")) / "abstention_larger"
SEED = DEFAULT_SEED


def main():
    os.umask(0o077)
    old, old_digest = base.items()
    old = [task for task in old if task["condition"] == "text_only"]
    rng = random.Random(SEED)
    new = []
    for dataset in base.experiment.review.COHORTS:
        used = {t["item"]["patient_key"] for t in old if t["item"]["dataset"] == dataset}
        candidates = defaultdict(list)
        for key, (patient, question, _) in sorted(base.experiment.read_bank(dataset, "specific").items()):
            if patient and patient not in used and question.get("question", "").strip():
                candidates[patient].append((key, question))
        for patient, questions in sorted(candidates.items()):
            key, question = rng.choice(questions)
            new.append({
                "id": f"{base.experiment.fingerprint(key)[:24]}-text_only",
                "condition": "text_only", "config": {},
                "item": {"dataset": dataset, "type": "specific", "patient_key": patient,
                         "question": question["question"], "choices": question["choices"],
                         "answer": question["correct_answer"]},
            })
    assert len({t["id"] for t in old + new}) == len(old) + len(new)
    assert len({base.expanded.cluster(t) for t in old + new}) == len(old) + len(new)
    path = OUTPUT / "new_requests.json"
    if path.exists():
        if json.loads(path.read_bytes()) != new:
            raise RuntimeError("Existing frozen sample differs.")
    else:
        base.experiment.write_json(path, new)
    base.experiment.write_json(OUTPUT / "sample_provenance.json", {
        "seed": SEED, "source": "canonical specific benchmark question banks",
        "old_manifest_sha256": old_digest,
        "new_manifest_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "original": dict(Counter(t["item"]["dataset"] for t in old)),
        "additional": dict(Counter(t["item"]["dataset"] for t in new)),
    })
    print(len(old), len(new), len(old) + len(new))


if __name__ == "__main__":
    main()
