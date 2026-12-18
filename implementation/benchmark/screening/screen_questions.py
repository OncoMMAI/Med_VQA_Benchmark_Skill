"""Score all current benchmark items except Pancreas CT and rescore saved predictions."""
import os
from pathlib import Path

import argparse
import sqlite3
from collections import Counter, defaultdict

from benchmark.screening import filter_questions as full
from benchmark.screening.assess_risk import infer_risk, risk_prompt

FOLDERS = {dataset: folder for dataset, folder in full.FOLDERS.items() if dataset != "pancreas_ct"}
OUTPUT = Path(os.getenv("VQA_ARTIFACTS_DIR", full.ROOT / "artifacts")) / "filter_risk_full"
CUTOFF = 3


def classify(key, system, text):
    try:
        risk = infer_risk(system, text)
    except RuntimeError:
        return key, "review", "inference_error"
    return key, "exclude" if risk >= CUTOFF else "keep", str(risk)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=144)
    args = parser.parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    full.OUT = OUTPUT
    items, groups = full.read_bank(FOLDERS, risk_prompt)
    with sqlite3.connect(OUTPUT / "checkpoint.sqlite3") as db:
        db.execute("CREATE TABLE IF NOT EXISTS decisions (request_key TEXT PRIMARY KEY, decision TEXT, reason TEXT)")
        full.run(groups, db, args.workers, classify, score_unavailable=True)
        decisions = {k: (d, r) for k, d, r in db.execute("SELECT * FROM decisions")}

    rows = []
    counts = defaultdict(Counter)
    for row in items.values():
        key = row["request_key"]
        decision, risk = decisions[key]
        unavailable = groups[key][2]
        rows.append(row | {"risk": risk, "decision": decision, "inventory_unavailable": unavailable})
        c = counts[row["dataset"], row["type"]]
        c[risk] += row["source_occurrences"]
        c[decision] += row["source_occurrences"]
        c["inventory_unavailable"] += unavailable * row["source_occurrences"]
        c["excluded_without_inventory"] += (unavailable and decision == "exclude") * row["source_occurrences"]

    full.write_csv("item_risk_scores.csv", rows)
    full.write_csv("filter_counts.csv", [
        {"dataset": dataset, "type": kind, "total": c["keep"] + c["exclude"] + c["review"],
         **{f"risk_{i}": c[str(i)] for i in range(5)},
         "keep": c["keep"], "exclude": c["exclude"], "inference_failed": c["review"],
         "inventory_unavailable": c["inventory_unavailable"],
         "excluded_without_inventory": c["excluded_without_inventory"]}
        for (dataset, kind), c in counts.items()
    ])
    if any(c["review"] for c in counts.values()):
        raise RuntimeError("Some inference requests failed; resume to retry them before rescoring.")
    full.score(items, decisions, FOLDERS)
    print("Finished full risk screening and rescoring", flush=True)


if __name__ == "__main__":
    main()
