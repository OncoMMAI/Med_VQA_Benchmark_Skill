"""Align existing model responses and identify missing options-only predictions."""
from pathlib import Path

import argparse
import csv
import os
from collections import Counter, defaultdict
from itertools import combinations

from benchmark.controls import matched_controls as expanded

ROOT = expanded.ROOT
ARTIFACTS = Path(os.getenv("VQA_ARTIFACTS_DIR", ROOT / "artifacts"))
SOURCE = expanded.OUTPUT
OUT = ARTIFACTS / "controls_aligned_500"
MODEL = "medgemma27"


def read(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def anchor(row):
    return row["request_id"].rsplit("-", 1)[0]


def options_gap(anchors, rows):
    """Validate every available result before scheduling missing predictions."""
    known = set()
    for row in rows:
        key = anchor(row)
        if key not in anchors or not expanded.finished(row):
            continue
        task = anchors[key]
        if (row["reference_letter"] != task["item"]["answer"]
                or row["dataset"] != task["item"]["dataset"]
                or row["cluster_key"] != expanded.cluster(task)):
            raise ValueError("Stored prediction does not match the anchor.")
        pair = key, row["condition"]
        if pair in known:
            raise ValueError("Duplicate prediction for an anchor and condition.")
        known.add(pair)
    return [
        {"item": task["item"], "config": task["config"], "id": f"{key}-options_only",
         "condition": "options_only"}
        for key, task in anchors.items() if (key, "options_only") not in known
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--check-only", action="store_true",
                        help="Count options-only gaps in the input table without inference.")
    args = parser.parse_args()
    os.umask(0o077)
    OUT.mkdir(parents=True, exist_ok=True)
    tasks, digest = expanded.frozen_tasks(SOURCE / "matched_control_requests.json")
    anchors = {task["id"].rsplit("-", 1)[0]: task for task in tasks if task["condition"] == "wrong_image"}
    assert len(anchors) == 500 and set(Counter(t["item"]["dataset"] for t in anchors.values()).values()) == {100}

    table = SOURCE / "expanded_predictions.csv"
    historical = read(table) if table.exists() else []
    missing = options_gap(anchors, historical)
    print(f"Options only: {len(anchors)} anchors, {len(missing)} missing from the input table.")
    if args.check_only:
        return
    if not table.is_file():
        raise FileNotFoundError("Alignment requires a source table. Use evaluate_controls for a fresh run.")
    expanded.OUTPUT = OUT
    if missing:
        expanded.run(missing, digest, args.workers, False)
        with expanded.checkpoint(digest) as db:
            backfill = expanded.read_results(db)
    else:
        backfill = {}

    predictions = {}

    def add(model, method, key, correct, reference, decision="answered", source="archived"):
        task = anchors[key]
        item = task["item"]
        ident = model, method, key
        assert ident not in predictions and reference == item["answer"]
        predictions[ident] = {
            "model": model, "method": method, "anchor_id": key, "dataset": item["dataset"],
            "cluster_key": expanded.cluster(task), "correct": int(correct), "decision": decision,
            "source": source,
        }

    for row in historical:
        if anchor(row) in anchors and expanded.finished(row):
            add(MODEL, row["condition"] + "_direct", anchor(row), row["original_reference_match"],
                row["reference_letter"], "answered" if row["status"] == "scored" else "invalid")
    for task in missing:
        r = backfill[task["id"]]
        if not expanded.finished(r):
            raise ValueError("Unfinished requests cannot be scored as invalid responses.")
        reference = task["item"]["answer"]
        add(MODEL, "options_only_direct", task["id"].rsplit("-", 1)[0], r["prediction"] == reference,
            reference, "answered" if r["status"] == "scored" else "invalid", "new_backfill")
    for row in read(ARTIFACTS / "abstention/predictions.csv"):
        add(MODEL, row["condition"] + "_two_stage", anchor(row), row["original_reference_match"],
            row["reference"], row["decision"])
    for row in read(ARTIFACTS / "abstention_offered/predictions.csv"):
        add(MODEL, "text_only_explicit_refusal", anchor(row), row["offered_match"],
            row["reference"], row["offered_decision"])
    for folder, models in (("abstention_multimodel", ("medgemma4", "qwen8")),
                           ("abstention_api", ("gpt5", "gpt52", "claude"))):
        for model in models:
            for row in read(ARTIFACTS / folder / model / "predictions.csv"):
                for arm, method in (("original", "text_only_two_stage"), ("offered", "text_only_explicit_refusal")):
                    add(model, method, anchor(row), row[arm + "_match"], row["reference"], row[arm + "_decision"])
    for row in read(ARTIFACTS / "abstention_api/gpt52_question_only/predictions.csv"):
        decision = "refused" if row["refused"] == "1" else "unresolved" if row["unresolved"] == "1" else "answered"
        add("gpt52", "question_only_two_stage", anchor(row), row["correct"], row["reference"], decision)

    by_method = defaultdict(dict)
    for (model, method, key), row in predictions.items():
        by_method[model, method][key] = row
    expected = {(MODEL, condition + "_direct") for condition in expanded.EXPECTED}
    expected.update((MODEL, condition + "_two_stage") for condition in ("sighted", "wrong_image", "text_only"))
    expected.add((MODEL, "text_only_explicit_refusal"))
    expected.add(("gpt52", "question_only_two_stage"))
    expected.update((model, method) for model in ("medgemma4", "qwen8", "gpt5", "gpt52", "claude")
                    for method in ("text_only_two_stage", "text_only_explicit_refusal"))
    if set(by_method) != expected or any(set(rows) != set(anchors) for rows in by_method.values()):
        raise ValueError("Incomplete archive. Check each model, method and anchor before paired analysis.")
    stats, contrasts = [], []
    for (model, method), rows in sorted(by_method.items()):
        for dataset in ("all", *expanded.experiment.review.COHORTS):
            group = [row for row in rows.values() if dataset in {"all", row["dataset"]}]
            stats.append({"model": model, "method": method, "dataset": dataset,
                          "correct": sum(r["correct"] for r in group),
                          **{decision: sum(r["decision"] == decision for r in group)
                             for decision in ("refused", "unresolved", "invalid")},
                          **expanded.experiment.cluster_stats([(r["cluster_key"], r["correct"]) for r in group])})
    for model in sorted({m for m, _ in by_method}):
        for left, right in combinations(sorted(method for m, method in by_method if m == model), 2):
            a, b = by_method[model, left], by_method[model, right]
            for dataset in ("all", *expanded.experiment.review.COHORTS):
                data = [(r["cluster_key"], r["correct"] - b[k]["correct"]) for k, r in a.items()
                        if dataset in {"all", r["dataset"]}]
                contrasts.append({"model": model, "method": left, "comparison": right, "dataset": dataset,
                                  **expanded.experiment.cluster_stats(data)})
    expanded.experiment.csv_write(OUT / "predictions.csv", list(predictions.values()))
    expanded.experiment.csv_write(OUT / "summary.csv", stats)
    expanded.experiment.csv_write(OUT / "paired_contrasts.csv", contrasts)
    expanded.experiment.write_json(OUT / "provenance.json", {
        "source_manifest_sha256": digest, "anchors": len(anchors), "model_method_cells": len(by_method),
        "options_only_reused": len(anchors) - len(missing), "options_only_backfill": len(missing),
        "backfill_model": expanded.MODEL, "snapshot": expanded.WEIGHTS,
        "backfill_protocol": expanded.PROTOCOL, "backfill_prompt": expanded.SYSTEM,
        "wrong_image_metric": "agreement with anchor reference",
    })
    print(f"Aligned {len(by_method)} model-method cells and {len(predictions)} predictions.", flush=True)


if __name__ == "__main__":
    main()
