"""Replay both refusal-choice arms for one local model on the frozen text-only set."""
import os
from pathlib import Path

import argparse
import hashlib
import json
from collections import defaultdict

from benchmark.controls import evaluate_abstention as base

ROOT = Path(os.getenv("VQA_ARTIFACTS_DIR", base.experiment.ROOT / "artifacts")) / "abstention_multimodel"


def arm_protocol(arm):
    return f"text_only_free_text_then_json_{arm}_v1"


def summarize(tasks, digest, output, protocol=arm_protocol):
    arms = {}
    for arm in ("original", "offered"):
        base.OUT = output / arm
        base.PROTOCOL = protocol(arm)
        with base.database(digest) as db:
            arms[arm] = base.outcomes(db)
    rows = []
    for task in tasks:
        item = task["item"]
        row = {
            "request_id": task["id"], "dataset": item["dataset"],
            "cluster_key": base.expanded.cluster(task), "reference": item["answer"],
        }
        for arm, records in arms.items():
            answer, extract = (records.get((task["id"], phase), {}) for phase in ("answer", "extract"))
            if not all(map(base.complete, (answer, extract))):
                raise SystemExit(f"Incomplete {arm} results for {task['id']}.")
            options, _ = base.extended_choices(item)
            row.update({
                f"{arm}_decision": extract["decision"],
                f"{arm}_option": extract["selected_option"],
                f"{arm}_match": int(extract["selected_option"] == item["answer"]),
                f"{arm}_valid_json": int(base.valid_structure(extract["raw"], options)),
                f"{arm}_answer_finish_reason": answer["finish_reason"],
            })
        rows.append(row)
    for arm, records in arms.items():
        with (output / arm / "raw_stages.jsonl").open("w") as handle:
            for (request_id, phase), result in sorted(records.items()):
                handle.write(json.dumps({"request_id": request_id, "phase": phase, **result}) + "\n")
    groups = defaultdict(list)
    for row in rows:
        groups[row["dataset"]].append(row)
        groups["all"].append(row)
    results = []
    for dataset, group in groups.items():
        for metric, value in (
            ("refused", lambda r, arm: int(r[f"{arm}_decision"] == "refused")),
            ("unresolved", lambda r, arm: int(r[f"{arm}_decision"] == "unresolved")),
            ("answered", lambda r, arm: int(r[f"{arm}_decision"] == "answered")),
            ("match", lambda r, arm: r[f"{arm}_match"]),
            ("valid_json", lambda r, arm: r[f"{arm}_valid_json"]),
        ):
            results.append({
                "dataset": dataset, "metric": metric,
                **{f"{arm}_count": sum(value(r, arm) for r in group) for arm in arms},
                **base.experiment.cluster_stats([
                    (r["cluster_key"], value(r, "offered") - value(r, "original")) for r in group
                ]),
            })
    base.experiment.csv_write(output / "predictions.csv", rows)
    base.experiment.csv_write(output / "paired_summary.csv", results)
    base.experiment.write_json(output / "provenance.json", {
        "model": base.MODEL, "snapshot": base.WEIGHTS, "source_manifest_sha256": digest,
        "condition": "text_only", "items": len(rows), "answer_max_tokens": 160,
        "extract_max_tokens": 32, "temperature": 0,
        "answer_prompt": base.ANSWER_SYSTEM, "extraction_prompt": base.EXTRACT_SYSTEM,
        "first_stage_difference": "append the refusal option to the original choices",
    })


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("label")
    parser.add_argument("model")
    parser.add_argument("snapshot")
    parser.add_argument("port", type=int)
    parser.add_argument("command", choices=("smoke", "run", "summarize"))
    parser.add_argument("--expanded", action="store_true")
    args = parser.parse_args()
    base.MODEL, base.WEIGHTS = args.model, args.snapshot
    base.ENDPOINT = f"http://127.0.0.1:{args.port}/v1"
    root = ROOT if not args.expanded else ROOT.with_name("abstention_larger")
    output = root / args.label
    if args.expanded:
        data = (root / "new_requests.json").read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        expected = json.loads((root / "sample_provenance.json").read_text())
        tasks = json.loads(data)
        if digest != expected["new_manifest_sha256"] or len(tasks) != sum(expected["additional"].values()):
            raise ValueError("Expanded manifest does not match the frozen sample.")
    else:
        all_tasks, digest = base.items()
        tasks = [task for task in all_tasks if task["condition"] == "text_only"]
        assert len(tasks) == 500
    if args.command == "summarize":
        summarize(tasks, digest, output)
        return
    for arm in ("original", "offered"):
        base.OUT = output / arm
        base.OUT.mkdir(parents=True, exist_ok=True)
        base.PROTOCOL = arm_protocol(arm)
        base.run(tasks, digest, ("answer", "extract"), 20, smoke=args.command == "smoke",
                 offer_refusal=arm == "offered")
        if args.command == "smoke":
            records = base.outcomes(base.database(digest))
            if not all(record["raw"].strip() for record in records.values() if base.complete(record)):
                raise RuntimeError(f"Empty response encountered in {arm} smoke run.")


if __name__ == "__main__":
    main()
