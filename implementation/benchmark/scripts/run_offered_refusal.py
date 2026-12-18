"""Compare showing the refusal choice with extracting spontaneous refusal."""
from pathlib import Path

import argparse
import csv
import json
import os
from collections import defaultdict

import run_abstention_controls as base

ROOT = base.experiment.ROOT
PREVIOUS = Path(os.getenv("VQA_ARTIFACTS_DIR", ROOT / "artifacts")) / "revision_abstention"
OUT = Path(os.getenv("VQA_ARTIFACTS_DIR", ROOT / "artifacts")) / "revision_abstention_offered"
PROTOCOL = "text_only_free_text_then_json_refusal_offered_v1"


def summary(tasks, digest):
    prior_meta = json.loads((PREVIOUS / "provenance.json").read_text())
    if prior_meta["source_manifest_sha256"] != digest or prior_meta["snapshot"] != base.WEIGHTS:
        raise ValueError("The previous condition does not match this manifest and checkpoint.")
    with (PREVIOUS / "predictions.csv").open() as handle:
        old = {r["request_id"]: r for r in csv.DictReader(handle) if r["condition"] == "text_only"}
    if set(old) != {t["id"] for t in tasks}:
        raise ValueError("The matched text-only sets differ.")
    records = base.outcomes(base.database(digest))
    rows = []
    for task in tasks:
        item_id, item = task["id"], task["item"]
        first, second = (records.get((item_id, p), {}) for p in ("answer", "extract"))
        if not base.complete(first) or not base.complete(second):
            raise SystemExit("Complete both stages for all 500 items before finalizing.")
        old_row = old[item_id]
        if item["answer"] != old_row["reference"]:
            raise ValueError("Reference letter differs from the previous run.")
        options, refusal = base.extended_choices(item)
        explicit = base.explicit_final_letter(first["raw"], options)
        rows.append({
            "request_id": item_id, "dataset": item["dataset"], "cluster_key": base.expanded.cluster(task),
            "reference": item["answer"], "refusal_option": refusal,
            "offered_selected_option": second["selected_option"], "offered_decision": second["decision"],
            "previous_selected_option": old_row["selected_option"], "previous_decision": old_row["decision"],
            "offered_match": int(second["selected_option"] == item["answer"]),
            "previous_match": int(old_row["original_reference_match"]),
            "extract_json_valid": int(base.valid_structure(second["raw"], options)),
            "answer_finish_reason": first["finish_reason"],
            "explicit_first_letter": explicit,
            "explicit_extraction_agrees": int(explicit == second["selected_option"]) if explicit else "",
        })
    groups = defaultdict(list)
    for row in rows:
        groups[row["dataset"]].append(row)
        groups["all"].append(row)
    results = []
    for dataset, group in groups.items():
        for metric, tally in (
            ("refusal", lambda r, arm: int(r[f"{arm}_decision"] == "refused")),
            ("unresolved", lambda r, arm: int(r[f"{arm}_decision"] == "unresolved")),
            ("original_reference_match", lambda r, arm: r[f"{arm}_match"]),
        ):
            comparisons = [(r["cluster_key"], tally(r, "offered") - tally(r, "previous")) for r in group]
            results.append({
                "dataset": dataset, "metric": metric,
                "offered_count": sum(tally(r, "offered") for r in group),
                "previous_count": sum(tally(r, "previous") for r in group),
                **base.experiment.cluster_stats(comparisons),
            })
    base.experiment.csv_write(OUT / "predictions.csv", rows)
    base.experiment.csv_write(OUT / "paired_summary.csv", results)
    with (OUT / "raw_stages.jsonl").open("w") as handle:
        for (item_id, phase), result in sorted(records.items()):
            handle.write(json.dumps({"request_id": item_id, "phase": phase, **result}, ensure_ascii=False) + "\n")
    base.experiment.write_json(OUT / "provenance.json", {
        "protocol": PROTOCOL, "source_manifest_sha256": digest, "model": base.MODEL,
        "snapshot": base.WEIGHTS, "condition": "text_only", "items": len(rows),
        "first_stage_difference": "append the refusal option to the original choices",
        "answer_prompt": base.ANSWER_SYSTEM, "extraction_prompt": base.EXTRACT_SYSTEM,
        "answer_max_tokens": 160, "extract_max_tokens": 32, "temperature": 0,
    })
    make_report(rows, results)
    print("Finalized 500 text-only comparisons and 1,000 stage outcomes.", flush=True)


def make_report(rows, results):
    labels = {d: c[0] for d, c in base.experiment.review.COHORTS.items()}
    labels["all"] = "Pooled"
    fields = {(r["dataset"], r["metric"]): r for r in results}
    lines = [
        "# Offering a refusal option in text-only answering", "",
        "The same 500 text-only questions, with 100 per cohort, were replayed on the same local checkpoint. "
        "The first-stage prompt appended one cannot-answer choice and otherwise retained the previous "
        "free-text instructions and decoding settings. The JSON extraction protocol was unchanged.", "",
        "| Cohort | Refusal offered | Refusal previously | Original-reference match with offer | Previous match |",
        "|---|---:|---:|---:|---:|",
    ]
    for dataset, label in labels.items():
        ref = fields[dataset, "refusal"]
        match = fields[dataset, "original_reference_match"]
        cells = [f"{r[key]}/{r['n']}" for r in (ref, match) for key in ("offered_count", "previous_count")]
        lines.append("| " + " | ".join([label, *cells]) + " |")
    lines.append("")
    for metric, label in (("refusal", "Refusal"), ("original_reference_match", "Original-reference agreement")):
        row = fields["all", metric]
        diff, lo, hi = (100*row[k] for k in ("estimate", "ci_low", "ci_high"))
        lines.append(f"{label} changed by {diff:+.1f} percentage points (95% paired patient-bootstrap CI {lo:+.1f} to {hi:+.1f}).")
    unresolved = fields["all", "unresolved"]
    parsed = sum(r["extract_json_valid"] for r in rows)
    lines += ["", f"The offered arm had {unresolved['offered_count']} unresolved responses. "
              f"Valid JSON was produced for {parsed}/{len(rows)} items. Refusals and unresolved responses "
              "contribute zero to full-denominator agreement.", ""]
    (OUT / "offered_refusal_results.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("smoke", "answer", "extract", "summarize"))
    parser.add_argument("--workers", type=int, default=20)
    args = parser.parse_args()
    os.umask(0o077)
    OUT.mkdir(exist_ok=True, mode=0o700)
    base.OUT, base.PROTOCOL = OUT, PROTOCOL
    rows, digest = base.items()
    selected = [t for t in rows if t["condition"] == "text_only"]
    assert len(selected) == 500
    if args.command == "summarize":
        summary(selected, digest)
    else:
        smoke = args.command == "smoke"
        base.run(selected, digest, ("answer", "extract") if smoke else (args.command,),
                 args.workers, smoke=smoke, offer_refusal=True)


if __name__ == "__main__":
    main()
