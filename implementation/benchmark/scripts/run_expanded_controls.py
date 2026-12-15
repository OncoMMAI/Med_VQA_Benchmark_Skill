"""Run the frozen expanded revision controls on the offline MedGemma endpoint."""

import argparse
import csv
import hashlib
import json
import os
import sqlite3
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import httpx

import revision_experiments as experiment

benchmark = experiment.benchmark
ROOT = experiment.ROOT
OUTPUT = ROOT / "artifacts/revision_expanded"
MODEL = "google/medgemma-27b-it"
ENDPOINT = "http://127.0.0.1:18003/v1"
WEIGHTS = "2d3e00ea38b50018bf5dd3aa1009457cd2d5a48f"
SYSTEM = "Choose the best answer from the listed options. Return only its option letter."
PROTOCOL = "expanded_constrained_choice_v1"
EXPECTED = {"options_only": 500, "wrong_image": 500, "sighted": 750, "text_only": 750}


def frozen_tasks(path):
    data = path.read_bytes()
    rows = json.loads(data)
    counts = Counter(row["condition"] for row in rows)
    if counts != EXPECTED or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Unexpected counts or duplicate request IDs in frozen manifest.")
    for dataset in experiment.review.COHORTS:
        per = Counter(row["condition"] for row in rows if row["item"]["dataset"] == dataset)
        if per != {name: count // 5 for name, count in EXPECTED.items()}:
            raise ValueError(f"Unexpected cohort counts for {dataset}.")
    return rows, hashlib.sha256(data).hexdigest()


def response_messages(task):
    item = task["item"]
    cfg = task["config"]
    condition = task["condition"]
    choices = item["choices"]
    options = "\n".join(f"{letter}. {label}" for letter, label in choices.items())
    user = f"Options:\n{options}"
    if condition != "options_only":
        user = f"Question:\n{item['question']}\n\n{user}"
    content = [{"type": "text", "text": user}]
    if condition in {"sighted", "wrong_image"}:
        path = task["donor"] if condition == "wrong_image" else item["path"]
        images = benchmark.load_images(path, item["mode"], item["required"], cfg)
        if not images:
            raise OSError("No image inputs for the frozen request.")
        for img in images:
            label = getattr(img, "phase_label", "")
            if label:
                content.append({"type": "text", "text": f"[Phase: {label}]"})
            for value in benchmark.encode_images([img], cfg.get("image_grid_split", 1)):
                content.append({"type": "image_url", "image_url": {"url": value, "detail": "auto"}})
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": content}]


def predict(client, task):
    try:
        messages = response_messages(task)
    except Exception as exc:
        return {"status": "execution_error", "error_type": type(exc).__name__, "stage": "image_input"}
    choices = list(task["item"]["choices"])
    try:
        result = client.chat.completions.create(
            model=MODEL, messages=messages, temperature=0, max_tokens=8,
            extra_body={"structured_outputs": {"choice": choices}},
        )
    except Exception as exc:
        return {"status": "execution_error", "error_type": type(exc).__name__, "stage": "inference",
                "http_status": getattr(exc, "status_code", None)}
    first = result.choices[0] if result.choices else None
    answer = (first.message.content or "").strip() if first else ""
    return {"status": "scored" if answer in choices else "invalid_answer",
            "prediction": answer if answer in choices else "",
            "finish_reason": first.finish_reason if first else None,
            "prompt_tokens": result.usage.prompt_tokens if result.usage else None,
            "completion_tokens": result.usage.completion_tokens if result.usage else None}


def checkpoint(manifest_hash):
    db = sqlite3.connect(OUTPUT / "expanded_checkpoint.sqlite3")
    db.execute("CREATE TABLE IF NOT EXISTS metadata (name TEXT PRIMARY KEY, value TEXT NOT NULL)")
    db.execute("CREATE TABLE IF NOT EXISTS results (id TEXT PRIMARY KEY, outcome TEXT NOT NULL)")
    expected = {"manifest_sha256": manifest_hash, "protocol": PROTOCOL, "weights": WEIGHTS,
                "model": MODEL, "endpoint": ENDPOINT}
    current = dict(db.execute("SELECT name, value FROM metadata"))
    if current and current != expected:
        raise ValueError("Checkpoint belongs to a different run.")
    with db:
        db.executemany("INSERT OR IGNORE INTO metadata VALUES (?, ?)", expected.items())
    return db


def read_results(db):
    return {item: json.loads(raw) for item, raw in db.execute("SELECT id, outcome FROM results")}


def finished(outcome):
    return outcome.get("status") in {"scored", "invalid_answer"}


def run(tasks, manifest_hash, workers, smoke):
    db = checkpoint(manifest_hash)
    rows = read_results(db)
    pending = [task for task in tasks if not finished(rows.get(task["id"], {}))]
    if smoke:
        candidates = {}
        for task in pending:
            candidates.setdefault((task["item"]["dataset"], task["condition"]), task)
        pending = list(candidates.values())
    if not pending:
        print("No pending requests.", flush=True)
        return
    limits = httpx.Limits(max_connections=workers + 2, max_keepalive_connections=workers + 2)
    with httpx.Client(trust_env=False, limits=limits, timeout=180) as transport:
        with benchmark.OpenAI(base_url=ENDPOINT, api_key="EMPTY", http_client=transport, max_retries=1) as client:
            if MODEL not in {m.id for m in client.models.list().data}:
                raise RuntimeError("Expected local model is unavailable.")
            with ThreadPoolExecutor(max_workers=workers) as pool:
                jobs = {pool.submit(predict, client, task): task for task in pending}
                for count, future in enumerate(as_completed(jobs), 1):
                    task = jobs[future]
                    outcome = future.result()
                    rows[task["id"]] = outcome
                    with db:
                        db.execute("INSERT OR REPLACE INTO results VALUES (?, ?)",
                                   (task["id"], json.dumps(outcome)))
                    if not finished(outcome):
                        print(task["id"], outcome, flush=True)
                    if count % 25 == 0 or count == len(pending):
                        print(f"Recorded {count}/{len(pending)} requests this pass", flush=True)
    missing = sum(not finished(rows.get(task["id"], {})) for task in pending)
    if missing:
        raise SystemExit(f"{missing} selected requests have execution errors. Use the same checkpoint to retry.")


def cluster(task):
    item = task["item"]
    return experiment.fingerprint((item["dataset"], item["patient_key"]))


def summarize(tasks, manifest_hash):
    db = checkpoint(manifest_hash)
    results = read_results(db)
    pending = [t for t in tasks if not finished(results.get(t["id"], {}))]
    if pending:
        raise SystemExit(f"Refusing to finalize with {len(pending)} missing or failed requests.")
    rows, controls, paired = [], defaultdict(list), defaultdict(dict)
    for task in tasks:
        item = task["item"]
        dataset, kind, condition = item["dataset"], item["type"], task["condition"]
        result = results[task["id"]]
        correct = int(result.get("prediction") == item["answer"])
        reference = item["answer"]
        rows.append({"request_id": task["id"], "dataset": dataset, "question_type": kind, "condition": condition,
                     "cluster_key": cluster(task), "reference_letter": reference,
                     **result, "original_reference_match": correct})
        paired[task["id"].rsplit("-", 1)[0]][condition] = rows[-1]
        for grouping in ((dataset, kind), (dataset, "all"), ("all", "all")):
            controls[(*grouping, condition)].append(rows[-1])
    aggregate = []
    for (dataset, kind, condition), group in sorted(controls.items()):
        for metric in ("original_reference_match", "invalid_output"):
            values = [(r["cluster_key"], r["original_reference_match"] if metric == "original_reference_match"
                       else int(r["status"] == "invalid_answer")) for r in group]
            aggregate.append({"dataset": dataset, "question_type": kind, "condition": condition,
                              "metric": metric, "count": sum(x[1] for x in values),
                              **experiment.cluster_stats(values)})
    comparisons = defaultdict(list)
    for item in paired.values():
        for condition, reference in (("wrong_image", "sighted"), ("wrong_image", "text_only"),
                                     ("options_only", "sighted"), ("options_only", "text_only"),
                                     ("sighted", "text_only")):
            if not {condition, reference} <= item.keys():
                continue
            current, ref = item[condition], item[reference]
            for dataset, kind in ((current["dataset"], current["question_type"]),
                                  (current["dataset"], "all"), ("all", "all")):
                comparisons[dataset, kind, condition, reference].append((current, ref))
    paired_rows = []
    for (dataset, kind, condition, reference), group in sorted(comparisons.items()):
        delta = [(a["cluster_key"], a["original_reference_match"] - b["original_reference_match"]) for a,b in group]
        paired_rows.append({"dataset": dataset, "question_type": kind, "condition": condition,
                            "compared_with": reference,
                            "condition_matches": sum(a["original_reference_match"] for a,_ in group),
                            "comparison_matches": sum(b["original_reference_match"] for _,b in group),
                            "changed_answer": sum(a["status"] == b["status"] == "scored"
                                                  and a["prediction"] != b["prediction"] for a,b in group),
                            "both_correct": sum(a["original_reference_match"] == b["original_reference_match"] == 1
                                                for a,b in group),
                            "both_wrong": sum(a["original_reference_match"] == b["original_reference_match"] == 0
                                              for a,b in group),
                            "condition_only_correct": sum(v == 1 for _,v in delta),
                            "comparison_only_correct": sum(v == -1 for _,v in delta),
                            **experiment.cluster_stats(delta)})
    experiment.csv_write(OUTPUT / "expanded_predictions.csv", rows)
    experiment.csv_write(OUTPUT / "expanded_accuracy.csv", aggregate)
    experiment.csv_write(OUTPUT / "expanded_paired_contrasts.csv", paired_rows)
    experiment.write_json(OUTPUT / "expanded_run_provenance.json", {
        "protocol": PROTOCOL, "model": MODEL, "snapshot": WEIGHTS, "endpoint": ENDPOINT,
        "manifest_sha256": manifest_hash, "conditions": EXPECTED, "temperature": 0,
        "runtime_image": "vllm/vllm-openai:v0.30.0-sm86",
        "runtime_image_id": "sha256:4aaabedf3e8eed59c3177ab20d023faa2f37f0372617153002f2e18c6fe9a3a2",
        "gpus": [4, 5, 6, 7], "tensor_parallel_size": 4,
        "max_tokens": 8, "output_constraint": "one supplied option letter via vLLM structured_outputs.choice",
        "system_prompt": SYSTEM, "bootstrap": "2000 samples at anchor-patient level, seed 42",
        "wrong_image_outcome": "matches original question reference letter",
        "invalid_count": sum(r["status"] == "invalid_answer" for r in rows),
    })
    write_report(aggregate, paired_rows, manifest_hash)
    print(f"Finalized {len(rows)} request outcomes, {len(aggregate)} accuracy rows, "
          f"and {len(paired_rows)} paired comparisons.", flush=True)


def write_report(aggregate, paired_rows, digest):
    by_key = {(row["dataset"], row["condition"], row["metric"]): row for row in aggregate
              if row["question_type"] == "all"}
    populations = list(experiment.review.COHORTS.items()) + [("all", ("Pooled", None))]
    lines = [
        "# Expanded MedGemma 27B controls",
        "",
        "The expanded replication covers five cohorts and 2,500 planned requests.",
        "Each cohort has 100 wrong-image, 100 options-only, 150 sighted, and 150 text-only requests.",
        "Every condition uses the same local checkpoint, decoding settings, and output constraint.",
        "The response space is limited to the source options, including an indeterminate option when supplied.",
        "Models return one supplied option letter. The options-only prompt contains only the options.",
        "The same question and options are used for the sighted, wrong-image, and text-only conditions.",
        "Image inputs retain the phase labels supplied by the benchmark image loader.",
        "Wrong-image scores measure agreement with the original reference.",
        "",
        f"Frozen manifest SHA-256 · `{digest}`",
        "",
        "## Original-reference matches",
        "",
        "| Cohort | Sighted | Text-only | Wrong image | Options only | Invalid outputs |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    conditions = ("sighted", "text_only", "wrong_image", "options_only")
    for dataset, (label, _) in populations:
        cells = [by_key[dataset, condition, "original_reference_match"] for condition in conditions]
        counts = [f"{row['count']}/{row['n']}" for row in cells]
        invalid = sum(by_key[dataset, condition, "invalid_output"]["count"] for condition in conditions)
        lines.append("| " + " | ".join([label, *counts, str(invalid)]) + " |")
    lines.extend([
        "",
        "The columns use their own planned sets. The paired contrasts below use only the same items in both arms.",
        "",
        "## Same-item paired contrasts",
        "",
        "| Cohort | Contrast | N | Condition match | Comparison match | Difference in percentage points (95% CI) |",
        "|---|---|---:|---:|---:|---:|",
    ])
    labels = {key: label for key, (label, _) in populations}
    for row in paired_rows:
        if row["question_type"] != "all":
            continue
        name = f"{row['condition'].replace('_', ' ')} vs {row['compared_with'].replace('_', ' ')}"
        effect = f"{row['estimate']*100:+.1f} [{row['ci_low']*100:+.1f}, {row['ci_high']*100:+.1f}]"
        lines.append(f"| {labels[row['dataset']]} | {name} | {row['n']} | {row['condition_matches']} | "
                     f"{row['comparison_matches']} | {effect} |")
    lines.extend([
        "",
        "Intervals use 2,000 bootstrap resamples of anchor patients. Pooled estimates are descriptive.",
        "Both-correct, both-wrong, direction-of-change, and invalid-output counts are in the CSV tables.",
        "The local outputs for this replication were produced with constrained decoding. "
        "Tables for the earlier pilot remain separate.",
        "",
    ])
    (OUTPUT / "expanded_results_20261124.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["smoke", "run", "summarize"])
    parser.add_argument("--manifest", type=Path, default=OUTPUT / "matched_control_requests.json")
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    os.umask(0o077)
    rows, digest = frozen_tasks(args.manifest)
    if args.command == "summarize":
        summarize(rows, digest)
    else:
        run(rows, digest, args.workers, args.command == "smoke")


if __name__ == "__main__":
    main()
