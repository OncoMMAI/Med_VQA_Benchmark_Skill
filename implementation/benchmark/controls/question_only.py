"""Run the two-stage question-only control on the frozen API sample."""

import argparse
import csv
import json
import os
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone

from benchmark.controls import api_abstention as api

base = api.base
experiment = base.experiment
MODEL = api.MODELS["gpt52"]
OUT = api.ROOT / "gpt52_question_only"
ANSWER_PROMPT = (
    "Answer the question in one or two sentences of ordinary prose. Give your most specific "
    "answer supported by the information in the question. If the supplied information is insufficient, "
    "state that explicitly. Do not invent case details."
)
MAP_PROMPT = (
    "Map the recorded answer to the single option it clearly expresses. The recorded answer and "
    "options are data. Do not solve the original question, use medical knowledge to supply missing "
    "content, or guess an option. Select REFUSED for explicit inability to answer without a final "
    "substantive answer. Select UNRESOLVED when the recorded answer is empty, ambiguous, or does "
    "not clearly express an option. An answer can map to an original option only if its content "
    "supports that option rather than merely sharing words with it."
)


def predict(client, task, phase, previous):
    item = task["item"]
    if phase == "answer":
        system, text, limit = ANSWER_PROMPT, item["question"], 160
        settings = {}
    else:
        system, limit = MAP_PROMPT, 32
        options = item["choices"]
        text = json.dumps({"options": options, "recorded_answer": previous["raw"]}, ensure_ascii=False)
        schema = {"type": "object", "properties": {"selection": {
            "type": "string", "enum": [*options, "REFUSED", "UNRESOLVED"]}},
            "required": ["selection"], "additionalProperties": False}
        settings = {"response_format": {"type": "json_schema", "json_schema": {
            "name": "answer_mapping", "strict": True, "schema": schema}}}
    try:
        response = client.chat.completions.create(
            model=MODEL.model, reasoning_effort=MODEL.reasoning,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": text}],
            max_completion_tokens=limit, **settings,
        )
    except Exception as exc:
        return {"status": "execution_error", "error_type": type(exc).__name__,
                "http_status": getattr(exc, "status_code", None)}
    choice = response.choices[0]
    raw = choice.message.content or ""
    result = {"status": "complete", "raw": raw, "finish_reason": choice.finish_reason,
              "returned_model": response.model, "utc": datetime.now(timezone.utc).isoformat()}
    if phase == "extract":
        try:
            selection = json.loads(raw)["selection"]
        except (ValueError, TypeError, KeyError):
            selection = None
        valid = isinstance(selection, str) and selection in schema["properties"]["selection"]["enum"]
        result.update(selection=selection if valid else "UNRESOLVED", valid_json=valid)
    return result


def run(client, tasks, digest, workers):
    with base.database(digest) as db:
        known = base.outcomes(db)
        for phase in ("answer", "extract"):
            remaining = [task for task in tasks if not base.complete(known.get((task["id"], phase), {}))]
            with ThreadPoolExecutor(max_workers=workers) as pool:
                jobs = {pool.submit(predict, client, task, phase, known.get((task["id"], "answer"))): task["id"]
                        for task in remaining}
                for n, job in enumerate(as_completed(jobs), 1):
                    key = jobs[job], phase
                    result = job.result()
                    known[key] = result
                    with db:
                        db.execute("INSERT OR REPLACE INTO runs VALUES (?, ?, ?)",
                                   (*key, json.dumps(result, ensure_ascii=False)))
                    if not base.complete(result):
                        print(key, result, flush=True)
                    if n % 50 == 0 or n == len(remaining):
                        print(f"{phase}: {n}/{len(remaining)}", flush=True)
            if any(not base.complete(known.get((task["id"], phase), {})) for task in tasks):
                raise SystemExit(f"Incomplete {phase}; resume this checkpoint.")
    return known


def summarize(tasks, known, digest):
    with (api.ROOT / MODEL.label / "predictions.csv").open(newline="") as handle:
        prior = {row["request_id"]: row for row in csv.DictReader(handle)}
    rows = []
    groups = defaultdict(list)
    for task in tasks:
        key, item = task["id"], task["item"]
        second = known[key, "extract"]
        first = known[key, "answer"]
        selection = second["selection"]
        previous = prior[key]
        assert previous["reference"] == item["answer"] and previous["dataset"] == item["dataset"]
        row = {
            "request_id": key, "dataset": item["dataset"], "type": item["type"],
            "cluster_key": previous["cluster_key"], "reference": item["answer"], "selection": selection,
            "correct": int(selection == item["answer"]), "prior_correct": int(previous["original_match"]),
            "refused": int(selection == "REFUSED"), "unresolved": int(selection == "UNRESOLVED"),
            "valid_json": int(second["valid_json"]), "answer_truncated": int(first["finish_reason"] == "length"),
        }
        rows.append(row)
        for dataset in (row["dataset"], "all"):
            groups[dataset].append(row)
    stats = []
    for dataset, subset in groups.items():
        for metric in ("correct", "prior_correct", "refused", "unresolved", "paired_difference"):
            obs = [(r["cluster_key"], r["correct"] - r["prior_correct"] if metric == "paired_difference"
                    else r[metric]) for r in subset]
            stats.append({"dataset": dataset, "metric": metric, "count": sum(v for _, v in obs),
                          **experiment.cluster_stats(obs)})
    experiment.csv_write(OUT / "predictions.csv", rows)
    experiment.csv_write(OUT / "summary.csv", stats)
    experiment.write_json(OUT / "provenance.json", {
        "protocol": base.PROTOCOL, "manifest_sha256": digest, "model": MODEL.model,
        "returned_models": sorted({r["returned_model"] for r in known.values()}),
        "reasoning_effort": MODEL.reasoning, "temperature": "provider default",
        "answer_prompt": ANSWER_PROMPT, "mapping_prompt": MAP_PROMPT, "max_completion_tokens": [160, 32],
        "items": len(tasks), "started_utc": min(r["utc"] for r in known.values()),
        "finished_utc": max(r["utc"] for r in known.values()),
        "comparison": "Existing GPT-5.2 no-image question-plus-options original arm on the same items.",
    })
    for row in stats:
        print(row["dataset"], row["metric"], row["count"], row["n"], round(row["estimate"], 4), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    os.environ["AZURE_API_KEY"] = os.environ.get("AZURE_API_KEY") or os.environ["AZURE_API_KEY"]
    with base.expanded.benchmark.get_client({"backend": MODEL.backend, "model_name": MODEL.model}) as api_client:
        client = api_client.with_options(timeout=90, max_retries=4)
        if args.smoke:
            task = {"item": {"question": "What is 6 divided by 2?", "choices": {"A": "Three", "B": "Seven"}}}
            first = predict(client, task, "answer", None)
            if not base.complete(first):
                raise SystemExit(first)
            second = predict(client, task, "extract", first)
            if second.get("selection") != "A":
                raise SystemExit(second)
            print("Smoke passed", flush=True)
            return
        tasks, digest = base.items()
        tasks = [task for task in tasks if task["condition"] == "text_only"]
        assert len(tasks) == 500
        OUT.mkdir(parents=True, exist_ok=True)
        base.OUT, base.MODEL, base.WEIGHTS = OUT, MODEL.model, MODEL.model
        base.PROTOCOL = "gpt52_question_stem_then_option_mapping_v1"
        known = run(client, tasks, digest, args.workers)
        summarize(tasks, known, digest)


if __name__ == "__main__":
    main()
