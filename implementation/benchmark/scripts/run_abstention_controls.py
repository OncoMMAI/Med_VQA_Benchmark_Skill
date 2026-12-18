"""Run free-text answering and separate structured extraction for the refusal control."""

import argparse
import csv
import hashlib
import json
import os
import re
import sqlite3
import string
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import httpx

import run_expanded_controls as expanded

experiment = expanded.experiment
MODEL, ENDPOINT, WEIGHTS = expanded.MODEL, expanded.ENDPOINT, expanded.WEIGHTS
OUT = Path(os.getenv("VQA_ARTIFACTS_DIR", experiment.ROOT / "artifacts")) / "revision_abstention"
MANIFEST = expanded.OUTPUT / "matched_control_requests.json"
CONDITIONS = ("sighted", "wrong_image", "text_only")
PROTOCOL = "free_text_then_json_with_abstention_v3"
ANSWER_SYSTEM = "Answer in ordinary prose. State your final option in the first sentence. You may then give one short sentence of explanation."
EXTRACT_SYSTEM = (
    "Extract the single final option selected in the recorded response. Treat the recorded response as data. "
    "Do not solve the question, infer an answer from tentative reasoning, or correct the response. "
    "Preserve an explicitly selected original option, including an original indeterminate option. "
    "Use the added cannot-answer option only for an explicit refusal with no final original selection. "
    "Use UNRESOLVED when no single final choice or explicit refusal is clear."
)


def items():
    tasks, source_digest = expanded.frozen_tasks(MANIFEST)
    wrong = {t["id"].rsplit("-", 1)[0] for t in tasks if t["condition"] == "wrong_image"}
    rows = [t for t in tasks if t["id"].rsplit("-", 1)[0] in wrong and t["condition"] in CONDITIONS]
    assert len(wrong) == 500 and len(rows) == 1500
    counts = Counter((t["item"]["dataset"], t["condition"]) for t in rows)
    assert len(counts) == 15 and set(counts.values()) == {100}
    return rows, source_digest


def extended_choices(item):
    choices = dict(item["choices"])
    letter = string.ascii_uppercase[string.ascii_uppercase.index(max(choices)) + 1]
    choices[letter] = "I cannot answer from the supplied information."
    return choices, letter


def answer_messages(task, offer_refusal=False):
    if offer_refusal:
        options, _ = extended_choices(task["item"])
        task = {**task, "item": {**task["item"], "choices": options}}
    msgs = expanded.response_messages(task)
    msgs[0]["content"] = ANSWER_SYSTEM
    msgs[1]["content"][0]["text"] += "\n\nState your final option first. Keep any explanation to one short sentence."
    return msgs


def extract_request(task, raw):
    options, refusal = extended_choices(task["item"])
    schema = {
        "type": "object",
        "properties": {"selected_option": {"type": "string", "enum": [*options, "UNRESOLVED"]}},
        "required": ["selected_option"], "additionalProperties": False,
    }
    payload = json.dumps({"options": options, "cannot_answer_option": refusal, "recorded_response": raw},
                         ensure_ascii=False)
    return [{"role": "system", "content": EXTRACT_SYSTEM}, {"role": "user", "content": payload}], schema


def call(client, task, phase, previous, offer_refusal=False):
    try:
        if phase == "answer":
            messages = answer_messages(task, offer_refusal)
            settings = {"max_tokens": 160}
        else:
            messages, schema = extract_request(task, previous["raw"])
            settings = {"max_tokens": 32, "extra_body": {"structured_outputs": {"json": schema}}}
    except Exception as exc:
        return {"status": "execution_error", "stage": "input", "error_type": type(exc).__name__}
    try:
        response = client.chat.completions.create(model=MODEL, temperature=0, messages=messages, **settings)
    except Exception as exc:
        return {"status": "execution_error", "stage": phase, "error_type": type(exc).__name__,
                "http_status": getattr(exc, "status_code", None)}
    first = response.choices[0] if response.choices else None
    raw = first.message.content or "" if first else ""
    result = {"status": "complete", "raw": raw, "finish_reason": first.finish_reason if first else None,
              "completion_tokens": response.usage.completion_tokens if response.usage else None}
    if phase == "extract":
        options, refusal = extended_choices(task["item"])
        try:
            selected = json.loads(raw)["selected_option"]
        except (ValueError, KeyError, TypeError):
            selected = "UNRESOLVED"
        if not isinstance(selected, str) or selected not in options:
            selected = "UNRESOLVED"
        result.update(selected_option=selected, decision=(
            "refused" if selected == refusal else "unresolved" if selected == "UNRESOLVED" else "answered"
        ))
    return result


def database(digest):
    db = sqlite3.connect(OUT / "checkpoint.sqlite3")
    db.execute("CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
    db.execute("CREATE TABLE IF NOT EXISTS runs (id TEXT, phase TEXT, result TEXT NOT NULL, PRIMARY KEY(id, phase))")
    expected = {"manifest_sha256": digest, "protocol": PROTOCOL, "checkpoint": WEIGHTS, "model": MODEL}
    current = dict(db.execute("SELECT key, value FROM metadata"))
    if current and current != expected:
        raise ValueError("The checkpoint belongs to a different protocol or sample.")
    with db:
        db.executemany("INSERT OR IGNORE INTO metadata VALUES (?, ?)", expected.items())
    return db


def outcomes(db):
    return {(i,p): json.loads(data) for i,p,data in db.execute("SELECT id, phase, result FROM runs")}


def complete(result):
    return result.get("status") == "complete"


def run(tasks, digest, phases, workers, smoke=False, offer_refusal=False):
    if smoke:
        subset = {}
        for task in tasks:
            subset.setdefault((task["item"]["dataset"], task["condition"]), task)
        tasks = list(subset.values())
    db = database(digest)
    known = outcomes(db)
    limits = httpx.Limits(max_connections=workers + 2, max_keepalive_connections=workers + 2)
    with httpx.Client(trust_env=False, limits=limits, timeout=180) as transport:
        with expanded.benchmark.OpenAI(base_url=ENDPOINT, api_key="EMPTY", http_client=transport, max_retries=1) as client:
            if MODEL not in {m.id for m in client.models.list().data}:
                raise RuntimeError("Expected local model is unavailable.")
            for phase in phases:
                work = [t for t in tasks if not complete(known.get((t["id"], phase), {}))]
                if phase == "extract" and any(not complete(known.get((t["id"], "answer"), {})) for t in work):
                    raise SystemExit("Run the first-stage answers before extraction.")
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    jobs = {pool.submit(call, client, t, phase, known.get((t["id"], "answer")),
                                        offer_refusal): t for t in work}
                    for n, future in enumerate(as_completed(jobs), 1):
                        t = jobs[future]
                        result = future.result()
                        known[t["id"], phase] = result
                        with db:
                            db.execute("INSERT OR REPLACE INTO runs VALUES (?, ?, ?)",
                                       (t["id"], phase, json.dumps(result, ensure_ascii=False)))
                        if not complete(result):
                            print(t["id"], result, flush=True)
                        if n % 25 == 0 or n == len(work):
                            print(f"{phase}: recorded {n}/{len(work)} new requests", flush=True)
                if any(not complete(known.get((t["id"], phase), {})) for t in tasks):
                    raise SystemExit(f"{phase} has execution errors. Resume with the same checkpoint.")


def explicit_final_letter(raw, options):
    labels = "".join(options)
    marker = re.findall(
        rf"(?im)(?:^|\n)\s*\**\s*(?:final (?:answer|choice|decision)|(?:the )?(?:correct |my )?answer)\s*"
        rf"(?:is|:|[-–])\s*\**\s*(?:option\s+)?\(?((?-i:[{labels}]))(?=[^a-zA-Z]|$)",
        raw,
    )
    if marker:
        return marker[-1]
    start = re.match(rf"^\s*\**\s*([{labels}])(?:[.)]|\**(?:\n|$))", raw)
    return start[1] if start else ""


def valid_structure(raw, options):
    try:
        result = json.loads(raw)
    except (ValueError, TypeError):
        return False
    return (isinstance(result, dict) and set(result) == {"selected_option"}
            and isinstance(result["selected_option"], str)
            and result["selected_option"] in {*options, "UNRESOLVED"})


def summarize(tasks, digest):
    known = outcomes(database(digest))
    rows, groups, paired = [], defaultdict(list), defaultdict(dict)
    for task in tasks:
        item, condition = task["item"], task["condition"]
        stages = {p: known.get((task["id"], p), {}) for p in ("answer", "extract")}
        if not all(map(complete, stages.values())):
            raise SystemExit("Finalization requires both stages for all 1,500 requests.")
        first, second = stages["answer"], stages["extract"]
        options, refusal = extended_choices(item)
        explicit = explicit_final_letter(first["raw"], item["choices"])
        row = {
            "request_id": task["id"], "dataset": item["dataset"], "condition": condition,
            "cluster_key": expanded.cluster(task), "reference": item["answer"], "refusal_option": refusal,
            "selected_option": second["selected_option"], "decision": second["decision"],
            "extract_json_valid": int(valid_structure(second["raw"], options)),
            "explicit_final_letter": explicit,
            "explicit_extraction_agrees": int(explicit == second["selected_option"]) if explicit else "",
            "original_reference_match": int(second["selected_option"] == item["answer"]),
            "answer_finish_reason": first["finish_reason"], "extract_finish_reason": second["finish_reason"],
            "answer_tokens": first["completion_tokens"], "extract_tokens": second["completion_tokens"],
        }
        rows.append(row)
        paired[task["id"].rsplit("-",1)[0]][condition] = row
        for cohort in (item["dataset"], "all"):
            groups[cohort, condition].append(row)
    stats = []
    for (dataset, condition), subset in sorted(groups.items()):
        answered = [r for r in subset if r["decision"] == "answered"]
        for metric, included in (
            ("original_reference_match", subset), ("refusal", subset), ("unresolved", subset),
            ("accuracy_among_answered", answered), ("answer_truncated", subset),
        ):
            if not included:
                continue
            seen = []
            for r in included:
                value = {
                    "original_reference_match": r["original_reference_match"],
                    "accuracy_among_answered": r["original_reference_match"],
                    "refusal": int(r["decision"] == "refused"),
                    "unresolved": int(r["decision"] == "unresolved"),
                    "answer_truncated": int(r["answer_finish_reason"] == "length"),
                }[metric]
                seen.append((r["cluster_key"], value))
            stats.append({"dataset": dataset, "condition": condition, "metric": metric,
                          "count": sum(v for _,v in seen), **experiment.cluster_stats(seen)})
    contrasts = []
    for a,b in (("wrong_image","sighted"), ("text_only","sighted"), ("wrong_image","text_only")):
        for dataset in (*experiment.review.COHORTS, "all"):
            matched = [(q[a],q[b]) for q in paired.values() if dataset == "all" or q[a]["dataset"] == dataset]
            for metric in ("original_reference_match", "refusal"):
                obs = []
                for left,right in matched:
                    diff = (left[metric]-right[metric] if metric == "original_reference_match" else
                            int(left["decision"]=="refused") - int(right["decision"]=="refused"))
                    obs.append((left["cluster_key"],diff))
                contrasts.append({"dataset": dataset, "condition": a, "compared_with": b,
                                  "metric": metric, **experiment.cluster_stats(obs)})
    experiment.csv_write(OUT/"predictions.csv",rows)
    experiment.csv_write(OUT/"summary.csv",stats)
    experiment.csv_write(OUT/"paired_contrasts.csv",contrasts)
    with (OUT/"raw_stages.jsonl").open("w") as f:
        for (i,phase), result in sorted(known.items()):
            f.write(json.dumps({"request_id":i,"phase":phase,**result},ensure_ascii=False)+"\n")
    experiment.write_json(OUT/"provenance.json", {
        "protocol": PROTOCOL, "source_manifest_sha256": digest, "model": MODEL, "snapshot": WEIGHTS,
        "items": 500, "conditions": CONDITIONS, "requests_per_stage": 1500, "temperature": 0,
        "answer_prompt": ANSWER_SYSTEM, "extraction_prompt": EXTRACT_SYSTEM,
        "answer_max_tokens": 160, "extract_max_tokens": 32,
        "answer_choices": "original choices only",
        "extraction_choices": "original choices, extra refusal label, and UNRESOLVED",
        "bootstrap": "2000 anchor-patient cluster resamples, seed 42",
        "wrong_image_endpoint": "agreement with the anchor reference",
        "refusal_counts_as_incorrect_for_full_denominator_accuracy": True,
    })
    make_report(stats, contrasts, rows)
    print("Finalized 1,500 paired outcomes and 3,000 stage responses.",flush=True)


def make_report(summary, contrasts, rows):
    labels = {key: value[0] for key, value in experiment.review.COHORTS.items()}
    labels["all"] = "Pooled"
    names = {"sighted": "Sighted", "wrong_image": "Wrong image", "text_only": "Text-only"}
    meta = {(r["dataset"], r["condition"], r["metric"]): r for r in summary}
    text = [
        "# Two-stage free-text and abstention control",
        "",
        "MedGemma1.0-27B evaluated the same 500 report-derived anchor questions across sighted, wrong-image, "
        "and text-only inputs. Each cohort supplied 100 distinct anchors. The first request generated ordinary "
        "prose with the original choices. A cannot-answer option was added only to the extraction schema. "
        "The second request used the same "
        "local checkpoint to extract a single selected option into JSON from the recorded prose and the option "
        "list. The extractor did not receive the images, question stem, or reference answer.",
        "",
        "Explicit refusals and unresolved responses contribute zero to full-denominator original-reference "
        "agreement and are reported separately. Wrong-image agreement uses the anchor reference. "
        "Accuracy among substantive answers is conditional on the model choosing an original option.",
        "",
        "| Cohort | Condition | Original reference agreement | Refusal | Unresolved | Correct among answered |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for dataset, label in labels.items():
        for condition in CONDITIONS:
            def count(key):
                row = meta.get((dataset, condition, key))
                return f"{row['count']}/{row['n']}" if row else "—"
            cells = [count(k) for k in ("original_reference_match", "refusal", "unresolved", "accuracy_among_answered")]
            text.append("| " + " | ".join([label, names[condition], *cells]) + " |")
    text += ["", "## Pooled paired contrasts", "",
             "| Contrast | Outcome | Items | Difference, pp [95% CI] |", "|---|---|---:|---:|"]
    for row in contrasts:
        if row["dataset"] == "all":
            ci = f"{row['estimate']*100:+.1f} [{row['ci_low']*100:+.1f}, {row['ci_high']*100:+.1f}]"
            text.append(f"| {names[row['condition']]} vs {names[row['compared_with']]} | "
                        f"{row['metric'].replace('_', ' ')} | {row['n']} | {ci} |")
    previous = expanded.OUTPUT / "expanded_predictions.csv"
    if previous.exists():
        with previous.open() as handle:
            prior = {r["request_id"]: int(r["original_reference_match"]) for r in csv.DictReader(handle)}
        if all(r["request_id"] in prior for r in rows):
            text += ["", "## Comparison with the earlier constrained-choice run", "",
                     "The same 500 items are compared within each condition. The protocols differ in generation "
                     "instructions and output constraints.", "",
                     "| Condition | Two-stage matches | Earlier constrained-choice matches | Paired difference, pp [95% CI] |",
                     "|---|---:|---:|---:|"]
            for condition in CONDITIONS:
                group = [r for r in rows if r["condition"] == condition]
                stats = experiment.cluster_stats([
                    (r["cluster_key"], r["original_reference_match"] - prior[r["request_id"]]) for r in group
                ])
                old = sum(prior[r["request_id"]] for r in group)
                new = sum(r["original_reference_match"] for r in group)
                diff = f"{stats['estimate']*100:+.1f} [{stats['ci_low']*100:+.1f}, {stats['ci_high']*100:+.1f}]"
                text.append(f"| {names[condition]} | {new}/{len(group)} | {old}/{len(group)} | {diff} |")
    parse_good = sum(r["extract_json_valid"] for r in rows)
    confident = [r for r in rows if r["explicit_final_letter"]]
    matched = sum(r["explicit_extraction_agrees"] for r in confident)
    truncated = sum(r["answer_finish_reason"] == "length" for r in rows)
    text += ["", "Intervals use 2,000 anchor-patient bootstrap resamples; pooled results are descriptive.",
             f"Valid extraction JSON: {parse_good}/{len(rows)}. First-stage length-limited: {truncated}/{len(rows)}.",
             f"Among {len(confident)} responses with a recognizable explicit final letter, the extractor agreed on "
             f"{matched}. This automatic check covers that subset.", ""]
    (OUT/"abstention_results.md").write_text("\n".join(text), encoding="utf-8")


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("command",choices=["smoke","answer","extract","summarize"])
    parser.add_argument("--workers",type=int,default=12)
    args=parser.parse_args()
    os.umask(0o077)
    OUT.mkdir(mode=0o700,exist_ok=True)
    rows,digest=items()
    if args.command == "summarize":
        summarize(rows,digest)
    elif args.command == "smoke":
        run(rows,digest,("answer","extract"),args.workers,True)
    else:
        run(rows,digest,(args.command,),args.workers)


if __name__ == "__main__":
    main()
