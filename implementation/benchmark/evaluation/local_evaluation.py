"""Resume full Type 1 local-model evaluation on the bank and its screened subset."""

import argparse
import csv
import fcntl
import os
import sqlite3
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from benchmark.evaluation import paired_evaluation as exp

OUT = Path(os.getenv("VQA_ARTIFACTS_DIR", exp.ROOT / "artifacts")) / "type1_full_local"
RISK = Path(os.getenv("VQA_ARTIFACTS_DIR", exp.ROOT / "artifacts")) / "filter_risk_full/item_risk_scores.csv"
MODELS = {
    "gemma4": (os.getenv("VQA_MODEL_GEMMA4", "gemma4"), 18004),
    "gemma27": (os.getenv("VQA_MODEL_GEMMA27", "gemma27"), 18003),
    "qwen3": (os.getenv("VQA_MODEL_QWEN", "qwen"), 8003),
}
IMAGE_RECOVERY_COHORTS = {"brain_mri_new", "lung_ct"}


def prepare(model):
    with RISK.open(newline="") as handle:
        risks = {(r["dataset"], r["item_key"]): r
                 for r in csv.DictReader(handle) if r["type"] == "general"}
    planned = []
    for cohort, (_, folder) in exp.review.COHORTS.items():
        bank = exp.read_bank(cohort, "general")
        for arm in ("standard", "blind"):
            source = exp.result_file(cohort, "general", model, arm)
            source_config = exp.ROOT / "benchmark" / "config" / folder / f"config_{folder}_{model}_general.yaml"
            if source.is_file():
                matched, _, cfg, _, declared = exp.index_result(cohort, "general", model, arm, bank)
            else:
                matched = {}
                cfg = exp.run_config(exp.benchmark.load_config(source_config))
                declared = {}
            name, port = MODELS[model]
            aliases = {name}
            if model == "qwen3":
                aliases.add("qwen")
            if declared.get("model_name", name) not in aliases:
                raise ValueError(f"Unexpected historical model for {cohort} {arm} {model}")
            if cfg.get("stream"):
                raise ValueError(f"Streaming run needs a separate provenance review for {cohort} {arm} {model}")
            cfg |= {"backend": "vllm", "model_name": name, "llm_port": port}
            for key, (patient, question, case) in bank.items():
                item = exp.fingerprint(key)
                risk = risks[cohort, item]
                if arm == "standard" and risk["inventory_unavailable"].lower() == "true":
                    continue
                old = matched.get(key)
                if old and old["status"] not in {"scored", "invalid_answer"}:
                    old = None
                planned.append((cohort, item, arm, risk["decision"], cfg, question, case, old))
    counts = Counter((row[2], row[3]) for row in planned)
    assert sum(n for (arm, _), n in counts.items() if arm == "standard") > 0
    assert sum(n for (arm, _), n in counts.items() if arm == "blind") > 0
    assert counts["standard", "keep"] == counts["blind", "keep"] > 0
    return planned


def outcome(answer, question):
    valid = answer in question["choices"]
    return ("scored" if valid else "invalid_answer", int(valid and answer == question["correct_answer"]))


def run_group(client, rows, call_model=exp.benchmark.call_model):
    cohort, item, arm, _, cfg, question, case, _ = rows[0]
    images = []
    if arm == "standard":
        try:
            path = exp.benchmark.normalize_path(case["img_path"])
            if cohort == "brain_mri_new" and not path.is_file():
                root = Path(os.environ.get("BRAIN_MRI_NIFTI_ROOT", "brain_series"))
                path = root.joinpath(*path.parts[-3:])
            if cohort == "lung_ct" and path.is_file():
                image = exp.benchmark.nib.load(path)
                depth = image.shape[2] - cfg.get("nifti_skip_slices", 11)
                if cfg.get("max_slices", 800) < depth <= 1400 and len(image.shape) == 3:
                    cfg = cfg | {"max_slices": 1400, "nifti_select_before_scaling": True}
            images = exp.benchmark.load_images(str(path), case["mode"],
                                               question.get("RequiredImageTypes", []), cfg)
        except Exception as error:
            return [(row[1], arm, f"image_{type(error).__name__}", None) for row in rows]
        if not images:
            return [(row[1], arm, "image_missing", None) for row in rows]
    results = []
    for _, item, arm, _, cfg, question, _, _ in rows:
        try:
            parsed = call_model(client, cfg, question, images)
            state, correct = outcome(parsed["final_answer"], question)
        except (ValueError, TypeError, KeyError, AttributeError):
            state, correct = "invalid_answer", 0
        except Exception as error:
            state, correct = type(error).__name__, None
        results.append((item, arm, state, correct))
    return results


def execute(model, rows, workers, limit, recovery_only, arm, port):
    OUT.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(OUT / f"{model}.sqlite3") as db:
        db.execute("""CREATE TABLE IF NOT EXISTS results (
            item TEXT, arm TEXT, status TEXT, correct INTEGER,
            PRIMARY KEY(item, arm))""")
        db.execute("CREATE TABLE IF NOT EXISTS protocol (digest TEXT PRIMARY KEY)")
        digest = exp.fingerprint([
            (cohort, item, arm, risk, cfg, old)
            for cohort, item, arm, risk, cfg, _, _, old in rows
        ])
        recorded = db.execute("SELECT digest FROM protocol").fetchone()
        if recorded is not None and recorded[0] != digest:
            raise ValueError("The bank, risk filter, or historical protocol changed since launch")
        with db:
            db.execute("INSERT OR IGNORE INTO protocol VALUES (?)", (digest,))
        client_config = rows[0][4] | {"llm_port": port or MODELS[model][1]}
        with exp.benchmark.get_client(client_config) as configured:
            client = configured.with_options(timeout=300, max_retries=1)
            if MODELS[model][0] not in {m.id for m in client.models.list().data}:
                raise ValueError("Unexpected local model deployment")
            complete = {(item, arm) for item, arm in db.execute(
                "SELECT item, arm FROM results WHERE correct IS NOT NULL")}
            groups = defaultdict(list)
            pending = [row for row in rows if row[-1] is None and (row[1], row[2]) not in complete]
            if arm:
                pending = [row for row in pending if row[2] == arm]
            if recovery_only:
                pending = [row for row in pending if row[2] == "standard" and row[0] in IMAGE_RECOVERY_COHORTS]
            for row in pending[:limit]:
                cohort, item, arm, _, cfg, question, case, _ = row
                key = (cohort, arm, case["img_path"], tuple(question.get("RequiredImageTypes", []))) if arm == "standard" else item
                groups[key].append(row)
            with ThreadPoolExecutor(max_workers=workers) as executor:
                jobs = [executor.submit(run_group, client, group) for group in groups.values()]
                progress = Counter()
                for n, result in enumerate(as_completed(jobs), 1):
                    batch = result.result()
                    progress.update(r[2] for r in batch)
                    with db:
                        db.executemany("INSERT OR REPLACE INTO results VALUES (?,?,?,?)", batch)
                    if n % 100 == 0 or n == len(jobs):
                        print(model, n, len(jobs), dict(progress), flush=True)


def summarize(model, rows):
    path = OUT / f"{model}.sqlite3"
    saved = {}
    if path.exists():
        with sqlite3.connect(path) as db:
            saved = {(i, a): (s, c) for i, a, s, c in db.execute("SELECT * FROM results")}
    coverage = defaultdict(Counter)
    by_item = defaultdict(dict)
    with RISK.open(newline="") as handle:
        risk_by_item = {(r["dataset"], r["item_key"]): r
                        for r in csv.DictReader(handle) if r["type"] == "general"}
    inventory_path = OUT / "image_availability.csv"
    availability = {}
    if inventory_path.is_file():
        with inventory_path.open(newline="") as handle:
            availability = {(r["cohort"], r["item_key"]): r["availability"]
                            for r in csv.DictReader(handle)}
    predictions = []
    for cohort, item, arm, risk, _, q, _, old in rows:
        state, correct = outcome(old["answer"], q) if old else saved.get((item, arm), ("pending", None))
        record = risk_by_item[cohort, item]
        predictions.append({
            "model": model, "cohort": cohort, "item_key": item, "arm": arm,
            "risk_score": record["risk"], "screening_decision": risk,
            "inventory_unavailable": record["inventory_unavailable"],
            "current_image_availability": (
                "inventory_unavailable" if record["inventory_unavailable"].lower() == "true"
                else availability.get((cohort, item), "unchecked")
            ),
            "status": state, "correct": correct,
            "result_source": "historical_strict" if old else "local_run" if (item, arm) in saved else "",
        })
        by_item[cohort, item, risk][arm] = correct
        for subset in ("before", "after") if risk == "keep" else ("before",):
            c = coverage[cohort, arm, subset]
            c["planned"] += 1
            c["reused"] += old is not None
            c["complete"] += correct is not None
            c["correct"] += correct or 0
            c["invalid"] += state == "invalid_answer"
            c["execution_failed"] += correct is None and state != "pending"
    for (cohort, item, risk), scores in by_item.items():
        if "standard" in scores:
            continue
        record = risk_by_item[cohort, item]
        predictions.append({
            "model": model, "cohort": cohort, "item_key": item, "arm": "standard",
            "risk_score": record["risk"], "screening_decision": risk,
            "inventory_unavailable": record["inventory_unavailable"],
            "current_image_availability": "inventory_unavailable",
            "status": "inventory_unavailable", "correct": None, "result_source": "",
        })
    assert len(predictions) == 2 * len(by_item)
    temporary = OUT / f".{model}_predictions.{os.getpid()}.csv"
    exp.csv_write(temporary, predictions)
    temporary.replace(OUT / f"{model}_predictions.csv")
    paired = defaultdict(Counter)
    for (cohort, _, risk), scores in by_item.items():
        if "standard" not in scores:
            continue
        for subset in ("before", "after") if risk == "keep" else ("before",):
            count = paired[cohort, subset]
            count["planned_pairs"] += 1
            if scores["standard"] is not None and scores["blind"] is not None:
                count["completed_pairs"] += 1
                count["sighted_correct"] += scores["standard"]
                count["text_only_correct"] += scores["blind"]
    exp.csv_write(OUT / f"{model}_paired.csv", [
        {"model": model, "cohort": cohort, "subset": subset,
         **{key: count[key] for key in ("planned_pairs", "completed_pairs", "sighted_correct", "text_only_correct")}}
        for (cohort, subset), count in sorted(paired.items())
    ])
    return [{"model": model, "cohort": cohort, "arm": arm, "subset": subset, **c,
             "missing": c["planned"] - c["complete"]}
            for (cohort, arm, subset), c in sorted(coverage.items())]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--recovery-only", action="store_true")
    parser.add_argument("--arm", choices=("standard", "blind"))
    parser.add_argument("--port", type=int)
    args = parser.parse_args()
    if args.run and not args.model:
        parser.error("--run requires --model")
    os.umask(0o077)
    OUT.mkdir(parents=True, exist_ok=True)
    for model in (args.model,) if args.model else MODELS:
        rows = prepare(model)
        if args.run:
            execute(model, rows, args.workers, args.limit, args.recovery_only, args.arm, args.port)
        # Both arms can finish together. Serialize the read and export so an
        # older database snapshot cannot overwrite the combined results.
        with (OUT / f".{model}_export.lock").open("a") as export_lock:
            fcntl.flock(export_lock, fcntl.LOCK_EX)
            summary = summarize(model, rows)
            exp.csv_write(OUT / f"{model}_coverage.csv", summary)
        for arm in ("blind", "standard"):
            selected = [r for r in summary if r["arm"] == arm and r["subset"] == "before"]
            print(model, arm, {k: sum(r[k] for r in selected)
                               for k in ("planned", "reused", "complete", "missing", "execution_failed")})
        if args.run and args.limit is None and any(
            row["missing"] for row in summary
            if (args.arm is None or row["arm"] == args.arm) and
            (not args.recovery_only or (row["arm"] == "standard" and row["cohort"] in IMAGE_RECOVERY_COHORTS))
        ):
            raise SystemExit(1)


if __name__ == "__main__":
    main()
