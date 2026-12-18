"""Complete online Type 1 evaluations on the frozen image-backed cohort."""

import argparse
import csv
import os
from pathlib import Path
from functools import cache
import sqlite3
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed

from benchmark.evaluation import local_evaluation as local
from benchmark.controls.evaluate_controls import bedrock_content

exp = local.exp
benchmark = exp.benchmark
IMAGE_LIMIT = 1536
MODELS = {"gpt52": "openai", "claude": "claude"}


def call(client, cfg, question, images):
    if cfg["backend"] != "claude":
        return benchmark.call_model(client, cfg, question, images)
    grid_split = cfg.get("image_grid_split", 1)
    content = [{"type": "text", "text": benchmark.build_user_prompt(question, grid_split)}]
    for image in images:
        label = getattr(image, "phase_label", "")
        if label:
            content.append({"type": "text", "text": f"[Phase: {label}]"})
        for url in benchmark.encode_images([image], grid_split):
            content.append({"type": "image_url", "image_url": {"url": url}})
    with client.messages.stream(
        model=cfg["model_name"], max_tokens=cfg.get("max_tokens", 4096),
        system=benchmark.build_system_message(cfg, question.get("RequiredImageTypes", [])),
        messages=[{"role": "user", "content": bedrock_content(content)}],
    ) as stream:
        return benchmark.parse_llm_output(stream.get_final_text())


@cache
def has_image(path, pattern):
    return bool(pattern) and any(file.is_file() for file in path.glob(pattern))


def prepare_type2(output):
    with local.RISK.open() as f:
        risk = {(r["dataset"], r["item_key"]): r["decision"]
                for r in csv.DictReader(f) if r["type"] == "specific"}
    rows = []
    for dataset, (_, folder) in exp.review.COHORTS.items():
        bank = exp.read_bank(dataset, "specific")
        cfg = benchmark.load_config(exp.ROOT / "benchmark/config" / folder /
                                    f"config_{folder}_claude_specific.yaml")
        for key, (_, question, case) in bank.items():
            path = benchmark.normalize_path(case["img_path"])
            if dataset == "brain_mri_new" and not path.is_file():
                path = Path(os.getenv("BRAIN_MRI_NIFTI_ROOT", "brain_series")).joinpath(*path.parts[-3:])
            labels = question.get("RequiredImageTypes", [])
            if case["mode"] == "pil":
                patterns = cfg.get("pil_patterns", {})
                available = any(has_image(path, patterns.get(label, patterns.get("default", "*.png"))
                                          .format(type=label)) for label in labels)
            else:
                patterns = cfg.get("nifti_patterns", {"T1": "*T1c_bias.nii.gz", "T2": "*FLAIR_bias.nii.gz"})
                available = path.is_file() or any(has_image(path, patterns.get(label)) for label in labels)
            if available:
                item = exp.fingerprint(key)
                rows.append(dict(cohort=dataset, item_key=item, screening_decision=risk[dataset, item]))
    assert len(rows) == len({r["item_key"] for r in rows}) > 0
    assert sum(r["screening_decision"] == "keep" for r in rows) > 0
    exp.csv_write(output / "image_backed_cohort.csv", rows)


def plan(model, kind, output):
    with (output / "image_backed_cohort.csv").open() as handle:
        cohort = {(r["cohort"], r["item_key"]): r["screening_decision"] for r in csv.DictReader(handle)}
    for dataset, (_, folder) in exp.review.COHORTS.items():
        bank = exp.read_bank(dataset, kind)
        for arm in ("standard", "blind"):
            source = exp.result_file(dataset, kind, model, arm)
            cfg = benchmark.load_config(exp.ROOT / "benchmark/config" / folder /
                                        f"config_{folder}_{model}_{kind}.yaml")
            matched = {}
            if source.is_file():
                matched, _, old_cfg, _, declared = exp.index_result(dataset, kind, model, arm, bank)
                aliases = {cfg["model_name"]}
                if model == "qwen3":
                    aliases.add("qwen")
                if declared.get("model_name", cfg["model_name"]) not in aliases:
                    raise ValueError(f"Unexpected historical deployment for {dataset} {arm}")
                cfg.update(old_cfg)
            if cfg["backend"] != MODELS.get(model, "vllm"):
                raise ValueError("Unexpected API backend")
            if model in MODELS:
                cfg["max_image_size"] = min(cfg.get("max_image_size") or IMAGE_LIMIT, IMAGE_LIMIT)
            for key, (_, question, case) in bank.items():
                item = exp.fingerprint(key)
                if (dataset, item) not in cohort:
                    continue
                old = matched.get(key)
                if old and old["status"] not in {"scored", "invalid_answer"}:
                    old = None
                yield dataset, item, arm, cohort[dataset, item], cfg, question, case, old


def export(model, rows, db, directory):
    saved = {(i, a): (s, c) for i, a, s, c in db.execute("SELECT * FROM results")}
    output = []
    for dataset, item, arm, screening, _, question, _, old in rows:
        status, correct = local.outcome(old["answer"], question) if old else saved.get((item, arm), ("pending", None))
        output.append(dict(model=model, cohort=dataset, item_key=item, arm=arm,
                           screening_decision=screening, status=status, correct=correct,
                           result_source="historical_strict" if old else ("online_run" if model in MODELS else "local_run") if correct is not None else ""))
    target = directory / f"{model}_image_backed_predictions.csv"
    temporary = target.with_suffix(".tmp")
    exp.csv_write(temporary, output)
    temporary.replace(target)
    print(dict(Counter((r["arm"], r["status"]) for r in output)), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", nargs="?", choices=tuple(MODELS) + tuple(local.MODELS))
    parser.add_argument("--type2", action="store_true")
    parser.add_argument("--prepare-type2", action="store_true")
    parser.add_argument("--port", type=int)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    output = Path(os.getenv("VQA_ARTIFACTS_DIR", exp.ROOT / "artifacts")) / "type2_full" if args.type2 or args.prepare_type2 else local.OUT
    output.mkdir(parents=True, exist_ok=True)
    if args.prepare_type2:
        prepare_type2(output)
        return
    if not args.model:
        parser.error("model is required")
    rows = list(plan(args.model, "specific" if args.type2 else "general", output))
    assert len(rows) == len({(r[1], r[2]) for r in rows}) == 2 * len({r[1] for r in rows}) > 0
    with sqlite3.connect(output / f"{args.model}_image_backed.sqlite3") as db:
        db.execute("CREATE TABLE IF NOT EXISTS results (item TEXT, arm TEXT, status TEXT, correct INTEGER, PRIMARY KEY(item, arm))")
        db.execute("CREATE TABLE IF NOT EXISTS protocol (digest TEXT PRIMARY KEY)")
        digest = exp.fingerprint([(c, i, a, k, cfg, q, case["img_path"], old)
                                  for c, i, a, k, cfg, q, case, old in rows])
        with db:
            db.execute("INSERT INTO protocol SELECT ? WHERE NOT EXISTS (SELECT 1 FROM protocol)", (digest,))
        if db.execute("SELECT digest FROM protocol").fetchone()[0] != digest:
            raise ValueError("Frozen online protocol changed")
        if not args.run:
            export(args.model, rows, db, output)
            return
        if args.model == "gpt52":
            os.environ["AZURE_API_KEY"] = os.environ["AZURE_API_KEY"]
        completed = set(db.execute("SELECT item, arm FROM results WHERE correct IS NOT NULL"))
        groups = defaultdict(list)
        for row in rows:
            cohort, item, arm, _, _, question, case, old = row
            if old is None and (item, arm) not in completed:
                key = (cohort, arm, case["img_path"], tuple(question.get("RequiredImageTypes", []))) if arm == "standard" else item
                groups[key].append(row)
        if not groups:
            export(args.model, rows, db, output)
            return
        cfg = next(iter(groups.values()))[0][4]
        if args.model in local.MODELS:
            cfg = cfg | {"llm_port": args.port or local.MODELS[args.model][1]}
        with benchmark.get_client(cfg) as configured:
            client = configured.with_options(timeout=120 if args.model in MODELS else 300, max_retries=2)
            # Verify one real request before dispatching the full queue.
            probe_key = next((k for k in groups if isinstance(k, tuple)), next(iter(groups)))
            probe = local.run_group(client, groups[probe_key][:1], call)
            with db:
                db.executemany("INSERT OR REPLACE INTO results VALUES (?,?,?,?)", probe)
            if probe[0][3] is None:
                raise SystemExit(f"API probe failed: {probe[0][2]}")
            groups[probe_key].pop(0)
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                jobs = [pool.submit(local.run_group, client, group, call) for group in groups.values() if group]
                progress = Counter()
                for number, job in enumerate(as_completed(jobs), 1):
                    result = job.result()
                    with db:
                        db.executemany("INSERT OR REPLACE INTO results VALUES (?,?,?,?)", result)
                    progress.update(row[2] for row in result)
                    if number % 100 == 0 or number == len(jobs):
                        print(number, len(jobs), dict(progress), flush=True)
        export(args.model, rows, db, output)
        if db.execute("SELECT COUNT(*) FROM results WHERE correct IS NULL").fetchone()[0]:
            raise SystemExit("Online evaluations remain eligible for retry")


if __name__ == "__main__":
    main()
