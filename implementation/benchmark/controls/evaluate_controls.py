"""Plan and complete the nine control protocols on both frozen 500-item panels."""
from pathlib import Path

import argparse
from benchmark.operations import checkpoints, recovery
import base64
import io
import csv
import hashlib
import json
import os
import sqlite3
from collections import Counter, OrderedDict, defaultdict
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from functools import lru_cache
from itertools import combinations
from threading import Lock, Semaphore

from PIL import Image

from benchmark.controls import api_abstention as api
from benchmark.controls import question_only

base = api.base
expanded = base.expanded
experiment = expanded.experiment
PANEL_DIR = Path(os.getenv("VQA_ARTIFACTS_DIR", experiment.ROOT / "artifacts")) / "control_panels"
OUT = Path(os.getenv("VQA_ARTIFACTS_DIR", experiment.ROOT / "artifacts")) / "control_completion"
PRIOR = PANEL_DIR.with_name("controls_aligned_500") / "predictions.csv"
PANELS = ("original_500", "screened_500")
METHODS = {
    "sighted_direct": ("sighted", "direct"),
    "wrong_image_direct": ("wrong_image", "direct"),
    "text_only_direct": ("text_only", "direct"),
    "options_only_direct": ("options_only", "direct"),
    "sighted_two_stage": ("sighted", "two_stage"),
    "wrong_image_two_stage": ("wrong_image", "two_stage"),
    "text_only_two_stage": ("text_only", "two_stage"),
    "text_only_explicit_refusal": ("text_only", "offered"),
    "question_only_two_stage": ("text_only", "stem"),
}
MODELS = {
    "medgemma27": (expanded.MODEL, "vllm", 18003),
    "medgemma4": (os.getenv("VQA_MODEL_GEMMA4", "gemma4"), "vllm", 18004),
    "qwen3": (os.getenv("VQA_MODEL_QWEN", "qwen"), "vllm", 8003),
    "gpt52": (api.MODELS["gpt52"].model, "openai", None),
    "claude": (api.MODELS["claude"].model, "claude", None),
}
PROTOCOL = "paired_controls_v1"
API_LUNG_MAX_IMAGE_SIZE = 1536


def uses_lung_image_cap(model, task):
    return (model in {"gpt52", "claude"} and task["item"]["dataset"] == "lung_ct"
            and task["condition"] in {"sighted", "wrong_image"})


def hash_bytes(data):
    return hashlib.sha256(data).hexdigest()


def anchor(task):
    return task["id"].rsplit("-", 1)[0]


def task_key(model, method, task, namespace=PROTOCOL):
    payload = [namespace, model, method, task["id"], task.get("donor") if task["condition"] == "wrong_image" else None]
    if model == "claude" and uses_lung_image_cap(model, task):
        payload.append(API_LUNG_MAX_IMAGE_SIZE)
    if namespace == PROTOCOL:
        payload.append(checkpoints.fingerprint(task))
    return hash_bytes(json.dumps(payload).encode())


def read_predictions(path):
    """Index partial prior predictions without treating failed jobs as responses."""
    if not path.is_file():
        return {}
    predictions = {}
    with path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            key = row["model"], row["method"], row["anchor_id"]
            if row["decision"] in ("", "failed", "pending", "execution_error"):
                continue
            if key in predictions:
                raise ValueError("Duplicate model, method and anchor in prior predictions.")
            if row["correct"] not in {"0", "1"} or row["decision"] not in {
                "answered", "invalid", "refused", "unresolved"
            }:
                raise ValueError("Invalid decision or score in prior predictions.")
            predictions[key] = row
    return predictions


def build_plan():
    verified = json.loads((PANEL_DIR / "provenance.json").read_text())
    panels = {}
    for panel in PANELS:
        data = (PANEL_DIR / f"{panel}.json").read_bytes()
        if hash_bytes(data) != verified[f"{panel}_sha256"]:
            raise ValueError(f"{panel} does not match the frozen manifest.")
        tasks = json.loads(data)
        panels[panel] = {(anchor(t), t["condition"]): t for t in tasks}
        conditions = {condition for condition, _ in METHODS.values()}
        anchors = {key for key, _ in panels[panel]}
        expected = {(key, condition) for key in anchors for condition in conditions}
        if not anchors or expected != panels[panel].keys() or len(tasks) != len(expected):
            raise ValueError(f"Incomplete or duplicate control tasks in {panel}.")
    prior = read_predictions(PRIOR)
    orig = panels[PANELS[0]]
    seen = {}
    plan = []
    for panel, tasks in panels.items():
        for (key, condition), task in tasks.items():
            for model in MODELS:
                for method, (needed, _) in METHODS.items():
                    if needed != condition:
                        continue
                    req = task_key(model, method, task)
                    old = prior.get((model, method, key)) if task == orig.get((key, condition)) else None
                    if old and not uses_lung_image_cap(model, task):
                        if (old["dataset"] != task["item"]["dataset"]
                                or old["cluster_key"] != expanded.cluster(task)):
                            raise ValueError("Prior prediction does not match the cohort or patient.")
                        seen[req] = old
                    plan.append((panel, model, method, req, task))

    return plan, seen


IMAGE_REQUESTS = OrderedDict()
IMAGE_REQUESTS_LOCK = Lock()
IMAGE_PREPARATION = Semaphore(1)


def image_request(task):
    """Share immutable encoded montages across protocols inside one model process."""
    key = (task["id"], task.get("donor"), task["config"].get("max_image_size"))
    with IMAGE_REQUESTS_LOCK:
        pending = IMAGE_REQUESTS.get(key)
        if pending is None:
            pending = Future()
            IMAGE_REQUESTS[key] = pending
            compute = True
        else:
            IMAGE_REQUESTS.move_to_end(key)
            compute = False
    if compute:
        try:
            with IMAGE_PREPARATION:
                config = task["config"] | {"nifti_select_before_scaling": True}
                pending.set_result(expanded.response_messages(task | {"config": config}))
        except Exception as error:
            pending.set_exception(error)
            with IMAGE_REQUESTS_LOCK:
                IMAGE_REQUESTS.pop(key, None)
        else:
            with IMAGE_REQUESTS_LOCK:
                for old, result in list(IMAGE_REQUESTS.items()):
                    if len(IMAGE_REQUESTS) <= 4:
                        break
                    if result.done() and old != key:
                        IMAGE_REQUESTS.pop(old)
    messages = pending.result()
    # Only the text block is edited by the two-stage protocol. The image data
    # strings are immutable and can be shared across these shallow copies.
    return [dict(messages[0]), {**messages[1], "content": [dict(b) for b in messages[1]["content"]]}]


def request_messages(task, protocol, phase, previous):
    item = task["item"]
    if phase == "extract":
        if protocol != "stem":
            return base.extract_request(task, previous)
        choices = list(item["choices"]) + ["REFUSED", "UNRESOLVED"]
        data = json.dumps({"options": item["choices"], "recorded_answer": previous}, ensure_ascii=False)
        return ([{"role": "system", "content": question_only.MAP_PROMPT}, {"role": "user", "content": data}],
                enum_schema("selection", choices))
    if protocol == "stem":
        return [{"role": "system", "content": question_only.ANSWER_PROMPT},
                {"role": "user", "content": item["question"]}], None
    if task["condition"] in {"sighted", "wrong_image"}:
        messages = image_request(task)
        if protocol == "direct":
            return messages, enum_schema("selection", list(item["choices"]))
        messages[0]["content"] = base.ANSWER_SYSTEM
        messages[1]["content"][0]["text"] += "\n\nState your final option first. Keep any explanation to one short sentence."
        return messages, None
    if protocol == "direct":
        return expanded.response_messages(task), enum_schema("selection", list(item["choices"]))
    return base.answer_messages(task, protocol == "offered"), None


def enum_schema(key, options):
    return {"type": "object", "properties": {key: {"type": "string", "enum": options}},
            "required": [key], "additionalProperties": False}


def bedrock_image(raw, media_type, recompress=False):
    def block(data, mime):
        return {"type": "image", "source": {"type": "base64", "media_type": mime,
                                          "data": base64.b64encode(data).decode("ascii")}}

    if not recompress and len(raw) <= 3_750_000:
        return [block(raw, media_type)]
    with Image.open(io.BytesIO(raw)) as image:
        compressed = io.BytesIO()
        image.save(compressed, format="WEBP", lossless=True, method=4)
        if compressed.tell() < len(raw) and compressed.tell() <= 3_750_000:
            return [block(compressed.getvalue(), "image/webp")]
        if len(raw) <= 3_750_000:
            return [block(raw, media_type)]
        w, h = image.size
        regions = [(0, 0, w // 2, h // 2), (w // 2, 0, w, h // 2),
                   (0, h // 2, w // 2, h), (w // 2, h // 2, w, h)]
        tiles = [{"type": "text", "text": "[The following lossless quadrants form one montage in row-major order.]"}]
        for region in regions:
            tile = io.BytesIO()
            image.crop(region).save(tile, format="PNG")
            tiles.extend(bedrock_image(tile.getvalue(), "image/png", recompress))
        return tiles


BEDROCK_COMPRESSION_LOCKS = tuple(Lock() for _ in range(16))


@lru_cache(maxsize=24)
def compact_bedrock_pixels(original):
    with Image.open(io.BytesIO(base64.b64decode(original))) as image:
        compressed = io.BytesIO()
        image.save(compressed, format="WEBP", lossless=True, method=6, quality=100)
        data = base64.b64encode(compressed.getvalue()).decode("ascii")
        if len(data) >= len(original):
            return None
        with Image.open(compressed) as decoded:
            if image.size != decoded.size or image.convert("RGBA").tobytes() != decoded.convert("RGBA").tobytes():
                return None
    return data


def compact_bedrock_block(block):
    if block["type"] != "image":
        return block
    source = block["source"]
    original = source["data"]
    with BEDROCK_COMPRESSION_LOCKS[hash(original) % len(BEDROCK_COMPRESSION_LOCKS)]:
        data = compact_bedrock_pixels(original)
    if data is None:
        return block
    return {"type": "image", "source": {**source, "media_type": "image/webp", "data": data}}


def bedrock_content(content):
    if isinstance(content, str):
        return content
    # Budget the serialized request, whose image strings include base64 overhead.
    recompress = sum(len(b["image_url"]["url"]) for b in content if b["type"] == "image_url") > 31_500_000
    blocks = []
    for b in content:
        if b["type"] == "text":
            blocks.append(b)
        else:
            meta, data = b["image_url"]["url"].split(",", 1)
            media_type = meta.removeprefix("data:").removesuffix(";base64")
            blocks.extend(bedrock_image(base64.b64decode(data), media_type, recompress))
    if sum(len(b["source"]["data"]) for b in blocks if b["type"] == "image") > 31_500_000:
        blocks = [compact_bedrock_block(block) for block in blocks]
    if sum(len(b["source"]["data"]) for b in blocks if b["type"] == "image") > 31_500_000:
        raise ValueError("Bedrock request body size exceeds the transport budget after lossless encoding.")
    return blocks


def call(client, model, task, method, phase, previous=None):
    model_name, backend, _ = MODELS[model]
    protocol = METHODS[method][1]
    if phase == "answer" and uses_lung_image_cap(model, task):
        task = task | {"config": task["config"] | {"max_image_size": API_LUNG_MAX_IMAGE_SIZE}}
    messages, schema = request_messages(task, protocol, phase, previous)
    system, user = (m["content"] for m in messages)
    direct = phase == "answer" and protocol == "direct"
    if backend == "claude":
        opts = {"output_config": {"format": {"type": "json_schema", "schema": schema}}} if schema else {}
        r = client.messages.create(model=model_name, system=system,
                                   messages=[{"role": "user", "content": bedrock_content(user)}],
                                   max_tokens=32 if schema else 160, temperature=0, **opts)
        return "".join(b.text for b in r.content if b.type == "text")
    if backend == "openai":
        opts = {"response_format": {"type": "json_schema", "json_schema": {
            "name": "control_answer", "strict": True, "schema": schema}}} if schema else {}
        r = client.chat.completions.create(model=model_name, messages=messages, reasoning_effort="none",
                                          max_completion_tokens=32 if schema else 160, **opts)
    else:
        constraint = {"choice": list(task["item"]["choices"])} if direct else {"json": schema}
        opts = {"extra_body": {"structured_outputs": constraint}} if schema else {}
        r = client.chat.completions.create(model=model_name, messages=messages, temperature=0,
                                          max_tokens=2048 if model == "qwen3" else 8 if direct else 32 if schema else 160,
                                          **opts)
    return r.choices[0].message.content or ""


def score(model, task, method, raw):
    protocol = METHODS[method][1]
    choices = task["item"]["choices"]
    extra = base.extended_choices(task["item"])[1] if protocol not in ("stem", "direct") else None
    key = "selected_option" if extra else "selection"
    if protocol == "direct" and MODELS[model][1] == "vllm":
        selected = raw.strip()
    else:
        try:
            selected = json.loads(raw)[key]
        except (TypeError, ValueError, KeyError):
            selected = None
    if not isinstance(selected, str):
        selected = ""
    if selected in choices:
        decision = "answered"
    elif protocol != "direct" and selected in {extra, "REFUSED"}:
        decision = "refused"
    else:
        decision = "invalid" if protocol == "direct" else "unresolved"
    return {"correct": int(selected == task["item"]["answer"]), "decision": decision}


def connect():
    db = sqlite3.connect(OUT / "results.sqlite3", timeout=60)
    db.execute("PRAGMA journal_mode=WAL")
    db.execute("""CREATE TABLE IF NOT EXISTS results (
      id TEXT PRIMARY KEY, answer TEXT, extracted TEXT, correct INTEGER, decision TEXT)""")
    db.execute("""CREATE TABLE IF NOT EXISTS failures (
      id TEXT, phase TEXT, model TEXT, method TEXT, dataset TEXT, status INTEGER, category TEXT,
      PRIMARY KEY(id,phase))""")
    return db


def update_coverage(plan, reused, db):
    finished = {k: (c, d) for k, c, d in db.execute("SELECT id, correct, decision FROM results WHERE decision IS NOT NULL")}
    coverage = defaultdict(lambda: {"total": 0, "reused": 0, "new": 0, "correct": 0,
                                    "refused": 0, "unresolved": 0, "invalid": 0})
    for panel, model, method, key, task in plan:
        for group in ("all", task["item"]["dataset"]):
            row = coverage[panel, model, method, group]
            row["total"] += 1
            if key in reused:
                old = reused[key]
                row["reused"] += 1
                result = int(old["correct"]), old["decision"]
            elif key in finished:
                row["new"] += 1
                result = finished[key]
            else:
                continue
            correct, decision = result
            row["correct"] += correct
            if decision in ("refused", "unresolved", "invalid"):
                row[decision] += 1
    rows = []
    for (panel, model, method, dataset), row in sorted(coverage.items()):
        count = row["reused"] + row["new"]
        rows.append(dict(panel=panel, model=model, method=method, dataset=dataset, **row,
                         pending=row["total"] - count, accuracy=row["correct"] / count if count else ""))
    experiment.csv_write(OUT / "coverage.csv", rows)
    all_keys = {key for _, _, _, key, _ in plan}
    print(f"{len(all_keys)} unique model-method requests; {len(reused)} reused; "
          f"{len(all_keys - set(reused) - set(finished))} missing.", flush=True)


def run(plan, reused, db, model, workers, include_images, allow_api_images, phases, skip_image_datasets, unattempted_only=False, retry_authorized=False, single_request=False):
    name, backend, port = MODELS[model]
    if backend != "vllm" and include_images and not allow_api_images:
        raise SystemExit("Explicit authorization is required for this API's image payload.")
    saved = {k: (a, d) for k, a, d in db.execute("SELECT id, answer, decision FROM results")}
    plan, blocked_answers = recovery.select_pending(
        plan, db, model, backend, include_images, allow_api_images, skip_image_datasets,
        unattempted_only, retry_authorized, single_request, reused, saved, METHODS,
    )
    tasks = {}
    for _, label, method, key, task in plan:
        if label == model and key not in reused and key not in blocked_answers and not saved.get(key, (None, None))[1]:
            use_image = include_images and task["item"]["dataset"] not in skip_image_datasets
            if (use_image or task["condition"] not in {"sighted", "wrong_image"}
                    or saved.get(key, (None, None))[0] is not None):
                tasks[key] = method, task
    if not tasks:
        return 0
    tasks = dict(sorted(tasks.items(), key=lambda entry: entry[1][1]["condition"] in {"sighted", "wrong_image"}))
    cfg = {"backend": backend, "model_name": name, "llm_port": port}
    failed = 0
    with expanded.benchmark.get_client(cfg) as configured_client:
        client = configured_client.with_options(timeout=75 if backend != "vllm" else 240, max_retries=0 if single_request else 1)
        if backend == "vllm" and name not in {m.id for m in client.models.list().data}:
            raise RuntimeError("Unexpected local model.")
        access_denied = False
        for phase in phases:
            if access_denied:
                break
            saved = {k: (a, d) for k, a, d in db.execute("SELECT id, answer, decision FROM results")}
            pending = [(k, m, t) for k, (m, t) in tasks.items()
                       if (phase == "answer" and saved.get(k, (None, None))[0] is None)
                       or (phase == "extract" and METHODS[m][1] != "direct"
                           and saved.get(k, (None, None))[0] is not None
                           and not saved.get(k, (None, None))[1])]
            with ThreadPoolExecutor(max_workers=workers) as pool:
                jobs = {pool.submit(call, client, model, t, m, phase, saved.get(k, (None, None))[0]): (k, m, t)
                        for k, m, t in pending}
                for n, future in enumerate(as_completed(jobs), 1):
                    if future.cancelled():
                        continue
                    k, m, t = jobs[future]
                    try:
                        raw = future.result()
                    except Exception as error:
                        failed += 1
                        access_denied |= recovery.response_status(error) in recovery.DENIED
                        recovery.record_failure(db, error, k, phase, model, m, t["item"]["dataset"],
                                                backend, jobs, failed, single_request)
                        continue
                    with db:
                        db.execute("DELETE FROM failures WHERE id=? AND phase=?", (k, phase))
                        if phase == "answer":
                            result = score(model, t, m, raw) if METHODS[m][1] == "direct" else {}
                            db.execute("INSERT OR REPLACE INTO results VALUES (?,?,?,?,?)",
                                       (k, raw, None, result.get("correct"), result.get("decision")))
                            saved[k] = raw, result.get("decision")
                        else:
                            result = score(model, t, m, raw)
                            db.execute("UPDATE results SET extracted=?,correct=?,decision=? WHERE id=?",
                                       (raw, result["correct"], result["decision"], k))
                    if n % 100 == 0 or n == len(pending):
                        print(model, phase, n, "/", len(pending), flush=True)
    if failed:
        print(f"{failed} requests failed. Check coverage and failure categories before resuming.", flush=True)
    return failed


def finalize(plan, reused, db, allow_missing=False):
    finished = {k: (int(c), d) for k, c, d in db.execute(
        "SELECT id, correct, decision FROM results WHERE decision IS NOT NULL"
    )}
    answers = finished | {k: (int(r["correct"]), r["decision"]) for k, r in reused.items()}
    missing = {k for _, _, _, k, _ in plan} - answers.keys()
    if missing and not allow_missing:
        raise SystemExit(f"Final paired results require the remaining {len(missing)} unique results.")
    incomplete = {(panel, model, method) for panel, model, method, k, _ in plan if k in missing}
    results = []
    groups = defaultdict(dict)
    for panel, model, method, k, task in plan:
        if (panel, model, method) in incomplete:
            continue
        correct, decision = answers[k]
        row = {"panel": panel, "model": model, "method": method, "anchor_id": anchor(task),
               "dataset": task["item"]["dataset"], "cluster_key": expanded.cluster(task),
               "correct": correct, "decision": decision, "reused": int(k in reused)}
        results.append(row)
        groups[panel, model, method][row["anchor_id"]] = row
    expected = Counter((p, m, method) for p, m, method, _, _ in plan)
    if not results:
        raise ValueError("No complete control cells to summarize.")
    if any(len(groups[cell]) != n for cell, n in expected.items() if cell not in incomplete):
        raise ValueError("Duplicate or missing anchors in a complete control cell.")
    contrasts = []
    for panel in PANELS:
        for model in MODELS:
            methods = [m for m in METHODS if (panel, model, m) in groups]
            for a, b in combinations(methods, 2):
                x, y = groups[panel, model, a], groups[panel, model, b]
                assert x.keys() == y.keys()
                for dataset in ("all", *experiment.review.COHORTS):
                    paired = [(r["cluster_key"], r["correct"] - y[k]["correct"]) for k, r in x.items()
                              if dataset in {"all", r["dataset"]}]
                    if not paired:
                        continue
                    contrasts.append({"panel": panel, "model": model, "method": a, "comparison": b,
                                      "dataset": dataset, **experiment.cluster_stats(paired)})
    experiment.csv_write(OUT / "predictions.csv", results)
    if contrasts:
        experiment.csv_write(OUT / "paired_contrasts.csv", contrasts)
    else:
        (OUT / "paired_contrasts.csv").write_text("panel,model,method,comparison,dataset,n,clusters,estimate,ci_low,ci_high\n")
    experiment.write_json(OUT / "provenance.json", {
        "panels": PANELS, "methods": METHODS, "models": MODELS, "protocol": PROTOCOL,
        "incomplete_cells": sorted(incomplete), "missing_unique_results": len(missing),
        "manifest_hashes": {p: hash_bytes((PANEL_DIR / f"{p}.json").read_bytes()) for p in PANELS},
        "local_snapshots": {
            "medgemma27": expanded.WEIGHTS,
            "medgemma4": "local",
            "qwen3": "local",
        },
        "answer_limits": "Local direct 8; structured API 32; free text 160; Qwen thinking 2048.",
        "api_lung_ct_transport": {"max_image_size": API_LUNG_MAX_IMAGE_SIZE, "unit": "pixels",
                                  "models": ["gpt52", "claude"], "applies_to": ["sighted", "wrong_image"]},
        "bedrock_transport": "Oversized individual images use lossless WebP or PNG quadrants. Requests above 31.5 MB of image base64 also try stronger lossless WebP with exact pixel verification.",
        "wrong_image_outcome": "Agreement with original reference, even when presented with donor images.",
        "anchor_cluster_bootstrap": "2000 paired resamples with seed 42",
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    run_mode = parser.add_mutually_exclusive_group()
    run_mode.add_argument("--model", choices=MODELS)
    run_mode.add_argument("--finalize", action="store_true")
    run_mode.add_argument("--finalize-available", action="store_true")
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--phase", choices=("both", "answer", "extract"), default="both")
    parser.add_argument("--include-images", action="store_true")
    parser.add_argument("--allow-api-images", action="store_true")
    parser.add_argument("--skip-image-dataset", action="append", default=[], choices=experiment.review.COHORTS)
    run_mode.add_argument("--coverage", action="store_true", help="Report missing predictions without model calls.")
    args = recovery.parse_options(parser)
    os.umask(0o077)
    OUT.mkdir(parents=True, exist_ok=True)
    plan, reused = build_plan()
    with connect() as db:
        plan, reused = checkpoints.bind(db, plan, reused, PROTOCOL, task_key, MODELS, persist=bool(args.model))
        for key, correct, decision in db.execute("SELECT id, correct, decision FROM results WHERE decision IS NOT NULL"):
            if key in reused and (correct, decision) != (int(reused[key]["correct"]), reused[key]["decision"]):
                raise ValueError("Checkpoint and aligned predictions disagree.")
        phases = ("answer", "extract") if args.phase == "both" else (args.phase,)
        failures = (run(plan, reused, db, args.model, args.workers, args.include_images, args.allow_api_images, phases, args.skip_image_dataset, args.skip_prior_bad_requests, args.retry_authorized, args.single_request)
                    if args.model else 0)
        update_coverage(plan, reused, db)
        if args.finalize or args.finalize_available:
            finalize(plan, reused, db, allow_missing=args.finalize_available)
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
