"""Prepare and run the local-only paired comparisons."""

from benchmark import DEFAULT_SEED
import argparse
import csv
import hashlib
import json
import os
import random
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
from benchmark.review import sampling as review

benchmark = review.benchmark
RESULTS = Path(os.getenv("VQA_ARTIFACTS_DIR", ROOT / "artifacts")) / "benchmark_results"
OUTPUT = Path(os.getenv("VQA_ARTIFACTS_DIR", ROOT / "artifacts")) / "experiments"
PORT = 18003
MODEL = os.getenv("VQA_MODEL_GEMMA27", "gemma27")


def fingerprint(key):
    data = json.dumps(key, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(data.encode()).hexdigest()


def result_file(dataset, kind, model, arm):
    folder = review.COHORTS[dataset][1]
    suffix = "_blind" if arm == "blind" else ""
    return RESULTS / arm / folder / kind / f"{model}_{kind}_{folder}{suffix}.json"


def run_config(raw):
    keys = (
        "system_prompt", "modality", "required_types", "image_grid_split",
        "max_image_size", "pil_patterns", "pil_max_edge", "pil_grid_size",
        "nifti_patterns", "nifti_mode", "ct_window", "ct_n_slices",
        "nifti_crop", "nifti_skip_slices", "max_slices",
        "max_tokens", "stream", "enable_thinking",
    )
    return {k: raw[k] for k in keys if k in raw}


def read_bank(dataset, kind):
    label, folder = review.COHORTS[dataset]
    path = ROOT / "benchmark/config" / folder / f"config_{folder}_claude_{kind}.yaml"
    cfg = benchmark.load_config(str(path))
    path = (ROOT / "benchmark" / cfg["input_file"]).resolve()
    base = Path(os.getenv("VQA_DATASETS_DIR", ROOT / "datasets")) / dataset
    with (base / "manifests/cases.csv").open(newline="") as handle:
        subjects = {
            (r["relative_path"] if dataset == "pdgm_new" else r["case_id"]):
            (r["case_id"] if dataset == "pdgm_new" else r["subject_id"])
            for r in csv.DictReader(handle)
        }
    bank = {}
    for case in review.read_json(path)["data"]:
        image = Path(case["img_path"])
        case_key = image.parent.name if dataset == "lung_ct" else image.name
        if dataset == "brain_mri_new":
            case_key = image.parent.name
            patient = image.parts[-3]
        else:
            patient = subjects.get(case_key)
        for q in case["questions"]:
            if q.get("is_valid", True) and q.get("correct_answer") in (q.get("choices") or {}):
                key = review.question_key(dataset, str(image), q, q["correct_answer"])
                bank[key] = (patient, q, case)
    return bank


def status(q):
    value = q.get("status", "pending")
    if value == "success":
        return "scored" if q.get("llm_answer") in q.get("choices", {}) else "invalid_answer"
    if value != "error":
        return value
    error = str(q.get("error", "")).lower()
    if error.startswith("image load error"):
        return "image_load_error"
    if any(term in error for term in (
        "could not parse", "expecting value", "validation error for mcqresponse",
        "jsondecode", "unterminated string", "empty response",
    )):
        return "invalid_answer"
    return "unresolved_error"


def index_result(dataset, kind, model, arm, bank):
    path = result_file(dataset, kind, model, arm)
    doc = review.read_json(path)
    matched = {}
    inventory = Counter()
    for case in doc["cases"]:
        for q in case["questions"]:
            state = status(q)
            key = review.question_key(dataset, case["img_path"], q, q["correct_answer"])
            row = bank.get(key)
            if (row is None or case["mode"] != row[2]["mode"] or
                    q.get("RequiredImageTypes", []) != row[1].get("RequiredImageTypes", [])):
                inventory["unmatched_" + state] += 1
                continue
            inventory[state] += 1
            if key in matched:
                raise ValueError(f"Duplicate historical question in {path.name}")
            matched[key] = {
                "status": state,
                "answer": q.get("llm_answer") if state == "scored" else None,
                "question_id": q.get("question_id"),
            }
    raw = doc["config"]
    sha256 = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            sha256.update(block)
    digest = sha256.hexdigest()
    declared = {key: raw[key] for key in ("backend", "model_name", "temperature", "seed", "top_p",
                                          "sample_questions", "sample_mode", "valid_only") if key in raw}
    return matched, inventory, run_config(raw), digest, declared


def csv_write(path, rows):
    if not rows:
        raise ValueError(f"No rows for {path.name}")
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def prepare():
    panel = review.read_json(review.STATE / "panel.json")["items"]
    rng = random.Random(DEFAULT_SEED)
    historical = []
    summaries = []
    baselines = []
    inventory = []
    rads = []
    tasks = []
    for dataset in review.COHORTS:
        is_main = dataset != "brain_mri_new"
        models = review.MAIN_MODELS if is_main else review.COMPARISON_MODELS
        candidates = review.candidates(dataset, review.COHORTS[dataset][1])
        for kind in review.TYPES:
            bank = read_bank(dataset, kind)
            runs, configs = {}, {}
            for arm, model_list in (("standard", models), ("blind", review.COMPARISON_MODELS)):
                for model in model_list:
                    run, counts, cfg, digest, declared = index_result(dataset, kind, model, arm, bank)
                    runs[arm, model] = run
                    configs[arm, model] = cfg
                    inventory.append({
                        "dataset": dataset, "type": kind, "arm": arm, "model": model,
                        "canonical_items": len(bank), "counts": dict(counts),
                        "file": str(result_file(dataset, kind, model, arm).relative_to(RESULTS)),
                        "config": cfg, "sha256": digest, "declared_run": declared,
                    })
            available = {
                run: {key for key, record in rows.items()
                      if record["status"] in {"scored", "invalid_answer"}}
                for run, rows in runs.items()
            }
            scored = {
                run: {key for key, record in rows.items() if record["status"] == "scored"}
                for run, rows in runs.items()
            }
            groups = {
                "sighted_common": [("standard", model) for model in models],
                "ablation_common": [(arm, model) for arm in ("standard", "blind")
                                    for model in review.COMPARISON_MODELS],
            }
            for analysis, group in groups.items():
                keys = set.intersection(*(available[run] for run in group))
                for arm, model in group:
                    rows = runs[arm, model]
                    summaries.append({
                        "dataset": dataset, "type": kind, "analysis": analysis, "arm": arm,
                        "model": model, "n_questions": len(keys), "correct": sum(
                            rows[k]["answer"] == bank[k][1]["correct_answer"] for k in keys),
                        "invalid": sum(rows[k]["status"] == "invalid_answer" for k in keys),
                    })
                if analysis == "sighted_common":
                    baselines.extend(majority_rows(dataset, kind, keys, bank))
                for k in sorted(keys):
                    patient, question, _ = bank[k]
                    for arm, model in group:
                        record = runs[arm, model][k]
                        historical.append({
                            "dataset": dataset, "type": kind, "analysis": analysis, "arm": arm,
                            "model": model, "item_key": fingerprint(k),
                            "cluster_key": fingerprint((dataset, patient or k[0])),
                            "source_question_id": record["question_id"] or "",
                            "reference": question["correct_answer"], "prediction": record["answer"] or "",
                            "status": record["status"], "correct": int(record["answer"] == question["correct_answer"]),
                        })
            if kind == "general":
                keys = set.intersection(*(scored["standard", model] for model in models))
                rads.extend(make_rads_pairs(dataset, candidates[kind], keys, runs, models, rng))
            if is_main:
                keys = scored["standard", "gemma27"] & scored["blind", "gemma27"]
                eligible = [q for q in panel if q["dataset"] == dataset and q["type"] == kind
                            and item_key(q) in keys]
                sample = rng.sample(eligible, 25)
                donors = [q for bucket in candidates[kind].values() for q in bucket]
                used = {q["patient_key"] for q in sample}
                for q in sample:
                    k = item_key(q)
                    task = {
                        "item": q, "sighted": runs["standard", "gemma27"][k]["answer"],
                        "text_only": runs["blind", "gemma27"][k]["answer"],
                        "config": configs["standard", "gemma27"],
                    }
                    tasks.append({**task, "id": q["id"] + "-options", "condition": "options_only"})
                    if kind == "specific":
                        suitable = [d for d in donors if d["patient_key"] not in used
                                    and d["mode"] == q["mode"] and d["required"] == q["required"]]
                        donor = rng.choice(suitable)
                        used.add(donor["patient_key"])
                        tasks.append({**task, "id": q["id"] + "-wrong-image",
                                      "condition": "wrong_image", "donor": donor["path"]})
        print(dataset, "normalized", flush=True)
    assert len(tasks) == 300 and len(rads) == 150
    csv_write(OUTPUT / "historical_aligned.csv", historical)
    csv_write(OUTPUT / "historical_summary.csv", summaries)
    csv_write(OUTPUT / "offline_baselines.csv", baselines)
    csv_write(OUTPUT / "rads_historical_pairs.csv", rads)
    write_json(OUTPUT / "source_inventory.json", inventory)
    write_json(OUTPUT / "local_tasks.json", tasks)
    print(f"Aligned {len(historical)} historical rows; prepared {len(tasks)} local requests", flush=True)


def item_key(item):
    return review.question_key(item["dataset"], item["path"], item, item["answer"])


def majority_rows(dataset, kind, keys, bank):
    # Leave the entire patient out. Fall back to the cohort/type mode if a
    # field has no other patient. Count semantic answers before position.
    rows = []
    totals = defaultdict(Counter)
    by_patient = defaultdict(Counter)
    for key in keys:
        patient, q, _ = bank[key]
        cluster = patient or key[0]
        value = str(q["choices"][q["correct_answer"]]).strip().casefold()
        field = q.get("field", "")
        for group, label in ((field, value), (None, q["correct_answer"])):
            totals[group][label] += 1
            by_patient[group, cluster][label] += 1
    for key in sorted(keys):
        patient, q, _ = bank[key]
        cluster = patient or key[0]
        field = q.get("field", "")
        options = q["choices"]
        text_counts = totals[field] - by_patient[field, cluster]
        letter_counts = totals[None] - by_patient[None, cluster]
        def priority(letter):
            return (-text_counts[str(options[letter]).strip().casefold()], -letter_counts[letter], letter)
        choice = min(options, key=priority)
        rows.append({
            "dataset": dataset, "type": kind, "field": field,
            "subcategory": q.get("subcategory", ""), "item_key": fingerprint(key),
            "cluster_key": fingerprint((dataset, cluster)), "choice": choice,
            "correct": int(choice == q["correct_answer"]), "uniform_chance": 1 / len(options),
        })
    return rows


def make_rads_pairs(dataset, pool, keys, runs, models, rng):
    groups = defaultdict(list)
    for bucket in pool.values():
        for q in bucket:
            if item_key(q) in keys:
                group = (q["question"], tuple(q["choices"].items()), tuple(q["required"]), q["mode"])
                groups[group].append(q)
    taken = set()
    result = []
    for group in sorted(groups.values(), key=len):
        waiting = []
        for q in rng.sample(group, len(group)):
            if q["patient_key"] in taken:
                continue
            match = next((p for p in waiting if p["patient_key"] not in taken
                          and p["patient_key"] != q["patient_key"] and p["answer"] != q["answer"]), None)
            if match is None:
                waiting.append(q)
                continue
            taken.update((q["patient_key"], match["patient_key"]))
            result.append({
                "dataset": dataset, "pair": len(result) + 1, "item_a": fingerprint(item_key(match)),
                "item_b": fingerprint(item_key(q)), "reference_a": match["answer"], "reference_b": q["answer"],
                "outputs": json.dumps({m: [runs["standard", m][item_key(x)]["answer"] for x in (match, q)]
                                       for m in models}),
            })
            if len(result) == 30:
                return result
    raise ValueError(f"Fewer than 30 nonoverlapping pairs in {dataset}")


def write_json(path, data):
    temp = path.with_suffix(path.suffix + ".new")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2))
    temp.replace(path)


def predict(task):
    cfg = {**task["config"], "backend": "vllm", "llm_port": PORT, "model_name": MODEL}
    cfg["max_tokens"] = min(cfg.get("max_tokens") or 4096, 4096)
    client = benchmark.OpenAI(base_url=os.getenv("VQA_VLLM_URL", f"http://127.0.0.1:{PORT}/v1"), api_key=os.getenv("VQA_API_KEY", "EMPTY"),
                              max_retries=1, timeout=120)
    item = task["item"]
    q = {"question": item["question"], "choices": item["choices"],
         "RequiredImageTypes": item["required"], "question_id": item["id"]}
    if task["condition"] == "options_only":
        option_lines = "\n".join(f"{k}. {v}" for k, v in q["choices"].items())
        response = client.chat.completions.create(
            model=MODEL, messages=[
                {"role": "system", "content": "Select the most plausible option. Return a JSON object containing rationale and final_answer."},
                {"role": "user", "content": option_lines + "\nReturn one option letter in final_answer."},
            ], response_format={"type": "json_object"}, max_tokens=1024,
        )
        output = benchmark.parse_llm_output(response.choices[0].message.content)
    else:
        try:
            images = benchmark.load_images(task["donor"], item["mode"], item["required"], cfg)
        except (ValueError, OSError, benchmark.nib.filebasedimages.ImageFileError) as exc:
            raise OSError("Could not prepare donor images") from exc
        if not images:
            raise OSError("Donor has no images")
        output = benchmark.call_model(client, cfg, q, images)
    choice = output["final_answer"]
    return {"status": "scored" if choice in item["choices"] else "invalid_answer",
            "prediction": choice}


def run(conditions, limit, workers):
    tasks = review.read_json(OUTPUT / "local_tasks.json")
    selected = [q for q in tasks if q["condition"] in conditions]
    if limit:
        selected = selected[:limit]
    path = OUTPUT / "local_predictions.json"
    records = review.read_json(path) if path.exists() else {}
    pending = [q for q in selected if records.get(q["id"], {}).get("status") not in {"scored", "invalid_answer"}]
    if not pending:
        print("No pending selected requests")
        return
    client = benchmark.OpenAI(base_url=os.getenv("VQA_VLLM_URL", f"http://127.0.0.1:{PORT}/v1"), api_key=os.getenv("VQA_API_KEY", "EMPTY"), max_retries=0, timeout=4)
    if MODEL not in {m.id for m in client.models.list().data}:
        raise SystemExit("Expected local MedGemma endpoint is unavailable.")
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(predict, task): task for task in pending}
        for index, future in enumerate(as_completed(futures), 1):
            task = futures[future]
            try:
                result = future.result()
            except ValueError as exc:
                result = {"status": "invalid_answer", "error_type": type(exc).__name__}
            except Exception as exc:
                result = {"status": "execution_error", "error_type": type(exc).__name__}
            records[task["id"]] = {**result, "condition": task["condition"],
                                   "dataset": task["item"]["dataset"], "type": task["item"]["type"],
                                   "reference": task["item"]["answer"], "sighted": task["sighted"],
                                   "text_only": task["text_only"]}
            write_json(path, records)
            if index % 10 == 0 or index == len(pending):
                print(f"{index}/{len(pending)} new requests recorded", flush=True)


def csv_read(name):
    with (OUTPUT / name).open(newline="") as handle:
        return list(csv.DictReader(handle))


def cluster_samples(observations, n=2000, seed=DEFAULT_SEED):
    clusters = defaultdict(lambda: [0, 0])
    for cluster, value in observations:
        clusters[cluster][0] += value
        clusters[cluster][1] += 1
    sums, counts = np.asarray(list(clusters.values())).T
    rng = np.random.default_rng(seed)
    samples = np.empty(n)
    for start in range(0, n, 500):
        stop = min(start + 500, n)
        choices = rng.integers(0, len(clusters), size=(stop - start, len(clusters)))
        samples[start:stop] = sums[choices].sum(axis=1) / counts[choices].sum(axis=1)
    return samples, float(sums.sum() / counts.sum()), len(clusters)


def cluster_stats(observations, seed=DEFAULT_SEED):
    samples, estimate, clusters = cluster_samples(observations, seed=seed)
    low, high = np.percentile(samples, (2.5, 97.5))
    return {"n": len(observations), "clusters": clusters, "estimate": estimate,
            "ci_low": float(low), "ci_high": float(high)}


def tail_probability(samples, boundary, lower):
    hits = np.sum(samples <= boundary) if lower else np.sum(samples >= boundary)
    return float((hits + 1) / (len(samples) + 1))


def add_bh(rows, column):
    minimum = 1.0
    ranked = sorted(rows, key=lambda row: row[column])
    for index in range(len(rows), 0, -1):
        row = ranked[index - 1]
        minimum = min(minimum, row[column] * len(rows) / index)
        row[column.replace("_p", "_q")] = minimum


def summarize():
    baseline_records = csv_read("offline_baselines.csv")
    baseline_index = {(r["dataset"], r["type"], r["item_key"]): r for r in baseline_records}
    baseline_differences = defaultdict(list)
    scored = defaultdict(list)
    valid_only = defaultdict(list)
    pairs = defaultdict(dict)
    for row in csv_read("historical_aligned.csv"):
        key = tuple(row[field] for field in ("dataset", "type", "analysis", "arm", "model"))
        observation = row["cluster_key"], int(row["correct"])
        scored[key].append(observation)
        if row["status"] == "scored":
            valid_only[key].append(observation)
        if row["analysis"] == "sighted_common":
            base = baseline_index[row["dataset"], row["type"], row["item_key"]]
            for name, column in (("majority", "correct"), ("uniform_chance", "uniform_chance")):
                delta = int(row["correct"]) - float(base[column])
                baseline_differences[row["dataset"], row["type"], row["model"], name].append(
                    (row["cluster_key"], delta)
                )
        if row["analysis"] == "ablation_common":
            pair_key = row["dataset"], row["type"], row["model"]
            pairs[pair_key].setdefault(row["item_key"], [row["cluster_key"], None, None])
            pairs[pair_key][row["item_key"]][1 if row["arm"] == "standard" else 2] = int(row["correct"])
    accuracy = [
        {**dict(zip(("dataset", "type", "analysis", "arm", "model"), key)), **cluster_stats(rows)}
        for key, rows in scored.items()
    ]
    csv_write(OUTPUT / "accuracy_with_ci.csv", accuracy)
    csv_write(OUTPUT / "accuracy_valid_only_sensitivity.csv", [
        {**dict(zip(("dataset", "type", "analysis", "arm", "model"), key)),
         "primary_n": len(scored[key]), **cluster_stats(rows)}
        for key, rows in valid_only.items()
    ])
    comparisons = []
    for (dataset, kind, model, metric), observations in baseline_differences.items():
        samples, estimate, clusters = cluster_samples(observations, n=10000)
        low, high = np.percentile(samples, (2.5, 97.5))
        comparisons.append({
            "dataset": dataset, "type": kind, "model": model, "baseline": metric,
            "n": len(observations), "clusters": clusters, "accuracy_minus_baseline": estimate,
            "ci_low": float(low), "ci_high": float(high),
            "above_baseline_p": tail_probability(samples, 0, True),
        })
    for metric in ("majority", "uniform_chance"):
        for in_house in (True, False):
            add_bh([r for r in comparisons if r["baseline"] == metric
                    and (r["dataset"] == "brain_mri_new") == in_house], "above_baseline_p")
    csv_write(OUTPUT / "baseline_model_comparison.csv", comparisons)

    transitions = []
    brain = {}
    for key, items in pairs.items():
        dataset, kind, model = key
        values = list(items.values())
        nv = Counter((sighted, blind) for _, sighted, blind in values)
        differences = [(cluster, sighted - blind) for cluster, sighted, blind in values]
        # Use separate patient draws for the independent brain cohorts.
        seed = DEFAULT_SEED
        if dataset in ("brain_mri_new", "pdgm_new"):
            seed = np.random.SeedSequence(DEFAULT_SEED).spawn(2)[int(dataset == "brain_mri_new")]
        samples, estimate, clusters = cluster_samples(differences, n=10000, seed=seed)
        ci90 = np.percentile(samples, (5, 95))
        transitions.append({
            "dataset": dataset, "type": kind, "model": model, "both_correct": nv[1, 1],
            "both_wrong": nv[0, 0], "image_corrected": nv[1, 0], "image_harmed": nv[0, 1],
            **cluster_stats(differences, seed=seed), "ci90_low": float(ci90[0]), "ci90_high": float(ci90[1]),
            "effect_p": min(1.0, 2 * min(tail_probability(samples, 0, True),
                                        tail_probability(samples, 0, False))),
            **{f"tost_{margin:g}_p": max(tail_probability(samples, -margin, True),
                                         tail_probability(samples, margin, False))
               for margin in (0.02, 0.05, 0.10)},
        })
        if dataset in {"pdgm_new", "brain_mri_new"}:
            brain[key] = {
                "sighted": cluster_samples([(c, s) for c, s, _ in values], n=10000, seed=seed)[:2],
                "text_only": cluster_samples([(c, b) for c, _, b in values], n=10000, seed=seed)[:2],
                "image_effect": (samples, estimate), "n": len(values),
            }
    for column in ("effect_p", "tost_0.02_p", "tost_0.05_p", "tost_0.1_p"):
        add_bh(transitions, column)
    csv_write(OUTPUT / "paired_transitions.csv", transitions)
    contrasts = []
    for kind in review.TYPES:
        for model in review.COMPARISON_MODELS:
            public = brain["pdgm_new", kind, model]
            private = brain["brain_mri_new", kind, model]
            for metric in ("sighted", "text_only", "image_effect"):
                pub_samples, pub_point = public[metric]
                priv_samples, priv_point = private[metric]
                delta = pub_samples - priv_samples
                low, high = np.percentile(delta, (2.5, 97.5))
                contrasts.append({"type": kind, "model": model, "metric": metric,
                                  "public_n": public["n"], "private_n": private["n"],
                                  "public_minus_private": pub_point - priv_point,
                                  "ci_low": float(low), "ci_high": float(high),
                                  **{f"tost_{margin:g}_p": max(tail_probability(delta, -margin, True),
                                                               tail_probability(delta, margin, False))
                                     for margin in (0.02, 0.05, 0.10)}})
    for margin in (0.02, 0.05, 0.10):
        add_bh(contrasts, f"tost_{margin:g}_p")
    csv_write(OUTPUT / "brain_cohort_contrasts.csv", contrasts)
    base = defaultdict(list)
    for row in baseline_records:
        for level, label in (("overall", ""), ("subcategory", row["subcategory"] or row["field"])):
            if level == "subcategory" and not label:
                continue
            base[row["dataset"], row["type"], level, label].append(row)
    aggregate = []
    for (dataset, kind, level, label), rows in sorted(base.items()):
        for metric in ("correct", "uniform_chance"):
            stats = cluster_stats([(row["cluster_key"], float(row[metric])) for row in rows])
            aggregate.append({"dataset": dataset, "type": kind, "level": level,
                              "label": label, "baseline": "majority" if metric == "correct" else metric, **stats})
    csv_write(OUTPUT / "baseline_summary.csv", aggregate)

    rads = defaultdict(list)
    strict = set()
    if (OUTPUT / "rads_pair_input_check.csv").exists():
        strict = {(r["dataset"], r["pair"], r["model"]) for r in csv_read("rads_pair_input_check.csv")
                  if r["metadata_status"] == "same_prompt_and_image_count"}
    for row in csv_read("rads_historical_pairs.csv"):
        for model, (a, b) in json.loads(row["outputs"]).items():
            dataset, pair = row["dataset"], row["pair"]
            record = (pair, a, b, row["reference_a"], row["reference_b"])
            rads[dataset, model, "all_pairs"].append(record)
            if (dataset, pair, model) in strict:
                rads[dataset, model, "matched_prompt_and_image_count"].append(record)
    aggregate = []
    for (dataset, model, subset), rows in sorted(rads.items()):
        for metric, observations in {
            "both_correct": [(p, int(a == ra and b == rb)) for p, a, b, ra, rb in rows],
            "follows_own_reference": [(p, (int(a == ra) + int(b == rb)) / 2) for p, a, b, ra, rb in rows],
            "follows_other_reference": [(p, (int(a == rb) + int(b == ra)) / 2) for p, a, b, ra, rb in rows],
        }.items():
            aggregate.append({"dataset": dataset, "model": model, "subset": subset, "metric": metric,
                              **cluster_stats(observations)})
    csv_write(OUTPUT / "rads_historical_summary.csv", aggregate)
    local = OUTPUT / "local_predictions.json"
    if not local.exists():
        print("Offline artifacts summarized; no local predictions yet.")
        return
    records = review.read_json(local)
    grouped = defaultdict(list)
    for task in review.read_json(OUTPUT / "local_tasks.json"):
        record = records.get(task["id"], {})
        grouped[task["condition"], task["item"]["dataset"], task["item"]["type"]].append((task, record))
    rows = []
    for (condition, dataset, kind), group in sorted(grouped.items()):
        valid = [(task, r) for task, r in group if r.get("status") in {"scored", "invalid_answer"}]
        if not valid:
            continue
        for metric in ("historical_sighted", "historical_text_only", "original_reference_match",
                       "delta_from_sighted", "delta_from_text_only", "changed_from_sighted", "invalid_output"):
            observations = []
            for task, record in valid:
                correct = record.get("prediction") == record["reference"]
                value = {
                    "historical_sighted": record["sighted"] == record["reference"],
                    "historical_text_only": record["text_only"] == record["reference"],
                    "original_reference_match": correct,
                    "delta_from_sighted": int(correct) - int(record["sighted"] == record["reference"]),
                    "delta_from_text_only": int(correct) - int(record["text_only"] == record["reference"]),
                    "changed_from_sighted": record["status"] == "scored" and record["prediction"] != record["sighted"],
                    "invalid_output": record["status"] == "invalid_answer",
                }[metric]
                observations.append((task["item"]["patient_key"], int(value)))
            rows.append({"condition": condition, "dataset": dataset, "type": kind, "metric": metric,
                         "planned": len(group), "missing_or_execution_error": len(group) - len(valid),
                         **cluster_stats(observations)})
        parsed = [(task["item"]["patient_key"], int(r["prediction"] == r["reference"]))
                  for task, r in valid if r["status"] == "scored"]
        if parsed:
            rows.append({"condition": condition, "dataset": dataset, "type": kind,
                         "metric": "original_reference_match_valid_only", "planned": len(group),
                         "missing_or_execution_error": len(group) - len(valid), **cluster_stats(parsed)})
    if rows:
        csv_write(OUTPUT / "local_summary.csv", rows)
    print(f"Summarized {len(records)} local records.")


def liver_ct_order_sensitivity():
    dataset = "liver_ct"
    rows = []

    def normalize(text):
        return " ".join(str(text).casefold().split())

    def semantic_key(path, question, mode):
        key = review.question_key(dataset, path, question, question["correct_answer"])
        choices = question["choices"]
        return (key[0], normalize(question["question"]), tuple(sorted(map(normalize, choices.values()))),
                normalize(choices[question["correct_answer"]]), tuple(question.get("RequiredImageTypes", [])), mode)

    for kind in review.TYPES:
        bank = read_bank(dataset, kind)
        reference = {semantic_key(case["img_path"], q, case["mode"]): (patient, key[0])
                     for key, (patient, q, case) in bank.items()}
        if len(reference) != len(bank):
            raise ValueError("Ambiguous Liver CT semantic key.")
        runs = {}
        for arm, models in (("standard", review.MAIN_MODELS), ("blind", review.COMPARISON_MODELS)):
            for model in models:
                run = {}
                doc = review.read_json(result_file(dataset, kind, model, arm))
                for case in doc["cases"]:
                    for q in case["questions"]:
                        if status(q) not in {"scored", "invalid_answer"}:
                            continue
                        key = semantic_key(case["img_path"], q, case["mode"])
                        if key in reference:
                            selected = q["choices"].get(q.get("llm_answer"))
                            if key in run:
                                raise ValueError("Ambiguous historical Liver CT semantic key.")
                            run[key] = int(selected is not None and normalize(selected) == key[3])
                runs[arm, model] = run
        groups = {
            "sighted_common": [("standard", model) for model in review.MAIN_MODELS],
            "ablation_common": [(arm, model) for arm in ("standard", "blind")
                                for model in review.COMPARISON_MODELS],
        }
        for analysis, group in groups.items():
            common = set.intersection(*(set(runs[run]) for run in group))
            for arm, model in group:
                outcomes = [(reference[k][0] or reference[k][1], runs[arm, model][k]) for k in sorted(common)]
                rows.append({"type": kind, "analysis": analysis, "arm": arm, "model": model,
                             **cluster_stats(outcomes)})
    csv_write(OUTPUT / "liver_ct_order_sensitivity.csv", rows)
    print(f"Summarized {len(rows)} Liver CT option-order sensitivity cells.")


def rads_input_check():
    """Reconstruct prompt metadata without decoding or displaying patient images."""
    from math import ceil

    source = review.read_json(OUTPUT / "source_inventory.json")
    declared = {(r["dataset"], r["model"]): r for r in source
              if r["arm"] == "standard" and r["type"] == "general"}
    pairs = defaultdict(list)
    for row in csv_read("rads_historical_pairs.csv"):
        pairs[row["dataset"]].append(row)
    results = []
    for dataset, group in pairs.items():
        wanted = {r[label] for r in group for label in ("item_a", "item_b")}
        pool = review.candidates(dataset, review.COHORTS[dataset][1])["general"]
        items = {fingerprint(item_key(q)): q for items in pool.values() for q in items
                 if fingerprint(item_key(q)) in wanted}

        def metadata(item, cfg):
            path = Path(item["path"])
            mode, required = item["mode"], item["required"]
            labels = []
            per_grid = cfg.get("pil_grid_size", 6) ** 2
            if mode == "pil":
                for label in required:
                    files = review.image_files(path, mode, label, cfg)
                    if not files:
                        raise ValueError("Missing phase")
                    labels.extend([label] * ceil(len(files) / per_grid))
                return len(labels), labels
            files = [str(path)] if path.is_file() else [
                review.image_files(path, mode, label, cfg)[0] for label in required
            ]
            count = 0
            for file in files:
                depth = benchmark.nib.load(file).shape[2] - cfg.get("nifti_skip_slices", 11)
                if not 0 < depth <= cfg.get("max_slices", 800):
                    raise ValueError("Ineligible slice count")
                cap = cfg.get("ct_n_slices", 144) if cfg.get("nifti_mode") == "ct_lung" else 144
                count += ceil(min(depth, cap) / 36)
            return count, labels

        historical_questions = {}
        for model in json.loads(group[0]["outputs"]):
            doc = review.read_json(RESULTS / declared[dataset, model]["file"])
            indexed = {}
            for case in doc["cases"]:
                for q in case["questions"]:
                    if status(q) != "scored":
                        continue
                    key = review.question_key(dataset, case["img_path"], q, q["correct_answer"])
                    item_hash = fingerprint(key)
                    if item_hash in wanted:
                        indexed[item_hash] = q
            historical_questions[model] = indexed
        for row in group:
            a, b = items[row["item_a"]], items[row["item_b"]]
            for model in json.loads(row["outputs"]):
                cfg = declared[dataset, model]["config"]
                split = cfg.get("image_grid_split", 1)
                try:
                    count_a, labels_a = metadata(a, cfg)
                    count_b, labels_b = metadata(b, cfg)
                    actual = historical_questions[model]
                    template_a = benchmark.build_user_prompt(actual[row["item_a"]], split)
                    template_b = benchmark.build_user_prompt(actual[row["item_b"]], split)
                    matches = template_a == template_b and labels_a == labels_b
                    state = "same_prompt_and_image_count" if matches and count_a == count_b else (
                        "same_prompt_different_image_count" if matches else "different_prompt_or_phase_labels")
                except (ValueError, OSError, IndexError, benchmark.nib.filebasedimages.ImageFileError):
                    state, count_a, count_b = "metadata_unavailable", None, None
                results.append({"dataset": dataset, "pair": row["pair"], "model": model,
                                "manifest_a": row["item_a"], "manifest_b": row["item_b"],
                                "images_a": count_a * split ** 2 if count_a is not None else "",
                                "images_b": count_b * split ** 2 if count_b is not None else "",
                                "metadata_status": state})
        print(dataset, "paired metadata checked", flush=True)
    csv_write(OUTPUT / "rads_pair_input_check.csv", results)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["prepare", "run", "summarize", "order-sensitivity", "rads-input-check"])
    parser.add_argument("--condition", action="append", choices=["options_only", "wrong_image"])
    parser.add_argument("--limit", type=int)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    os.umask(0o077)
    OUTPUT.mkdir(mode=0o700, exist_ok=True)
    if args.command == "prepare":
        if (OUTPUT / "local_predictions.json").exists():
            raise SystemExit("Keep the frozen task file for existing predictions.")
        prepare()
    elif args.command == "summarize":
        summarize()
    elif args.command == "order-sensitivity":
        liver_ct_order_sensitivity()
    elif args.command == "rads-input-check":
        rads_input_check()
    else:
        run(args.condition or ["options_only", "wrong_image"], args.limit, args.workers)


if __name__ == "__main__":
    main()
