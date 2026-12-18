"""Freeze and verify the expanded revision design without model calls."""
from pathlib import Path

import argparse
import json
import os
import random
import sqlite3
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import combinations
from math import ceil

import revision_experiments as revision

review = revision.review
benchmark = revision.benchmark
OUTPUT = Path(os.getenv("VQA_ARTIFACTS_DIR", revision.ROOT / "artifacts")) / "revision_expanded"
N = 100
SEED = 42


@lru_cache(maxsize=None)
def image_signature(path, mode, required, encoded_config):
    cfg = json.loads(encoded_config)
    path = revision.ROOT / path
    if mode == "pil":
        size = cfg.get("pil_grid_size", 6) ** 2
        labels = []
        for label in required:
            files = review.image_files(path, mode, label, cfg)
            if not files:
                return None
            labels.extend([label] * ceil(len(files) / size))
        return (len(labels), tuple(labels)) if labels else None
    if path.is_file():
        files = [str(path)]
    else:
        lists = [review.image_files(path, mode, label, cfg) for label in required]
        if not lists or not all(lists):
            return None
        files = [matches[0] for matches in lists]
    total = 0
    for file in files:
        try:
            shape = benchmark.nib.load(file).shape
        except (ValueError, OSError, benchmark.nib.filebasedimages.ImageFileError):
            return None
        skip = cfg.get("nifti_skip_slices", 11)
        lung = cfg.get("nifti_mode") == "ct_lung"
        crop = cfg.get("nifti_crop", 5 if lung else 30)
        if len(shape) != 3 or min(shape[:2]) <= 2 * crop:
            return None
        depth = shape[2] - skip
        if not 0 < depth <= cfg.get("max_slices", 800):
            return None
        cap = cfg.get("ct_n_slices", 144) if lung else 144
        total += ceil(min(depth, cap) / 36)
    return total, ()


def signature(item, cfg):
    return image_signature(item["path"], item["mode"], tuple(item["required"]), cfg)


def flatten(pool):
    return [q for items in pool.values() for q in items]


def by_patient_sample(rows, existing, target, rng):
    selected = list(existing)
    used = {q["patient_key"] for q in selected}
    if len(used) != len(selected):
        raise ValueError("Duplicate patient in the existing sample.")
    groups = defaultdict(list)
    for q in rows:
        if q["patient_key"] not in used:
            groups[q["patient_key"]].append(q)
    return selected + [
        rng.choice(groups[key]) for key in rng.sample(sorted(groups), target - len(selected))
    ]


def donor_matches(anchors, rows, cfg, rng, compatible=None):
    inventory = defaultdict(dict)
    for item in rows:
        inventory[item["mode"]].setdefault((item["patient_key"], item["path"]), item)
    choices = []
    for item in anchors:
        required = tuple(item["required"])
        original = signature(item, cfg)
        candidates = defaultdict(list)
        for (patient, path), donor in inventory[item["mode"]].items():
            if patient == item["patient_key"] or (compatible and not compatible(item, donor)):
                continue
            if image_signature(path, donor["mode"], required, cfg) == original:
                candidates[patient].append(donor)
        choices.append([(p, rng.choice(candidates[p])) for p in rng.sample(sorted(candidates), len(candidates))])

    # Find a full assignment with unique donor patients across the cohort.
    assigned = {}
    donors = {}

    def assign(index, seen):
        for patient, donor in choices[index]:
            if patient in seen:
                continue
            seen.add(patient)
            if patient not in assigned or assign(assigned[patient], seen):
                assigned[patient] = index
                donors[index] = donor
                return True
        return False

    for index in sorted(range(len(anchors)), key=lambda i: len(choices[i])):
        if not assign(index, set()):
            raise ValueError(f"Could not assign {len(anchors)} distinct donors.")
    return [donors[i] for i in range(len(anchors))]


def pair_groups(rows, cfg):
    groups = defaultdict(list)
    for item in rows:
        metadata = signature(item, cfg)
        if metadata:
            key = (item["question"], tuple(item["choices"].items()), tuple(item["required"]),
                   item["mode"], metadata)
            groups[key].append(item)
    return [qs for qs in groups.values() if len({q["answer"] for q in qs}) > 1]


def build_pairs(rows, historical, cfg, rng):
    groups = pair_groups(rows, cfg)
    uses = Counter()
    used_pairs = set()
    selected = []

    def add(a, b, disjoint):
        akey, bkey = a["patient_key"], b["patient_key"]
        key = tuple(sorted((akey, bkey)))
        if akey == bkey or a["answer"] == b["answer"] or key in used_pairs:
            return False
        selected.append({"a": a, "b": b, "disjoint_primary": disjoint})
        used_pairs.add(key)
        uses.update((akey, bkey))
        return True

    # Prioritize fully reusable pairs, then expand with other canonical items.
    for keep in (lambda q: revision.item_key(q) in historical, lambda q: True):
        for group in sorted(groups, key=len):
            waiting = []
            for item in rng.sample(group, len(group)):
                if uses[item["patient_key"]] or not keep(item):
                    continue
                partner = next((q for q in waiting if not uses[q["patient_key"]]
                                and q["patient_key"] != item["patient_key"] and q["answer"] != item["answer"]), None)
                if partner is None:
                    waiting.append(item)
                    continue
                add(partner, item, True)
                if len(selected) == N:
                    return selected
    # Additional unique pairs can reuse a patient. Keep them descriptive.
    while len(selected) < N:
        previous = len(selected)
        for group in sorted(groups, key=len, reverse=True):
            ordered = sorted(group, key=lambda q: (uses[q["patient_key"]], q["patient_key"]))
            for a, b in combinations(ordered, 2):
                if add(a, b, False):
                    break
            if len(selected) == N:
                return selected
        if len(selected) == previous:
            raise ValueError("Could not build 100 distinct cross-patient RADS pairs.")
    return selected


def good_prediction(rows, item):
    record = rows.get(revision.item_key(item))
    return record["answer"] if record and record["status"] == "scored" else None


def load_results(dataset, kind, bank):
    models = review.COMPARISON_MODELS if dataset == "brain_mri_new" else review.MAIN_MODELS
    records, configs, inventory = {}, {}, []
    for arm, roster in (("standard", models), ("blind", review.COMPARISON_MODELS)):
        for model in roster:
            key = arm, model
            records[key], counts, cfg, digest, declared = revision.index_result(
                dataset, kind, model, arm, bank)
            configs[key] = cfg
            inventory.append({
                "dataset": dataset, "type": kind, "arm": arm, "model": model,
                "counts": dict(counts), "sha256": digest, "config": cfg, "declared_run": declared,
                "file": str(revision.result_file(dataset, kind, model, arm).relative_to(revision.RESULTS)),
            })
    return records, configs, inventory


def cluster_key(item):
    return revision.fingerprint((item["dataset"], item["patient_key"]))


def baseline_rows(dataset, kind, sampled, bank):
    by_key = {revision.fingerprint(revision.item_key(q)) for q in sampled}
    # Canonical reference bank, with the evaluation patient's questions left out.
    return [r for r in revision.majority_rows(dataset, kind, set(bank), bank)
            if r["item_key"] in by_key]


def task_row(item, condition, cfg, donor=None):
    date_free_id = revision.fingerprint(revision.item_key(item))[:24]
    return {"id": f"{date_free_id}-{condition}", "condition": condition, "item": item,
            "config": cfg, **({"donor": donor["path"], "donor_patient_key": donor["patient_key"]}
                             if donor is not None else {})}


def prepare():
    panel = review.read_json(review.STATE / "panel.json")["items"]
    rng = random.Random(SEED)
    options, wrong, rads, queued, offline, audit_rows, inventory = [], [], [], {}, [], [], []
    for dataset, (_, folder) in review.COHORTS.items():
        candidates = review.candidates(dataset, folder)
        by_kind = {}
        for kind in review.TYPES:
            bank = revision.read_bank(dataset, kind)
            records, configs, sources = load_results(dataset, kind, bank)
            inventory.extend(sources)
            cfg = configs["standard", "gemma27"]
            encoded = json.dumps(cfg, sort_keys=True)
            pool = flatten(candidates[kind])
            # Retain all audit items with available model inputs. Replace only
            # an item that fails this offline check, within its own stratum.
            held = [q for q in panel if q["dataset"] == dataset and q["type"] == kind
                    and signature(q, encoded)]
            if len(held) < N // 2:
                held = by_patient_sample([q for q in pool if signature(q, encoded)], held, N // 2, rng)
            for item in held:
                options.append(task_row(item, "options_only", cfg))
            by_kind[kind] = bank, records, cfg, encoded, pool, held

        bank, records, cfg, encoded, pool, held = by_kind["specific"]
        eligible = [q for q in pool if signature(q, encoded)]
        additional = [q for q in eligible if good_prediction(records["standard", "gemma27"], q) is not None]
        anchors = by_patient_sample(additional, held, N, rng)
        donors = donor_matches(anchors, eligible, encoded, rng)
        for item, donor in zip(anchors, donors):
            wrong.append(task_row(item, "wrong_image", cfg, donor))

        bank, records, cfg, encoded, pool, held_gen = by_kind["general"]
        full = set.intersection(*(
            {k for k, row in values.items() if row["status"] == "scored"}
            for (arm, _), values in records.items() if arm == "standard"
        ))
        selected = build_pairs(pool, full, encoded, rng)
        for index, pair in enumerate(selected, 1):
            a, b = pair["a"], pair["b"]
            prior = {model: [good_prediction(values, item) for item in (a, b)]
                     for (arm, model), values in records.items() if arm == "standard"}
            rads.append({"dataset": dataset, "pair": index, **pair, "historical": prior,
                         "all_models_available": all(None not in values for values in prior.values())})
            for item in (a, b):
                for condition in ("sighted", "text_only"):
                    task = task_row(item, condition, cfg)
                    queued[task["id"]] = task

        for kind, items in (("general", held_gen), ("specific", anchors)):
            bank, records, cfg, _, _, _ = by_kind[kind]
            for row in baseline_rows(dataset, kind, items, bank):
                offline.append(row)
            for item in items:
                for condition, arm in (("sighted", "standard"), ("text_only", "blind")):
                    task = task_row(item, condition, cfg)
                    queued[task["id"]] = task
                    audit_rows.append({"dataset": dataset, "type": kind,
                                       "item_key": revision.fingerprint(revision.item_key(item)),
                                       "cluster_key": cluster_key(item), "condition": condition,
                                       "historical_available": int(good_prediction(records[arm, "gemma27"], item) is not None),
                                       "in_options_only": int(item in by_kind[kind][5])})
        print(dataset, "100 RADS pairs, 100 wrong-image tasks, 100 options-only tasks", flush=True)
    tasks = options + wrong + list(queued.values())
    validate(options, wrong, rads, tasks)
    revision.write_json(OUTPUT / "options_only.json", options)
    revision.write_json(OUTPUT / "wrong_image.json", wrong)
    revision.write_json(OUTPUT / "rads_pairs.json", rads)
    revision.write_json(OUTPUT / "local_request_manifest.json", tasks)
    revision.write_json(OUTPUT / "source_inventory.json", inventory)
    revision.csv_write(OUTPUT / "historical_coverage.csv", audit_rows)
    revision.csv_write(OUTPUT / "baseline_items.csv", offline)
    summarize_baselines(offline)
    save_coverage(options, wrong, rads, tasks)
    audit_progress()


def validate(options, wrong, pairs, tasks):
    assert len({task["id"] for task in tasks}) == len(tasks)
    for dataset in review.COHORTS:
        opt = [q for q in options if q["item"]["dataset"] == dataset]
        neg = [q for q in wrong if q["item"]["dataset"] == dataset]
        matched = [p for p in pairs if p["dataset"] == dataset]
        assert len(opt) == len(neg) == len(matched) == N
        assert Counter(q["item"]["type"] for q in opt) == {k: N // 2 for k in review.TYPES}
        assert len({q["item"]["patient_key"] for q in opt}) == N
        assert len({q["item"]["patient_key"] for q in neg}) == N
        assert len({q["donor_patient_key"] for q in neg}) == N
        for q in neg:
            item = q["item"]
            cfg = json.dumps(q["config"], sort_keys=True)
            assert q["donor_patient_key"] != item["patient_key"]
            assert signature(item, cfg) == image_signature(q["donor"], item["mode"], tuple(item["required"]), cfg)
        pair_ids = set()
        disjoint = set()
        for p in matched:
            a, b = p["a"], p["b"]
            ids = tuple(sorted((a["patient_key"], b["patient_key"])))
            assert ids not in pair_ids and ids[0] != ids[1] and a["answer"] != b["answer"]
            assert (a["question"], list(a["choices"].items()), a["mode"], a["required"]) == (
                b["question"], list(b["choices"].items()), b["mode"], b["required"])
            pair_ids.add(ids)
            if p["disjoint_primary"]:
                assert not set(ids) & disjoint
                disjoint.update(ids)


def summarize_baselines(rows):
    groups = defaultdict(list)
    for row in rows:
        for level, label in (("overall", ""), ("subcategory", row["subcategory"] or row["field"])):
            if level == "overall" or label:
                groups[row["dataset"], row["type"], level, label].append(row)
    summaries = []
    for (dataset, kind, level, label), members in sorted(groups.items()):
        for metric, col in (("majority", "correct"), ("uniform_chance", "uniform_chance")):
            stats = revision.cluster_stats([(r["cluster_key"], float(r[col])) for r in members])
            summaries.append({"dataset": dataset, "type": kind, "level": level,
                              "label": label, "baseline": metric, **stats})
    revision.csv_write(OUTPUT / "baseline_summary.csv", summaries)


def save_coverage(options, wrong, rads, tasks):
    output = []
    for dataset in review.COHORTS:
        pairs = [p for p in rads if p["dataset"] == dataset]
        cohort_tasks = [t for t in tasks if t["item"]["dataset"] == dataset]
        counts = Counter(t["condition"] for t in cohort_tasks)
        output.append({
            "dataset": dataset, "rads_pairs": len(pairs),
            "rads_patient_disjoint_pairs": sum(p["disjoint_primary"] for p in pairs),
            "rads_unique_patients": len({p[k]["patient_key"] for p in pairs for k in ("a", "b")}),
            "rads_all_historical_models_available": sum(p["all_models_available"] for p in pairs),
            "options_only": counts["options_only"], "wrong_image": counts["wrong_image"],
            "sighted": counts["sighted"], "text_only": counts["text_only"],
            "pending_requests": len(cohort_tasks),
        })
    revision.csv_write(OUTPUT / "coverage.csv", output)


def audit_progress():
    path = review.STATE / "review.sqlite3"
    with sqlite3.connect(path.as_uri() + "?mode=ro", uri=True) as db:
        rows = db.execute("SELECT reviewer, item, reference_check FROM ratings WHERE reference_check IS NOT NULL").fetchall()
    panel = review.read_json(review.STATE / "panel.json")["items"]
    completed = Counter(item for _, item, _ in rows)
    revision.write_json(OUTPUT / "radiologist_audit_status.json", {
        "panel_items": len(panel), "completed_reviews": len(rows),
        "reviewers_with_completed_reviews": len({r[0] for r in rows}),
        "items_with_two_or_more_reviews": sum(n >= 2 for n in completed.values()),
    })


def summarize_ready_inputs():
    options = review.read_json(OUTPUT / "options_only.json")
    wrong = review.read_json(OUTPUT / "wrong_image.json")
    pairs = review.read_json(OUTPUT / "rads_pairs.json")
    requests = review.read_json(OUTPUT / "local_request_manifest.json")
    validate(options, wrong, pairs, requests)
    control_items = {revision.item_key(t["item"]) for t in options + wrong}
    core = [t for t in requests if revision.item_key(t["item"]) in control_items]
    assert len(core) == 2500
    by_condition = Counter(t["condition"] for t in core)
    assert by_condition == {"options_only": 500, "wrong_image": 500, "sighted": 750, "text_only": 750}
    revision.write_json(OUTPUT / "matched_control_requests.json", core)
    remaining = [t for t in requests if revision.item_key(t["item"]) not in control_items]
    revision.write_json(OUTPUT / "rads_optional_replay_requests.json", remaining)

    groups = defaultdict(list)
    coverage = []
    for p in pairs:
        for model, (left, right) in p["historical"].items():
            a, b = p["a"]["answer"], p["b"]["answer"]
            reusable = left is not None and right is not None
            coverage.append({"dataset": p["dataset"], "pair": p["pair"], "model": model,
                             "disjoint_primary": int(p["disjoint_primary"]),
                             "left_available": int(left is not None), "right_available": int(right is not None),
                             "both_available": int(reusable), "left_ref": a, "right_ref": b,
                             "left_prediction": left or "", "right_prediction": right or ""})
            if reusable and p["all_models_available"]:
                groups[p["dataset"], model, "all_model_common"].append((p["pair"], left, right, a, b))
                if p["disjoint_primary"]:
                    groups[p["dataset"], model, "patient_disjoint"].append((p["pair"], left, right, a, b))
    revision.csv_write(OUTPUT / "rads_historical_coverage.csv", coverage)
    summary = []
    for (dataset, model, subset), rows in sorted(groups.items()):
        for metric, values in {
            "both_correct": [(i, int(x == a and y == b)) for i, x, y, a, b in rows],
            "tracks_patient_reference": [(i, (int(x == a) + int(y == b)) / 2) for i, x, y, a, b in rows],
            "tracks_other_patient_reference": [(i, (int(x == b) + int(y == a)) / 2) for i, x, y, a, b in rows],
        }.items():
            # Keep intervals on the patient-disjoint group, since extra
            # pairs reuse patients and are descriptive.
            if subset == "patient_disjoint":
                stats = revision.cluster_stats(values)
            else:
                stats = {"n": len(values), "clusters": "",
                         "estimate": sum(v for _, v in values) / len(values), "ci_low": "", "ci_high": ""}
            summary.append({"dataset": dataset, "model": model, "subset": subset, "metric": metric, **stats})
    revision.csv_write(OUTPUT / "rads_historical_summary.csv", summary)
    audit_progress()
    print(f"Verified 500 pairs, 1,000 new controls and {len(core)} core requests. "
          f"{len(remaining)} additional RADS replay requests are separate.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    OUTPUT.mkdir(mode=0o700, exist_ok=True)
    if args.verify:
        summarize_ready_inputs()
    elif (OUTPUT / "local_request_manifest.json").exists():
        raise SystemExit("Expanded request manifest already frozen. Use --verify to recheck.")
    else:
        prepare()
        summarize_ready_inputs()
