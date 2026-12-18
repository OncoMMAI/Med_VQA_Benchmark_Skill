"""Freeze the original and quality-screened 500-item control panels without model calls."""

import csv
import hashlib
import json
import os
import random
from collections import Counter
from pathlib import Path

import prepare_revision_expanded as prep

ROOT = prep.revision.ROOT
ARTIFACTS = Path(os.getenv("VQA_ARTIFACTS_DIR", ROOT / "artifacts"))
SOURCE = ARTIFACTS / "revision_expanded/matched_control_requests.json"
QUALITY = ARTIFACTS / "revision_controls_aligned_500/anchor_quality_scope.csv"
RISK = ARTIFACTS / "revision_filter_risk_full/item_risk_scores.csv"
OUT = ARTIFACTS / "revision_control_panels"
CONDITIONS = ("sighted", "wrong_image", "text_only", "options_only")


def read_csv(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def item_id(item):
    return prep.revision.fingerprint(prep.revision.item_key(item))


def build_tasks(wrong):
    tasks = []
    for task in wrong:
        for condition in CONDITIONS:
            tasks.append(task if condition == "wrong_image" else
                         prep.task_row(task["item"], condition, task["config"]))
    return tasks


def linked_sequence(path):
    name = Path(path).name.lower()
    if "_fla_" in name or "flair" in name:
        return "FLAIR"
    if "_t1ca_" in name:
        return "T1ce"
    raise ValueError("Unrecognized in-house linked MRI sequence.")


def matching_linked_sequence(item, donor):
    return (item["dataset"] != "brain_mri_new"
            or linked_sequence(item["path"]) == linked_sequence(donor["path"]))


def same_donor_sequence(task):
    return matching_linked_sequence(task["item"], {"path": task["donor"]})


def verify(wrong, require_linked_sequence=False):
    for dataset in prep.review.COHORTS:
        rows = [task for task in wrong if task["item"]["dataset"] == dataset]
        assert len(rows) == len({t["item"]["patient_key"] for t in rows}) == prep.N
        assert len({t["donor_patient_key"] for t in rows}) == prep.N
        for t in rows:
            i = t["item"]
            cfg = json.dumps(t["config"], sort_keys=True)
            assert i["type"] == "specific" and i["patient_key"] != t["donor_patient_key"]
            expected = prep.signature(i, cfg)
            actual = prep.image_signature(t["donor"], i["mode"], tuple(i["required"]), cfg)
            assert expected is not None and actual == expected
            if require_linked_sequence:
                assert same_donor_sequence(t)
    assert len({t["id"] for t in wrong}) == len(wrong) == 500


def replace(dataset, original, keep, risk, rng):
    folder = prep.review.COHORTS[dataset][1]
    cfg = original[0]["config"]
    encoded = json.dumps(cfg, sort_keys=True)
    preserved = [t for t in keep if same_donor_sequence(t)]
    rematch = [t["item"] for t in keep if not same_donor_sequence(t)]
    reserved_donors = {t["donor_patient_key"] for t in preserved}
    original_patients = {t["item"]["patient_key"] for t in original}
    original_keys = {item_id(t["item"]) for t in original}
    all_rows = prep.flatten(prep.review.candidates(dataset, folder)["specific"])
    eligible = [i for i in all_rows if prep.signature(i, encoded)]
    pool = [
        i for i in eligible if i["patient_key"] not in original_patients and item_id(i) not in original_keys
        and risk.get((dataset, item_id(i)), 4) <= 2
    ]
    donors = [i for i in eligible if i["patient_key"] not in reserved_donors]
    n = prep.N - len(keep)
    if len({i["patient_key"] for i in pool}) < n:
        # A different eligible item from an excluded anchor patient can fill a
        # slot if patient-disjoint sampling from new patients is too restrictive.
        kept_patients = {t["item"]["patient_key"] for t in keep}
        pool = [
            i for i in eligible if i["patient_key"] not in kept_patients and item_id(i) not in original_keys
            and risk.get((dataset, item_id(i)), 4) <= 2
        ]
    for _ in range(30):
        selected = rematch + prep.by_patient_sample(pool, [], n, rng)
        try:
            matched = prep.donor_matches(selected, donors, encoded, rng, compatible=matching_linked_sequence)
        except ValueError:
            continue
        assigned = [prep.task_row(i, "wrong_image", cfg, d) for i, d in zip(selected, matched)]
        return preserved + assigned[:len(rematch)], assigned[len(rematch):]
    raise RuntimeError(f"No feasible donor assignment for {dataset}.")


def main():
    os.umask(0o077)
    OUT.mkdir(parents=True, exist_ok=True)
    source = json.loads(SOURCE.read_text())
    original = [t for t in source if t["condition"] == "wrong_image"]
    quality = {r["anchor_id"]: r for r in read_csv(QUALITY)}
    risk = {(r["dataset"], r["item_key"]): int(r["risk"]) for r in read_csv(RISK)
            if r["type"] == "specific" and r["inventory_unavailable"] == "False"}
    assert set(quality) == {t["id"].rsplit("-", 1)[0] for t in original}
    rng = random.Random(prep.SEED)
    screened = []
    summary = []
    for dataset in prep.review.COHORTS:
        full = [t for t in original if t["item"]["dataset"] == dataset]
        keep = [t for t in full if quality[t["id"].rsplit("-", 1)[0]][
            "retain_if_no_low_incorrect_or_high_risk"] == "1"]
        kept, added = replace(dataset, full, keep, risk, rng)
        screened.extend(kept + added)
        summary.append({"dataset": dataset, "original_n": len(full), "retained_n": len(keep),
                        "replaced_n": len(added), "screened_n": len(keep) + len(added),
                        "original_donor_sequence_mismatches": sum(not same_donor_sequence(t) for t in full),
                        "retained_anchors_with_rematched_donor": sum(not same_donor_sequence(t) for t in keep)})
    verify(original)
    verify(screened, require_linked_sequence=True)
    assert all(r["retained_n"] + r["replaced_n"] == r["screened_n"] for r in summary)
    for name, rows in (("original_500", original), ("screened_500", screened)):
        tasks = build_tasks(rows)
        assert len({t["id"] for t in tasks}) == 2000
        assert Counter(t["condition"] for t in tasks) == dict.fromkeys(CONDITIONS, 500)
        prep.revision.write_json(OUT / f"{name}.json", tasks)
    prep.revision.csv_write(OUT / "coverage.csv", summary)
    prep.revision.write_json(OUT / "provenance.json", {
        "source_manifest_sha256": digest(SOURCE),
        "audit_mask_sha256": digest(QUALITY),
        "risk_scores_sha256": digest(RISK),
        "original_500_sha256": digest(OUT / "original_500.json"),
        "screened_500_sha256": digest(OUT / "screened_500.json"),
        "seed": prep.SEED, "question_type": "report-derived", "items_per_cohort": prep.N,
        "screen": "Remove anchors with risk >=3, any saved radiologist score <=2, or an incorrect reference verdict.",
        "sampling": "Use resolvable montage metadata and risk <=2; sample by patient without inspecting model correctness.",
        "retained_donors": "Reuse original donors for shared anchors with matching sequences. Rematch in-house T1ce/FLAIR mismatches.",
        "images": "Verified by path, header, configured rendering signature and required sequence labels; no pixels inspected.",
    })
    for r in summary:
        print(r)


if __name__ == "__main__":
    main()
