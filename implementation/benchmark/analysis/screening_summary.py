"""Verify frozen screening and summarize cached predictions and reader audits."""
import os
from pathlib import Path
import csv
import hashlib
import json
import sqlite3
from collections import Counter, defaultdict

from benchmark.evaluation.paired_evaluation import ROOT, cluster_stats, fingerprint, read_bank, review
from benchmark.screening.screen_questions import CUTOFF, FOLDERS, risk_prompt
from benchmark.screening.filter_questions import MODEL

ART = Path(os.getenv("VQA_ARTIFACTS_DIR", ROOT / "artifacts"))
OUT = ART / "screening_analysis"
STATE = ART / "radiologist_review"


def records(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def write(name, rows):
    with (OUT / f"{name}.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def update(counter, row):
    counter["n"] += 1
    counter["correct"] += int(row["correct"])
    counter["other_status"] += row["status"] != "scored"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    frozen = ART / "filter_risk_full/item_risk_scores.csv"
    decisions = defaultdict(set)
    for row in records(frozen):
        decision = "exclude" if int(row["risk"]) >= CUTOFF else "keep"
        if decision != row["decision"]:
            raise ValueError("Frozen decision disagrees with risk threshold")
        decisions[row["dataset"], row["type"], row["item_key"]].add(decision)

    panel = {}
    for item in json.loads((STATE / "panel.json").read_text())["items"]:
        key = item["dataset"], item["type"], fingerprint(
            review.question_key(item["dataset"], item["path"], item, item["answer"])
        )
        panel[item["id"]] = key

    with sqlite3.connect((STATE / "review.sqlite3").as_uri() + "?mode=ro", uri=True) as db:
        ratings = defaultdict(list)
        for item, score, verdict, flags, reason in db.execute(
            "SELECT item, score, reference_check, quality_flags, failure_reason FROM ratings"
        ):
            ratings[item].append((score, verdict, flags, reason))
        latest = db.execute("SELECT max(updated_at) FROM ratings").fetchone()[0]

    audit = defaultdict(Counter)
    reasons = Counter()
    agreement = defaultdict(Counter)
    verified = set()
    for item, key in panel.items():
        cohort, kind, _ = key
        outcome = decisions.get(key, set())
        decision = next(iter(outcome)) if len(outcome) == 1 else "unresolved"
        complete = [r for r in ratings[item] if r[1] and r[2] is not None]
        scores = [r[0] for r in ratings[item]]
        category = "other_or_unrated"
        if scores and max(scores) <= 2:
            category = "all_low"
        if scores and min(scores) >= 4:
            category = "all_high"
        if len(complete) >= 2 and all(r[0] >= 4 and r[1] == "correct" for r in complete):
            verified.add(key)
        for score, verdict, flags, reason in complete:
            if reason:
                reasons[cohort, kind, "discrepancy", reason] += 1
            for flag in json.loads(flags):
                reasons[cohort, kind, "quality", flag] += 1
        for group in (cohort, "all"):
            if len(complete) == 2:
                first, second = complete
                pair = agreement[group, decision]
                pair["n"] += 1
                pair["exact_score"] += first[0] == second[0]
                pair["within_one"] += abs(first[0] - second[0]) <= 1
                pair["exact_reference_verdict"] += first[1] == second[1]
                pair["both_low"] += first[0] <= 2 and second[0] <= 2
                pair["either_low"] += min(first[0], second[0]) <= 2
                pair["both_high"] += first[0] >= 4 and second[0] >= 4
            c = audit[group, decision]
            c["n"] += 1
            c["rated"] += bool(scores)
            c["paired_scores"] += len(scores) >= 2
            c["paired_complete"] += len(complete) >= 2
            c["provisional_verified"] += key in verified
            c[category] += 1
    fields = ("n", "rated", "paired_scores", "paired_complete", "provisional_verified",
              "all_low", "all_high", "other_or_unrated")
    write("reader_screening", [
        dict(cohort=cohort, decision=decision, **{f: c[f] for f in fields})
        for (cohort, decision), c in sorted(audit.items())
    ])
    agreement_fields = ("n", "exact_score", "within_one", "exact_reference_verdict",
                        "both_low", "either_low", "both_high")
    write("paired_reader_development", [
        dict(cohort=c, decision=d, **{f: counts[f] for f in agreement_fields})
        for (c, d), counts in sorted(agreement.items())
    ])
    write("reader_reasons", [
        dict(cohort=c, question_type=k, field=f, response=r, count=n)
        for (c, k, f, r), n in sorted(reasons.items())
    ])

    manifest = dict(model_alias=MODEL, exclusion_threshold=CUTOFF,
                    latest_rating_utc=latest, file_sha256={}, prompt_sha256={})
    panel_keys = set(panel.values())
    accuracy = defaultdict(Counter)
    observations = defaultdict(list)
    paired = defaultdict(dict)
    fallback = Counter()
    holdout_candidates = defaultdict(list)
    audit_clusters = set()
    retention = Counter()
    for folder, kind in (("type1_full_local", "general"), ("type2_full", "specific")):
        base = ART / folder
        bank = {(r["cohort"], kind, r["item_key"]): r["screening_decision"]
                for r in records(base / "image_backed_cohort.csv")}
        clusters = {}
        for cohort in FOLDERS:
            for raw_key, (patient, _, _) in read_bank(cohort, kind).items():
                key = cohort, kind, fingerprint(raw_key)
                if key in bank:
                    clusters[key] = fingerprint((cohort, patient or raw_key[0]))
                    fallback[cohort, kind] += not patient
                    if key in panel_keys:
                        audit_clusters.add(clusters[key])
                    elif patient:
                        holdout_candidates[cohort, kind, bank[key]].append((key, clusters[key]))
        if set(clusters) != set(bank):
            raise ValueError(f"Missing case linkage for {folder}")
        for key, decision in bank.items():
            if decisions.get(key) != {decision}:
                raise ValueError(f"Screening does not match frozen manifest: {key}")
            retention[key[0], kind, decision] += 1
        files = sorted(base.glob("*predictions.csv"))
        if len(files) != 5:
            raise ValueError(f"Expected five model exports in {folder}")
        for path in files:
            seen = set()
            for row in records(path):
                key = row["cohort"], kind, row["item_key"]
                if key not in bank:
                    continue
                model, arm = row["model"], row["arm"]
                if (key, arm) in seen:
                    raise ValueError(f"Duplicate model/arm prediction in {path.name}")
                seen.add((key, arm))
                pools = ["image_backed", bank[key]]
                if key in panel_keys:
                    pools.append("audit_panel_matched")
                if key in verified:
                    pools.append("provisional_verified_matched")
                correct = int(row["correct"])
                paired[key, model][arm] = correct
                for pool in pools:
                    for cohort in (key[0], "all"):
                        group = cohort, kind, model, arm, pool
                        update(accuracy[group], row)
                        observations[group].append((clusters[key], correct))
            if seen != {(key, arm) for key in bank for arm in ("standard", "blind")}:
                raise ValueError(f"Incomplete paired full-bank coverage: {path.name}")

        for (key, model), results in paired.items():
            pools = ["image_backed", bank[key]]
            if key in panel_keys:
                pools.append("audit_panel_matched")
            if key in verified:
                pools.append("provisional_verified_matched")
            delta = results["standard"] - results["blind"]
            for pool in pools:
                for cohort in (key[0], "all"):
                    observations[cohort, kind, model, "standard_minus_blind", pool].append(
                        (clusters[key], delta)
                    )
        paired.clear()
    # A balanced operational pilot, not a probability sample for pooled prevalence.
    holdout = []
    used = set(audit_clusters)
    ordered = {
        stratum: iter(sorted(candidates, key=lambda row: fingerprint(("holdout-v1", row[0]))))
        for stratum, candidates in holdout_candidates.items()
    }
    for _ in range(10):
        for stratum, candidates in sorted(ordered.items()):
            selected = next((row for row in candidates if row[1] not in used), None)
            if selected:
                (cohort, kind, item_key), cluster = selected
                used.add(cluster)
                holdout.append(dict(cohort=cohort, question_type=kind,
                                    decision=stratum[2], item_key=item_key))
    write("holdout_candidates_internal", holdout)
    write("cluster_intervals", [
        dict(cohort=c, question_type=k, model=m, arm=a, pool=p, **cluster_stats(rows))
        for (c, k, m, a, p), rows in sorted(observations.items())
    ])
    write("cluster_linkage", [
        dict(cohort=c, question_type=k, case_cluster_fallback=n)
        for (c, k), n in sorted(fallback.items())
    ])
    write("retention", [
        dict(cohort=c, question_type=k, retained=retention[c, k, "keep"],
             excluded=retention[c, k, "exclude"])
        for c, k in sorted({key[:2] for key in retention})
    ])
    write("accuracy", [
        dict(cohort=c, question_type=k, model=m, arm=a, pool=p, **counts,
             accuracy=counts["correct"] / counts["n"])
        for (c, k, m, a, p), counts in sorted(accuracy.items())
    ])
    for cohort in FOLDERS:
        manifest["prompt_sha256"][cohort] = hashlib.sha256(risk_prompt(cohort).encode()).hexdigest()
    for path in (frozen, STATE / "panel.json", *sorted(ART.glob("type*/image_backed_cohort.csv")),
                 *sorted(ART.glob("type*/*predictions.csv"))):
        manifest["file_sha256"][str(path.relative_to(ART))] = hashlib.sha256(path.read_bytes()).hexdigest()
    (OUT / "provenance.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
