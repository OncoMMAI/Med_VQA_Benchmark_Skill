"""Compare Type 1 blind answers with held-out-patient empirical answer frequencies."""
import os
from pathlib import Path
import csv
from collections import Counter, defaultdict

from benchmark.evaluation.paired_evaluation import ROOT, fingerprint, index_result, read_bank, result_file


def read(path):
    with path.open() as handle:
        return list(csv.DictReader(handle))


def norm(value):
    return " ".join(value.split()).casefold()


def main():
    base = Path(os.getenv("VQA_ARTIFACTS_DIR", ROOT / "artifacts")) / "type1_full_local"
    manifest = {(r["cohort"], r["item_key"]) for r in read(base / "image_backed_cohort.csv")
                if r["screening_decision"] == "keep"}
    aggregate = defaultdict(Counter)
    for cohort in sorted({c for c, _ in manifest}):
        bank = read_bank(cohort, "general")
        totals, patients = defaultdict(Counter), defaultdict(Counter)
        items = []
        for raw, (patient, q, _) in bank.items():
            key = fingerprint(raw)
            if (cohort, key) not in manifest:
                continue
            assert patient
            stem = norm(q["question"])
            label = q["correct_answer"]
            options = {letter: norm(text) for letter, text in q["choices"].items()}
            totals[stem][options[label]] += 1
            patients[stem, patient][options[label]] += 1
            items.append((raw, key, patient, stem, label, options))
        modes = {}
        for raw, key, patient, stem, label, options in items:
            train = totals[stem] - patients[stem, patient]
            if not train:
                continue
            weights = {letter: train[text] for letter, text in options.items()}
            supported = [letter for letter, count in weights.items() if count]
            top = min(options, key=lambda letter: (-weights[letter], letter))
            modes[raw] = key, top, label
            for c in (cohort, "all"):
                a = aggregate[c, "empirical"]
                a["n"] += 1
                a["modal_correct"] += top == label
                a["chance"] += 1 / len(options)
                a["seen_uniform"] += (int(label in supported) / len(supported)
                                      if supported else 1 / len(options))
                a["frequency_sampling"] += (weights[label] / sum(weights.values())
                                            if supported else 1 / len(options))
        for path in sorted(base.glob("*predictions.csv")):
            model = path.name.split("_")[0]
            export = {r["item_key"]:r for r in read(path)
                      if r["cohort"] == cohort and r["arm"] == "blind"}
            source = result_file(cohort, "general", model, "blind")
            old = index_result(cohort, "general", model, "blind", bank)[0] if source.exists() else {}
            for raw, (key, modal, label) in modes.items():
                r = export[key]
                record = old.get(raw)
                for c in (cohort, "all"):
                    a = aggregate[c, model]
                    a["n"] += 1
                    a["blind_correct"] += int(r["correct"])
                    group = "modal_reference" if modal == label else "other_reference"
                    a[group + "_n"] += 1
                    a[group + "_correct"] += int(r["correct"])
                    if r["result_source"] != "historical_strict" or not record or record["status"] != "scored":
                        continue
                    choice = record["answer"]
                    assert int(choice == label) == int(r["correct"])
                    a["recoverable_valid"] += 1
                    a["selects_modal"] += choice == modal
                    a["overlap_modal_correct"] += modal == label
                    a["overlap_blind_correct"] += choice == label
    output = Path(os.getenv("VQA_ARTIFACTS_DIR", ROOT / "artifacts")) / "screening_analysis/type1_empirical_prior.csv"
    columns = ["cohort", "method", "n", "modal_correct", "chance", "seen_uniform",
               "frequency_sampling", "blind_correct", "recoverable_valid", "selects_modal",
               "overlap_modal_correct", "overlap_blind_correct", "modal_reference_n",
               "modal_reference_correct", "other_reference_n", "other_reference_correct"]
    with output.open("w") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for (c, model), counts in sorted(aggregate.items()):
            writer.writerow(dict(cohort=c, method=model, **counts))
    assert 0 <= aggregate["all","empirical"]["modal_correct"] <= aggregate["all","empirical"]["n"]


if __name__ == "__main__":
    main()
