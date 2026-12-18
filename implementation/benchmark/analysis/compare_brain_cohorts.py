"""Estimate screened public-minus-in-house accuracy and paired image-effect contrasts."""
from benchmark import DEFAULT_SEED
import csv
from collections import defaultdict

import numpy as np

from benchmark.analysis.screening_summary import ART, OUT, fingerprint, read_bank, records

COHORTS = ("pdgm_new", "brain_mri_new")


def main():
    results = []
    standardized = []
    for folder, kind in (("type1_full_local", "general"), ("type2_full", "specific")):
        base = ART / folder
        eligible = {(r["cohort"], r["item_key"]) for r in records(base / "image_backed_cohort.csv")
                    if r["cohort"] in COHORTS and r["screening_decision"] == "keep"}
        patients = {}
        stems = {}
        for cohort in COHORTS:
            for raw, (patient, q, _) in read_bank(cohort, kind).items():
                key = cohort, fingerprint(raw)
                if key in eligible:
                    assert patient
                    patients[key] = patient
                    stems[key] = " ".join(q["question"].split()).casefold()
        assert set(patients) == eligible
        for path in sorted(base.glob("*predictions.csv")):
            arms = {}
            for r in records(path):
                key = r["cohort"], r["item_key"]
                if key in eligible:
                    assert r["arm"] not in arms.setdefault(key, {})
                    arms[key][r["arm"]] = int(r["correct"])
            assert set(arms) == eligible
            if kind == "general":
                grouped = defaultdict(list)
                for key, pair in arms.items():
                    grouped[key[0], stems[key]].append(pair["standard"])
                common = sorted({s for c, s in grouped if all((i, s) in grouped for i in COHORTS)})
                totals = [sum(len(grouped[c, s]) for s in common) for c in COHORTS]
                weights = [sum(len(grouped[c, s]) for c in COHORTS) / sum(totals) for s in common]
                rates = [sum(w * np.mean(grouped[c, s]) for s, w in zip(common, weights))
                         for c in COHORTS]
                standardized.append(dict(model=path.name.split("_")[0], common_stems=len(common),
                                         public_items=totals[0], private_items=totals[1],
                                         standardized_public=rates[0], standardized_private=rates[1],
                                         difference=rates[0]-rates[1]))
            rng = np.random.default_rng(DEFAULT_SEED)
            point, samples, sizes = [], [], []
            for cohort in COHORTS:
                groups = {}
                for key in sorted(arms):
                    if key[0] == cohort:
                        pair = arms[key]
                        arr = groups.setdefault(patients[key], np.zeros(3, dtype=int))
                        arr += (1, pair["standard"], pair["blind"])
                matrix = np.array(list(groups.values()))
                n, img, blind = matrix.sum(axis=0)
                point.append(np.array([img, blind, img-blind])/n)
                sizes.append((n, len(matrix)))
                blocks = []
                for _ in range(20):
                    sums = matrix[rng.integers(len(matrix), size=(500, len(matrix)))].sum(axis=1)
                    blocks.append(np.column_stack((sums[:,1], sums[:,2], sums[:,1]-sums[:,2]))/sums[:,0,None])
                samples.append(np.vstack(blocks))
            ci = np.percentile(samples[0]-samples[1], [2.5,97.5], axis=0)
            for i, metric in enumerate(("original_image","blind","original_minus_blind")):
                results.append(dict(question_type=kind, model=path.name.split("_")[0], metric=metric,
                                    public_n=sizes[0][0], private_n=sizes[1][0],
                                    public_patients=sizes[0][1], private_patients=sizes[1][1],
                                    public=point[0][i], private=point[1][i],
                                    difference=point[0][i]-point[1][i], low=ci[0,i], high=ci[1,i]))
    with (OUT / "type1_brain_common_stems.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=standardized[0])
        w.writeheader()
        w.writerows(standardized)
    with (OUT / "screened_brain_contrasts.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=results[0])
        w.writeheader()
        w.writerows(results)


if __name__ == "__main__":
    main()
