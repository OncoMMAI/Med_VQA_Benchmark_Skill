"""Reconstruct deidentified analysis rows from the versioned exports."""
import os
from pathlib import Path

import csv, json, sqlite3, re
from collections import defaultdict, Counter
import pandas as pd
from benchmark.evaluation import paired_evaluation as e
from benchmark.analysis.answer_priors import norm

art = Path(os.getenv("VQA_ARTIFACTS_DIR", e.ROOT / "artifacts"))
out = art / "analysis"


def main():
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    flow = []
    pred = []
    audit = art / "radiologist_review"
    panel = {
        (
            i["dataset"],
            i["type"],
            e.fingerprint(e.review.question_key(i["dataset"], i["path"], i, i["answer"])),
        ): i["id"]
        for i in json.load(open(audit / "panel.json"))["items"]
    }
    db = sqlite3.connect((audit / "review.sqlite3").as_uri() + "?mode=ro", uri=True)
    ratings = defaultdict(dict)
    for reader, i, s, v, f, date in db.execute(
        "select reviewer,item,score,reference_check,quality_flags,updated_at from ratings"
    ):
        if i in panel.values() and s in range(6) and v and f:
            ratings[reader][i] = (s, v, json.loads(f), date)
    db.close()
    assert len(ratings) == 2 and all(set(v) == set(panel.values()) for v in ratings.values())
    risk = pd.read_csv(art / "filter_risk_full/item_risk_scores.csv")
    print(
        risk.groupby(["dataset", "type"]).inventory_unavailable.sum(),
        risk.groupby(["dataset", "type"]).risk.value_counts().unstack(),
    )
    for t, (folder, kind) in enumerate(
        [("type1_full_local", "general"), ("type2_full", "specific")], 1
    ):
        base = art / folder
        mask = {
            (i["cohort"], i["item_key"]): i["screening_decision"]
            for i in csv.DictReader(open(base / "image_backed_cohort.csv"))
        }
        for f in sorted(base.glob("*predictions.csv")):
            z = pd.read_csv(
                f,
                usecols=[
                    "cohort",
                    "item_key",
                    "arm",
                    "model",
                    "status",
                    "correct",
                    "result_source",
                ],
            )
            z = z[[k in mask for k in zip(z.cohort, z.item_key)]].copy()
            assert (
                len(z) == 2 * len(mask)
                and not z.duplicated(["item_key", "cohort", "arm"]).any()
            )
            pred.append(z.assign(t=t))
        for d in e.review.COHORTS:
            totals = defaultdict(Counter)
            pats = defaultdict(Counter)
            bank = e.read_bank(d, kind)
            kept = []
            for k, (p, q, c) in bank.items():
                i = e.fingerprint(k)
                if (d, i) not in mask:
                    continue
                a = q["correct_answer"]
                options = q["choices"]
                stem = norm(q["question"])
                field = q.get("field", "") if t == 1 else q["subcategory"]
                lower = field.lower()
                group = "Other"
                if re.search(r"size|rads|grade|grading", lower) or (
                    t == 2
                    and re.search(
                        r"\b(size|diameter|grade|grading|dimension|rads|measurements?)\b",
                        stem,
                    )
                ):
                    group = "Size or grade"
                elif (
                    re.search(r"detection|^has_|^involves_|^U\d+_any_", field)
                    or len(options) == 2
                    and set(map(norm, options.values())) == {"yes", "no"}
                ):
                    group = "Presence"
                lens = {k: len(v.strip()) for k, v in options.items()}
                long = [k for k, v in lens.items() if v == max(lens.values())]
                row = dict(
                    t=t,
                    cohort=d,
                    item_key=i,
                    patient=e.fingerprint([d, p]),
                    keep=mask[d, i] == "keep",
                    pos=a,
                    choices=len(options),
                    field=field,
                    group=group,
                    stem=e.fingerprint(stem),
                    longest=int(a in long) / len(long),
                )
                assert p
                if row["keep"]:
                    kept.append((p, q, stem, row))
                    totals[stem][norm(options[a])] += 1
                    pats[stem, p][norm(options[a])] += 1
                uid = panel.get((d, kind, i))
                if uid:
                    for r, reader in zip("AB", sorted(ratings)):
                        s, v, f, date = ratings[reader][uid]
                        row["s" + r] = s
                        row["v" + r] = v
                        row["date" + r] = date
                        for flag in ["ambiguous", "poor_choices", "limited_relevance"]:
                            row[flag + r] = int(flag in f)
                rows.append(row)
            for p, q, stem, row in kept:
                if t == 1:
                    train = totals[stem] - pats[stem, p]
                    if train:
                        weights = {k: train[norm(v)] for k, v in q["choices"].items()}
                        winner = min(weights, key=lambda k: (-weights[k], k))
                        row["modal"] = int(winner == q["correct_answer"])
            flow.append(
                dict(
                    cohort=d,
                    t=t,
                    exams=len(set(c["img_path"] for p, q, c in bank.values())),
                    patients=len(set(p for p, q, c in bank.values())),
                    valid=len(bank),
                    images=sum(k[0] == d for k in mask),
                    keep=len(kept),
                    fields=len(set(q["field"] for p, q, c in bank.values())),
                    stems=len(set(norm(q["question"]) for p, q, c in bank.values())),
                )
            )
    x = pd.DataFrame(rows)
    print(
        pd.DataFrame(flow).to_string(index=False),
        x[x.keep].groupby("t").choices.value_counts(),
        x.sA.count(),
        x.modal.agg(["count", "sum"]),
    )
    assert x.sA.count() == len(panel) and x.keep.sum() == sum(row["keep"] for row in flow)
    x.to_csv(out / "items.csv", index=False)
    pd.DataFrame(flow).to_csv(out / "flow.csv", index=False)
    y = pd.concat(pred)
    print(y.groupby(["model", "status"]).size())
    y.to_csv(out / "main.csv", index=False)


if __name__ == "__main__":
    main()
