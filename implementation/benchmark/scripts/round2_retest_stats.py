"""Summarize matched original-order repeat and tile permutation on primary anchors."""

import pandas as pd
import numpy as np
from round2_stats import boot, root, out, subsets


def analyze():
    df = pd.read_csv(root / "revision_control_completion/predictions.csv")
    base = df.query(
        "model=='gpt52' and panel=='screened_500' and method=='sighted_direct'"
    )
    z = base.rename(
        columns=dict(
            anchor_id="id", dataset="cohort", cluster_key="patient", correct="original"
        )
    )
    for path, name in [("gpt52", "shuffle"), ("gpt52_retest", "repeat")]:
        y = pd.read_csv(out / (path + ".csv"))
        if name == "shuffle":
            y = y.query('arm=="C3"')
        else:
            assert set(y.id) == set(z.id)
        z = z.merge(
            y[["id", "correct", "status"]].rename(
                columns={"correct": name, "status": name + "_status"}
            ),
            on="id",
            validate="1:1",
        )
    assert len(z) == 500 and z.groupby("cohort").size().eq(100).all()
    assert z.original.sum() == 283 and z.shuffle.sum() == 314
    assert z[["original", "shuffle", "repeat"]].isin([0, 1]).all().all()
    z = z.sort_values(["cohort", "patient", "id"])
    z["repeat_delta"] = z["repeat"] - z.original
    z["shuffle_delta"] = z.shuffle - z["repeat"]
    rows = []
    for label, v in subsets(z):
        r = dict(
            cohort=label,
            n=len(v),
            patients=v.patient.nunique(),
            invalid=(v.repeat_status != "answered").sum(),
            original=v.original.sum(),
            repeat=v["repeat"].sum(),
            shuffle=v.shuffle.sum(),
        )
        cols = ["repeat_delta", "shuffle_delta"]
        for name, vals in zip(cols, boot(v, cols)):
            r[name] = 100 * v[name].mean()
            r[name + "_gain"] = (v[name] > 0).sum()
            r[name + "_loss"] = (v[name] < 0).sum()
            r[name + "_low"], r[name + "_high"] = 100 * np.percentile(vals, [2.5, 97.5])
            assert r[name + "_gain"] - r[name + "_loss"] == v[name].sum()
        rows.append(r)
    a = pd.DataFrame(rows)
    a.to_csv(out / "retest_summary.csv", index=False, float_format="%.6f")
    print(a.round(2).to_string(index=False))


if __name__ == "__main__":
    analyze()
