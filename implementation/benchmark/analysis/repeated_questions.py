"""Within-template Type 1 comparisons using frozen scores only."""

import pandas as pd
from benchmark.evaluation import paired_evaluation as e
from benchmark.controls.prepare_panels import linked_sequence
from benchmark.analysis.paired_statistics import out, boot, ci


def templates():
    """Match the exact ordered prompt and sequence, without reading images."""
    x = pd.read_csv(out / "items.csv").query("t == 1 and keep")
    rows = []
    for d, g in x.groupby("cohort"):
        ids = set(g.item_key)
        for k, (p, q, case) in e.read_bank(d, "general").items():
            i = e.fingerprint(k)
            if i not in ids:
                continue
            seq = linked_sequence(case["img_path"]) if d == "brain_mri_new" else ""
            prompt = e.benchmark.build_user_prompt(q, 1)
            assert len(set(q["choices"].values())) == len(q["choices"])
            rows.append(
                (
                    d,
                    i,
                    e.fingerprint([d, p]),
                    q["correct_answer"],
                    e.fingerprint([d, prompt, seq]),
                )
            )
    keys = ["cohort", "item_key", "patient", "pos", "template"]
    z = x.merge(pd.DataFrame(rows, columns=keys), validate="1:1")
    assert len(z) == len(x) > 0
    return z


def partners(g, values):
    """Sum values over other patients with a different reference in the same template."""
    y = g.assign(value=values)

    def total(*cols):
        return y.groupby(["template", *cols]).value.transform("sum")

    return total() - total("patient") - total("pos") + total("patient", "pos")


def run():
    """Export descriptive counts and patient-clustered paired accuracy differences."""
    z = templates()
    z["partners"] = partners(z, 1)
    a = z[z.partners > 0].copy()
    by = a.groupby(["template", "pos"]).patient.transform("nunique")
    a["min_patients"] = by.groupby(a.template).transform("min")
    raw = pd.read_csv(out / "main.csv").query("t == 1")
    rows, coverage, binary = [], [], []
    for tag, x in [
        ("all", a),
        ("binary", a[a.choices == 2]),
        ("binary5", a[(a.choices == 2) & (a.min_patients >= 5)]),
    ]:
        for d, g in [("all", x), *x.groupby("cohort")]:
            coverage.append(
                dict(
                    scope=tag,
                    cohort=d,
                    items=len(g),
                    patients=g.patient.nunique(),
                    templates=g.template.nunique(),
                    pairs=g.partners.sum() // 2,
                )
            )
        for m, v in raw.groupby("model"):
            w = v.pivot(index="item_key", columns="arm", values="correct")
            b = x.join(w, on="item_key", validate="1:1")
            assert b[["standard", "blind"]].isin([0, 1]).all().all()
            b["delta"] = b.standard - b.blind
            b["gain"] = (b.delta == 1).astype(int)
            b["loss"] = (b.delta == -1).astype(int)
            for arm in ["standard", "blind"]:
                b[arm + "_both"] = b[arm] * partners(b, b[arm])
                b[arm + "_neither"] = (1 - b[arm]) * partners(b, 1 - b[arm])
            for d, g in [("all", b), *b.groupby("cohort")]:
                r = dict(
                    scope=tag,
                    cohort=d,
                    model=m,
                    items=len(g),
                    pairs=g.partners.sum() // 2,
                    gain=g.gain.sum(),
                    loss=g.loss.sum(),
                    delta_pp=100 * g.delta.mean(),
                )
                if tag == "all":
                    r["cluster_ci"] = ci(g.delta.mean(), boot(g, ["delta"])[0])
                for arm in ["standard", "blind"]:
                    r[arm] = 100 * g[arm].mean()
                    for s in ["_both", "_neither"]:
                        r[arm + s] = 100 * g[arm + s].sum() / g.partners.sum()
                rows.append(r)
                if tag != "binary5":
                    continue
                # Each patient contributes once per template and reference label.
                scores = ["standard", "blind", "delta"]
                f = g.groupby(["template", "pos", "patient"])[scores].mean()
                h = f.groupby(["template", "pos"]).mean().groupby("template").mean()
                # Preserve the exact item mix across templates while balancing classes.
                counts = g.groupby(["template", "pos"]).size()
                freq = counts.groupby(level=0).rank(method="min", ascending=False)
                tied = counts.groupby(level=0).transform("nunique") == 1
                cells = g.groupby(["template", "pos"])[scores].mean()
                weights = counts.groupby(level=0).transform("sum") / (2 * len(g))
                extra = {}
                for label, mask in [
                    ("major", (freq == 1) & ~tied),
                    ("minor", (freq == 2) & ~tied),
                ]:
                    extra[label + "_n"] = counts[mask].sum()
                    for arm in scores:
                        extra[label + "_" + arm] = (
                            100
                            * (cells[arm][mask] * counts[mask]).sum()
                            / counts[mask].sum()
                            if mask.any()
                            else None
                        )
                for arm in scores:
                    extra["fixed_" + arm] = 100 * (cells[arm] * weights).sum()
                binary.append(
                    dict(
                        cohort=d,
                        model=m,
                        templates=len(h),
                        items=len(g),
                        **(100 * h.mean()).to_dict(),
                        **extra,
                    )
                )
    for name, data in [("coverage", coverage), ("results", rows), ("balanced", binary)]:
        pd.DataFrame(data).to_csv(
            out / f"type1_repeated_{name}.csv", index=False, float_format="%.5f"
        )


if __name__ == "__main__":
    run()
