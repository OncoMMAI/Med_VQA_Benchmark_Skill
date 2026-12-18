"""Recompute main and panel tables, without reading any manuscript numbers."""
from benchmark import DEFAULT_SEED
import os

import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control

root = Path(os.getenv("VQA_ARTIFACTS_DIR", Path(__file__).resolve().parents[2] / "artifacts"))
out = root / "analysis"
cohorts = dict(
    liver_ct="Liver CT",
    liver_mri="Liver MRI",
    lung_ct="Lung CT",
    pdgm_new="Public",
    brain_mri_new="In-house",
    all="Pooled",
)
names = dict(
    claude="Claude",
    gpt52="GPT-5.2",
    gemma27="Gemma27",
    gemma4="Gemma4",
    qwen3="Qwen",
)
tables = {}


def table(k, h):
    tables[k] = [h.split("|")]
    return tables[k]


def pct(x):
    return f"{100*x:.1f}"


def ci(point, s):
    l, h = np.percentile(s, [2.5, 97.5])
    return f"{pct(point)} [{pct(l)}, {pct(h)}]"


def boot(g, cols, n=10000):
    a = g.groupby(["cohort", "patient"], sort=False)[cols].sum()
    a["count_n"] = g.groupby(["cohort", "patient"], sort=False).size()
    total = np.zeros((n, len(cols) + 1))
    rng = np.random.default_rng(DEFAULT_SEED)
    for _, z in a.groupby(level=0):
        v = z.to_numpy(float)
        for start in range(0, n, 250):
            idx = rng.integers(len(v), size=(min(n - start, 250), len(v)))
            total[start : start + len(idx)] += v[idx].sum(axis=1)
    return (total[:, :-1] / total[:, [-1]]).T


def tests(label, value, s):
    tail = lambda x: (x.sum() + 1) / (len(s) + 1)
    p = [min(1, 2 * min(tail(s <= 0), tail(s >= 0)))]
    l, h = np.percentile(s, [5, 95])
    eq = []
    for m in [2, 5, 10]:
        p.append(max(tail(s <= -m / 100), tail(s >= m / 100)))
        if l > -m / 100 and h < m / 100:
            eq.append(str(m))
    return label + [f"{pct(value)} [{pct(l)}, {pct(h)}]", "/".join(eq) or "–", p]


def adjust(rows):
    q = false_discovery_control(np.array([r[-1] for r in rows[1:]]), axis=0)
    for r, a in zip(rows[1:], q):
        r[-1:] = ["<.001" if v < 0.001 else f"{v:.3f}" for v in a]


def subsets(df, pooled=True):
    for d, c in cohorts.items():
        if d == "all" and not pooled:
            continue
        yield c, df if d == "all" else df[df.cohort == d]


def analysis():
    x = pd.read_csv(out / "items.csv")
    y = pd.read_csv(out / "main.csv")
    z = x[x.keep]
    joined = y.merge(x, on=["t", "cohort", "item_key"], validate="many_to_one")
    assert len(joined) == len(y) > 0 and joined.correct.notna().all()
    valid = joined[joined.keep]
    assert len(valid) == len(z) * len(names) * 2
    bad = table("13", "Cohort|Type|Model|Condition|Valid|Invalid|All %|Valid %")
    for (d, t, m, a), g in valid.groupby(["cohort", "t", "model", "arm"]):
        v = g[g.status == "scored"]
        bad.append(
            [
                cohorts[d],
                t,
                names[m],
                "Original" if a == "standard" else "Blind",
                len(v),
                len(g) - len(v),
                pct(g.correct.mean()),
                pct(v.correct.mean()),
            ]
        )
    print(
        "invalid",
        sum(r[5] for r in bad[1:]),
        max(r[5] / (r[5] + r[4]) for r in bad[1:]),
    )
    both = table(
        "14", "Cohort|Type|Model|Both right|Both wrong|Original only|Blind only|Δ (pp)"
    )
    title = "|Estimate [90% CI]|Margins|Effect q|2 q|5 q|10 q"
    main = table("7", "Cohort|Type|Model" + title)
    brain = table("5", "Type|Model|Measure" + title)
    wide = valid.pivot(
        index=["cohort", "patient", "t", "model", "item_key"],
        columns="arm",
        values="correct",
    ).reset_index()
    wide["delta"] = wide.standard - wide.blind
    store = {}
    for (d, t, m), g in wide.groupby(["cohort", "t", "model"]):
        a, b = g.standard, g.blind
        counts = [
            int(((a == i) & (b == j)).sum())
            for i, j in [(1, 1), (0, 0), (1, 0), (0, 1)]
        ]
        assert counts[2] - counts[3] == g.delta.sum()
        label = [cohorts[d], t, names[m]]
        both.append(label + counts + [pct(g.delta.mean())])
        cols = ["standard", "blind", "delta"]
        s = boot(g, cols)
        main.append(tests(label, g.delta.mean(), s[2]))
        store[d, t, m] = (g[cols].mean().to_numpy(), s)
    for t in [1, 2]:
        for m in names:
            a, s = store["pdgm_new", t, m]
            b, u = store["brain_mri_new", t, m]
            for j, k in enumerate(["Original", "Blind", "Image effect"]):
                brain.append(tests([t, names[m], k], a[j] - b[j], s[j] - u[j]))
    adjust(main)
    adjust(brain)
    print(
        "significant",
        [
            [
                sum(float(r[j].strip("<")) < 0.05 for r in a[1:])
                for j in [-4, -3, -2, -1]
            ]
            for a in [main, brain]
        ],
    )
    pos = table("15", "Cohort|Type|n|A|B|C|D|E|Most frequent (%)")
    groups = table(
        "16", "Cohort|Type|Field group or clinical subcategory|n|Accuracy (%)"
    )
    for t, col in [(1, "modal"), (2, "longest")]:
        base = table("8a" if t == 1 else "2", "Cohort|n|Accuracy % [95% CI]")
        for c, g in subsets(z[z.t == t]):
            freq = g.pos.value_counts(normalize=True)
            pos.append(
                [c, t, len(g)]
                + [pct(freq.get(i, 0)) for i in "ABCDE"]
                + [freq.idxmax() + " (" + pct(freq.max()) + ")"]
            )
            h = g.dropna(subset=[col])
            base.append([c, len(h), ci(h[col].mean(), boot(h, [col], 2000)[0])])
            if c != "Pooled":
                for k, b in h.groupby("group" if t == 1 else "field"):
                    groups.append(
                        [c, t, k.replace("_", " "), len(b), pct(b[col].mean())]
                    )
        print(base)
    a = x.dropna(subset=["sA"]).copy()
    a["verified"] = (
        (a.sA >= 4) & (a.sB >= 4) & (a.vA == "correct") & (a.vB == "correct")
    )
    assert (
        a.verified.sum() == 131
        and a.keep.sum() == 205
        and (a.keep & a.verified).sum() == 127
    )
    verdict = table(
        "4a", "Subset|n|Correct|Incorrect|Cannot verify|Split|Both ≥4|Verified"
    )
    flags = table("4b", "Subset|Ambiguity|Poor choices|Limited relevance")
    scores = table("4c", "Subset|Reader|0|1|2|3|4|5|≥4")
    for label, g in (
        [("Overall", a)]
        + [(f"Type {t}", b) for t, b in a.groupby("t")]
        + list(subsets(a, False))
        + list(a.groupby("group"))
    ):
        verdict.append(
            [label, len(g)]
            + [
                int(((g.vA == k) & (g.vB == k)).sum())
                for k in ["correct", "incorrect", "cannot_verify"]
            ]
            + [
                int((g.vA != g.vB).sum()),
                int(((g.sA >= 4) & (g.sB >= 4)).sum()),
                int(g.verified.sum()),
            ]
        )
        flags.append(
            [label]
            + [
                " / ".join(
                    str(int(v))
                    for v in [
                        g[k + "A"].sum(),
                        g[k + "B"].sum(),
                        (g[k + "A"] * g[k + "B"]).sum(),
                    ]
                )
                for k in ["ambiguous", "poor_choices", "limited_relevance"]
            ]
        )
        for reader in "AB":
            b = g["s" + reader]
            scores.append(
                [label, reader]
                + [int((b == i).sum()) for i in range(6)]
                + [int((b >= 4).sum())]
            )
    print(verdict[1], flags[1], scores[1:3])
    for pool, b in [
        ("full", joined),
        ("primary", valid),
        ("audit", joined[joined.sA.notna()]),
        ("verified", joined[joined.item_key.isin(a[a.verified].item_key)]),
    ]:
        b.groupby(["cohort", "t", "model", "arm"]).correct.agg(
            ["size", "sum", "mean"]
        ).to_csv(out / (pool + "_summary.csv"))
        print(
            pool,
            b.groupby(["t", "model", "arm"])
            .correct.mean()
            .unstack()
            .round(4)
            .values.tolist(),
        )
    print(
        "model range",
        wide.groupby(["cohort", "t", "model"])
        .standard.mean()
        .groupby(level=[0, 1])
        .max()
        .to_list(),
    )
    print(
        "chance", z.assign(uniform=1 / z.choices).groupby("t").uniform.mean().to_list()
    )
    (out / "main_tables.json").write_text(json.dumps(tables, default=int))


if __name__ == "__main__":
    analysis()
