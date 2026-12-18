"""Exploratory within-prompt and negative-control analyses on retained items."""

from benchmark import DEFAULT_SEED
import json
import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control
from benchmark.analysis.repeated_questions import templates, partners
from benchmark.analysis.paired_statistics import out, root, names, boot
from benchmark.evaluation import paired_evaluation as e
from benchmark.controls.prepare_panels import linked_sequence


def frame(t):
    if t == 1:
        z = templates()
    else:
        z = pd.read_csv(out / "items.csv").query("keep and t==2")
    extras = []
    for d, g in z.groupby("cohort"):
        ids = set(g.item_key)
        for key, (_, q, c) in e.read_bank(
            d, "general" if t == 1 else "specific"
        ).items():
            i = e.fingerprint(key)
            if i not in ids:
                continue
            opts = q["choices"]
            lens = sorted([len(v.strip()) for v in opts.values()], reverse=True)
            gap = lens[0] - lens[1]
            rank = (
                "tie"
                if not gap
                else (
                    "longest"
                    if len(opts[q["correct_answer"]].strip()) == lens[0]
                    else "shorter"
                )
            )
            seq = linked_sequence(c["img_path"]) if d == "brain_mri_new" else ""
            extras.append(
                (
                    i,
                    rank,
                    gap,
                    e.fingerprint(
                        [q["question"], list(opts.items())]
                    ),
                    seq,
                )
            )
    a = z.merge(
        pd.DataFrame(extras, columns=["item_key", "length", "gap", "common", "seq"]),
        validate="1:1",
    )
    assert len(a) == len(z)
    raw = pd.read_csv(out / "main.csv").query("t==@t")
    w = raw.pivot(index="item_key", columns=["arm", "model"], values="correct")
    for arm in ["standard", "blind"]:
        for m in names:
            a[arm + m] = a.item_key.map(w[arm, m])
    assert a[cols].isin([0, 1]).all().all()
    return a


cols = [arm + m for arm in ["standard", "blind"] for m in names]


def scores(g):
    return g[cols].to_numpy(float).reshape(len(g), 2, 5)


def balanced(g, draws=0, seed=DEFAULT_SEED, equal=False):
    """Average recalls within prompts, fixing their empirical frequencies.
    Use positive patient multipliers so rare reference classes never vanish.
    """
    y = scores(g)
    cell = pd.factorize(pd.MultiIndex.from_frame(g[["template", "pos"]]))[0]
    ix, patients = pd.factorize(g.patient)
    mult = g.groupby("template").pos.transform("nunique")
    sizes = g.groupby("template").pos.transform("size")
    coeff = (1 / g.template.nunique() if equal else sizes / len(g)) / mult
    order = cell.argsort()
    starts = np.r_[0, np.flatnonzero(np.diff(cell[order])) + 1]
    cf = coeff.to_numpy()[order[starts]]
    assert np.isclose(cf.sum(), 1)

    def estimate(w):
        weights = w[:, ix[order]]
        den = np.add.reduceat(weights, starts, axis=1)
        v = weights * (cf / den)[:, cell[order]]
        return (v @ y[order].reshape(len(g), 10)).reshape(-1, 2, 5)

    point = estimate(np.ones((1, len(patients))))[0]
    if not draws:
        return point, None
    rng = np.random.default_rng(seed)
    reps = []
    for start in range(0, draws, 100):
        w = rng.exponential(size=(min(100, draws - start), len(patients)))
        r = estimate(w)
        reps.append(r[:, 0] - r[:, 1])
    return point, np.concatenate(reps)


def interval(s):
    return np.percentile(s, [2.5, 97.5]) * 100


def summarize(g, tag, rows, bal=False, draws=0, seed=DEFAULT_SEED, equal=False):
    if not len(g):
        return
    if bal:
        point, dist = balanced(g, draws, seed, equal)
    else:
        point = scores(g).mean(axis=0)
        dist = None
        if draws:
            b = g[["cohort", "patient"]].copy()
            b[list(names)] = np.diff(-scores(g), axis=1)[:, 0]
            dist = boot(b, list(names), draws).T
    for k, m in enumerate(names):
        v = point[:, k] * 100
        r = dict(
            group=tag,
            model=m,
            n=len(g),
            patients=g.patient.nunique(),
            templates=g.template.nunique() if "template" in g else None,
            standard=v[0],
            blind=v[1],
            delta=v[0] - v[1],
        )
        if dist is not None:
            r["low"], r["high"] = interval(dist[:, k])
        rows.append(r)
    return dist


def save(rows, name):
    pd.DataFrame(rows).to_csv(out / (name + ".csv"), index=False, float_format="%.6f")


def type1():
    z = frame(1)
    z["partners"] = partners(z, 1)
    a = z[z.partners > 0].copy()
    a["min_n"] = (
        a.groupby(["template", "pos"])
        .patient.transform("nunique")
        .groupby(a.template)
        .transform("min")
    )
    a["complete"] = a.groupby("template").pos.transform("nunique") == a.choices
    rows = []
    for n in [1, 3, 5, 10, 20]:
        for label, mask in [
            ("binary", a.choices == 2),
            ("multi", (a.choices > 2) & a.complete),
        ]:
            g = a[mask & (a.min_n >= n)]
            summarize(g, f"{label}_{n}", rows, True, 10000 if n == 5 else 0)
            summarize(g, f"{label}_{n}_raw", rows)
            summarize(g, f"{label}_{n}_equal", rows, True, equal=True)
    g = a[(a.choices == 2) & (a.min_n >= 5)].copy()
    assert not g.empty
    counts = g.groupby(["template", "pos"]).pos.transform("size")
    g["freq"] = np.sign(2 * counts - g.groupby("template").pos.transform("size"))
    for label, v in [("all", g), *g.groupby("cohort")]:
        for j, s in [(1, "common"), (-1, "rare"), (0, "tie")]:
            summarize(
                v[v.freq == j],
                label + "_" + s,
                rows,
                draws=10000 if label == "all" and j else 0,
            )
    for n in [1, 3, 5]:
        b = a[
            (a.choices == 2)
            & a.cohort.isin(["pdgm_new", "brain_mri_new"])
            & (a.min_n >= n)
        ].copy()
        b = b[b.groupby("common").cohort.transform("nunique") == 2].copy()
        if not len(b):
            continue
        # Match stems and ordered options only. Sequence requirements differ by cohort.
        b["template"] = b.common
        diffs = []
        rng = np.random.default_rng(DEFAULT_SEED)
        for d, v in b.groupby("cohort"):
            diffs.append(
                summarize(v, f"brain_{n}_{d}", rows, True, 10000, rng, True)
            )
        for k, m in enumerate(names):
            lo, hi = interval((diffs[0] - diffs[1])[:, k])
            rows.append(
                dict(
                    group=f"brain_{n}_internal_minus_public",
                    model=m,
                    n=len(b),
                    templates=b.template.nunique(),
                    delta=next(
                        r["delta"]
                        for r in rows
                        if r["group"] == f"brain_{n}_brain_mri_new" and r["model"] == m
                    )
                    - next(
                        r["delta"]
                        for r in rows
                        if r["group"] == f"brain_{n}_pdgm_new" and r["model"] == m
                    ),
                    low=lo,
                    high=hi,
                )
            )
    save(rows, "structured_sensitivity")
    rows = []
    for m in names:
        for arm in ["standard", "blind"]:
            y = a[arm + m]
            r = y * partners(a, y) / a.partners
            rows.append(
                dict(
                    model=m,
                    arm=arm,
                    pair=np.average(r, weights=a.partners) * 100,
                    item=r.mean() * 100,
                    template=r.groupby(a.template).mean().mean() * 100,
                )
            )
    save(rows, "pair_weights")
    x = pd.read_json(out / "pairs.json")
    x = x[x.original != x.replacement].merge(
        z, left_on="id", right_on="item_key", validate="1:1"
    )
    assert not x.empty and (x.patient == x.cluster).all()
    rows = []
    for m in names:
        v = x.merge(
            pd.read_csv(out / (m.replace("gemma", "medgemma") + ".csv")).query(
                'arm=="C2"'
            ),
            on="id",
            validate="1:1",
        )
        assert len(v) == len(x)
        v["delta"] = v["standard" + m] - v.correct
        lo, hi = interval(boot(v, ["delta"])[0])
        rows.append(
            dict(
                model=m,
                blind=v["blind" + m].sum(),
                own=v["standard" + m].sum(),
                other=v.correct.sum(),
                toward_replacement=v.replacement_correct.sum(),
                delta=100 * v.delta.mean(),
                low=lo,
                high=hi,
            )
        )
    save(rows, "structured_swap")


def type2():
    a = frame(2)
    a["gap_bin"] = pd.cut(
        a.gap, [-1, 0, 5, 15, 1e6], labels=["tie", "1-5", "6-15", "16+"]
    )
    rows = []
    for col in ["length", "choices", "group", "gap_bin"]:
        for label, g in a.groupby(col, observed=True):
            summarize(g, f"{col}_{label}", rows, draws=10000 if col == "length" else 0)
    for (r, b), g in a.groupby(["length", "gap_bin"], observed=True):
        summarize(g, f"{r}_{b}", rows)
    save(rows, "narrative_sensitivity")
    tasks = json.loads((root / "control_panels/screened_500.json").read_text())
    ids = {
        v["id"].rsplit("-", 1)[0]: e.fingerprint(e.item_key(v["item"]))
        for v in tasks
        if v["condition"] == "sighted"
    }
    b = pd.read_csv(root / "control_completion/predictions.csv").query(
        'panel=="screened_500"'
    )
    rows = []
    for m in names:
        key = m.replace("gemma", "medgemma")
        v = (
            b[b.model == key]
            .pivot(index="anchor_id", columns="method", values="correct")
            .rename_axis("id")
            .reset_index()
        )
        v["item_key"] = v.id.map(ids)
        v = v.merge(a, on="item_key", validate="1:1").merge(
            pd.read_csv(out / (key + ".csv")).query('arm=="C3"'),
            on="id",
            validate="1:1",
        )
        assert len(v) == 500, len(v)
        v["change"] = v.correct - v.sighted_direct
        for col in ["cohort", "length", "group", "choices", "pos"]:
            for label, g in [("all", v), *v.groupby(col)]:
                if label == "all" and col != "cohort":
                    continue
                row = dict(model=m, group=col + "_" + str(label), n=len(g))
                for s in [
                    "sighted_direct",
                    "wrong_image_direct",
                    "text_only_direct",
                    "options_only_direct",
                    "correct",
                    "change",
                ]:
                    row[s] = 100 * g[s].mean()
                if col == "cohort":
                    s = boot(g, ["change"])[0]
                    row["low"], row["high"] = interval(s)
                    row["p"] = min(
                        1, 2 * (1 + min((s <= 0).sum(), (s >= 0).sum())) / (1 + len(s))
                    )
                rows.append(row)
    z = pd.DataFrame(rows)
    for mask in [
        z.group == "cohort_all",
        z.group.str.startswith("cohort_") & (z.group != "cohort_all"),
    ]:
        z.loc[mask, "q"] = false_discovery_control(z.loc[mask, "p"])
    save(z, "narrative_controls")


if __name__ == "__main__":
    type1()
    type2()
