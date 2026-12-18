"""Numerical checks on analysis exports and manuscript tables, without reading any images."""
from benchmark import DEFAULT_SEED
import os
from pathlib import Path

from benchmark.analysis.paired_statistics import *
import re
import glob
from collections import Counter

src = Path(os.getenv("VQA_DOCUMENT_DIR", Path(__file__).resolve().parents[2] / "documents/source"))


def cells(r):
    return [
        "".join(x.xpath(".//w:t/text()")).replace("−", "-").replace(",", "")
        for x in r._tr.tc_lst
    ]


def nums(v):
    return list(map(float, re.findall(r"[-+]?\d+(?:\.\d+)?", v)))


def norm(v):
    return re.sub("[^a-z0-9]+", "", v.lower())


def model(v):
    label = norm(v).replace("medgemma", "gemma")
    matches = [key for key, title in names.items()
               if label and (norm(title).startswith(label) or norm(title) in label or norm(key) == label)]
    if len(matches) != 1:
        raise ValueError(f"Expected one model for {v!r}, found {matches}")
    return matches[0]


def check():
    from docx import Document

    doc = Document(next(src.glob("P*docx")))
    sup = Document(next(src.glob("S*docx")))
    x = pd.read_csv(out / "items.csv")
    data = pd.read_csv(out / "main.csv")
    y = data.merge(
        x, on=["t", "cohort", "item_key"], validate="many_to_one", sort=False
    )
    z = y[y.keep]
    logs = []

    def verify(key, a, b):
        if len(a) != len(b) or not np.allclose(a, b, atol=0.05001):
            logs.append((key, a, b))

    baselines = pd.read_csv(root / "screening_analysis/cluster_intervals.csv")
    for i, d in enumerate(cohorts):
        for t in [1, 2]:
            sub = z[z.t == t]
            if d != "all":
                sub = sub[sub.cohort == d]
            v = sub.drop_duplicates("item_key")
            j = 2 + (t - 1) * 9
            verify(
                "counts",
                [nums(cells(doc.tables[0].rows[j + k])[i + 1])[0] for k in range(3)],
                [v.patient.nunique(), len(v), 100 * (1 / v.choices).mean()],
            )
            for l, m in enumerate(names):
                u = sub[sub.model == m]
                a = u[u.arm == "standard"]
                b = u[u.arm == "blind"]
                joined = a.merge(b, on="item_key", validate="one_to_one")
                assert len(joined) == len(v)
                delta = joined.correct_x - joined.correct_y
                if t == 1:
                    assert v.modal.dropna().isin([0, 1]).all()
                for arm, g, col in [
                    ("standard", a, a.correct),
                    ("standard_minus_blind", joined, delta),
                ]:
                    pat = g["patient" if arm == "standard" else "patient_x"]
                    cluster = (
                        pd.DataFrame({"p": pat, "c": col})
                        .groupby("p", sort=False)
                        .c.agg(["sum", "size"])
                        .to_numpy()
                    )
                    rng = np.random.default_rng(DEFAULT_SEED)
                    draws = []
                    for _ in range(4):
                        s = cluster[
                            rng.integers(len(cluster), size=(500, len(cluster)))
                        ].sum(axis=1)
                        draws.extend(s[:, 0] / s[:, 1])
                    ci = np.percentile(draws, [2.5, 97.5])
                    reference = baselines.query(
                        'cohort==@d and model==@m and pool=="keep" and arm==@arm'
                    )
                    reference = reference[
                        reference.question_type == ("general" if t == 1 else "specific")
                    ].iloc[0]
                    assert np.isclose(col.mean(), reference.estimate)
                    if not np.allclose(ci, [reference.ci_low, reference.ci_high]):
                        print("CI order", d, m, t, arm)
                    expected = [col.mean() * 100, *list(ci * 100)]
                    if arm == "standard":
                        found = nums(cells(doc.tables[0].rows[j + 3 + l])[i + 1])
                    else:
                        found = nums(
                            cells(doc.tables[1].rows[2 + (t - 1) * 7 + i])[l + 1]
                        )
                        expected.insert(0, 100 * b.correct.mean())
                    verify((d, t, m, arm), found, expected)
            if d == "all":
                continue
            for row in sup.tables[i].rows[1:]:
                vals = cells(row)
                if vals[0] != f"Type {t}":
                    continue
                m = model(vals[1])
                for k, arm in [
                    (2, "standard"),
                    (3, "blind"),
                    (5, "standard"),
                    (6, "blind"),
                ]:
                    h = y[
                        (y.t == t) & (y.cohort == d) & (y.model == m) & (y.arm == arm)
                    ]
                    if k < 5:
                        h = h[h.keep]
                    verify(
                        ("S1", d, t, m, k),
                        nums(vals[k]),
                        [h.correct.sum(), len(h), 100 * h.correct.mean()],
                    )
            if t == 2:
                for row in sup.tables[24 + i].rows[1:]:
                    vals = cells(row)
                    h = sub[sub.field.map(norm) == norm(vals[0])]
                    if not len(h):
                        print("unmapped", d, vals[0])
                        continue
                    assert len(h) == 10 * int(vals[1])
                    for k, m in enumerate(names):
                        a = h[(h.model == m) & (h.arm == "standard")]
                        verify(
                            ("S11", d, m, vals[0]),
                            nums(vals[k + 2]),
                            [a.correct.sum(), 100 * a.correct.mean()],
                        )
    a = x.dropna(subset=["sA"]).sort_values(["cohort", "t", "item_key"]).copy()
    assert a.patient.nunique() == len(a) and a[["sA", "sB"]].notna().all().all()
    rng = np.random.default_rng(DEFAULT_SEED)
    strata = list(a.groupby(["cohort", "t"], sort=False).indices.values())
    if len({len(group) for group in strata}) == 1:
        groups = np.asarray(strata)
        draws = rng.integers(groups.shape[1], size=(5000, *groups.shape))
        indices = (draws + groups[:, 0, None]).reshape(5000, len(a))
    else:
        indices = np.concatenate(
            [rng.choice(group, size=(5000, len(group))) for group in strata], axis=1
        )
    for col in ["s", "v"]:
        vals = a[[col + "A", col + "B"]].to_numpy()
        _, codes = np.unique(vals.ravel(), return_inverse=True)
        codes = codes.reshape(len(a), 2)
        size = codes.max() + 1

        def kappa(i):
            a, b = codes[i].T
            mat = np.bincount(a * size + b, minlength=size**2).reshape(size, size)
            w = (
                np.abs(np.subtract.outer(np.arange(size), np.arange(size)))
                if col == "s"
                else 1 - np.eye(size)
            )
            return (
                1
                - (w * mat).sum()
                * len(i)
                / (w * np.outer(mat.sum(1), mat.sum(0))).sum()
            )

        print(
            col,
            kappa(np.arange(len(a))),
            np.percentile([kappa(i) for i in indices], [2.5, 97.5]),
        )
    print("discrepancies", len(logs), logs[:6])
    (out / "discrepancies.txt").write_text(str(logs))


if __name__ == "__main__":
    check()
