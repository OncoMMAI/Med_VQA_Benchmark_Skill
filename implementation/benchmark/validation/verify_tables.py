"""Check keyed manuscript values, paired controls and preservation of tracked work."""

from benchmark.validation.check_estimates import *
from benchmark.analysis.control_figures import methods
import zipfile
from collections import Counter


def verify():
    from docx import Document
    from docx.oxml.ns import qn

    author = os.environ["VQA_EDIT_AUTHOR"]
    for f in src.glob("*.docx"):
        new = src.parent / "edited" / f.name
        a = Document(f)
        b = Document(new)
        for kind in [
            "ins",
            "del",
            "commentRangeStart",
            "commentRangeEnd",
            "commentReference",
        ]:

            def ids(doc):
                return [
                    (v.get(qn("w:id")), v.get(qn("w:author")))
                    for v in doc._element.xpath(".//w:" + kind)
                    if v.get(qn("w:author")) != author
                ]

            assert ids(a) == ids(b)
        tree = b._element
        for node in tree.xpath(".//w:ins"):
            if node.get(qn("w:author")) != author:
                continue
            node.getparent().remove(node)
        for node in tree.xpath(".//w:del"):
            if node.get(qn("w:author")) != author:
                continue
            parent = node.getparent()
            for child in list(node):
                for text in child.xpath(".//w:delText"):
                    text.tag = qn("w:t")
                node.addprevious(child)
            parent.remove(node)

        def content(doc):
            return "".join(doc._element.xpath(".//w:t/text()|.//w:delText/text()"))

        assert content(a) == content(b), f.name
        assert a._element.xpath(".//a:blip/@r:embed") == b._element.xpath(
            ".//a:blip/@r:embed"
        )
        print(f.name, "source text and drawings recoverable")
    errors = []

    def test(key, a, b):
        if len(a) != len(b) or not np.allclose(a, b, atol=0.05001):
            errors.append((key, a, b))

    sup = Document(next(src.glob("S*docx")))
    x = pd.read_csv(out / "items.csv")
    y = pd.read_csv(out / "main.csv").merge(
        x, on=["t", "cohort", "item_key"], validate="many_to_one"
    )
    a = x.dropna(subset=["sA"])
    for j, r in enumerate(sup.tables[14].rows[1:]):
        val = cells(r)
        d = list(cohorts)[j // 2]
        z = a[(a.cohort == d) & (a.keep == (val[1] == "Keep"))]
        test(
            ("S4", j),
            [int(i) for i in val[2:]],
            [len(z), ((z.sA <= 2) & (z.sB <= 2)).sum(), (z.vA == z.vB).sum()],
        )
    z = y[y.sA.notna()].copy()
    z["verified"] = (
        (z.sA >= 4) & (z.sB >= 4) & (z.vA == "correct") & (z.vB == "correct")
    )
    for r in sup.tables[15].rows[1:]:
        v = cells(r)
        m = model(v[1])
        h = z[(z.model == m) & (z.t == int(v[0][-1]))]
        for j, col in enumerate(v[2:]):
            g = h[h.arm == ("blind" if j % 2 else "standard")]
            if j > 1:
                g = g[g.verified]
            test(
                ("S4accuracy", m, j),
                nums(col),
                [g.correct.sum(), len(g), g.correct.mean() * 100],
            )
    p = pd.read_csv(root / "control_completion/predictions.csv")
    p.model = p.model.str.replace("medgemma", "gemma")
    for i, label in enumerate(["screened_500", "original_500"]):
        sub = p[p.panel == label]
        for j in range(4):
            for r in sup.tables[6 + 4 * i + j].rows[1:]:
                v = cells(r)
                h = sub[sub.model == model(v[0])]
                by = [h[h.method == methods[k]] for k in [0, 2, 1, 3, 4, 6, 5, 7, 8]]
                if j < 2:
                    ref = [z.correct.sum() for z in (by[:4] if j == 0 else by[4:])]
                    test(("S3", i, j, v[0]), [int(a) for a in v[1:]], ref)
                elif j == 2:
                    b = by[-1]
                    test(
                        ("S3offer", i, v[0]),
                        [int(a) for a in v[1:]],
                        [
                            b.correct.sum(),
                            len(b) - b.correct.sum() - (b.decision == "refused").sum(),
                            (b.decision == "refused").sum(),
                        ],
                    )
                else:
                    for k, g in enumerate(by):
                        test(
                            ("S3decision", i, v[0], k),
                            nums(v[1 + k]),
                            [
                                (g.decision == a).sum()
                                for a in ["invalid", "unresolved", "refused"]
                            ],
                        )
        for r in sup.tables[17 + i].rows[1:]:
            v = cells(r)
            b = sub[sub.model == model(v[0])].pivot(
                index="anchor_id", columns="method", values="correct"
            )
            test(
                ("S6", i, v[0]),
                list(map(int, v[1:])),
                [
                    ((b.sighted_direct == u) & (b.text_only_direct == w)).sum()
                    for u, w in [(1, 1), (0, 0), (1, 0), (0, 1)]
                ],
            )
    priors = pd.read_csv(root / "screening_analysis/type1_empirical_prior.csv")
    for r in sup.tables[21].rows[1:]:
        v = cells(r)
        z = y[
            (y.model == model(v[0])) & (y.t == 1) & (y.arm == "blind") & y.modal.notna()
        ]
        test(
            ("S8", v[0]),
            list(map(float, v[1:4])),
            [
                z.correct.mean() * 100,
                z[z.modal == 1].correct.mean() * 100,
                z[z.modal == 0].correct.mean() * 100,
            ],
        )
    z = y[
        (y.arm == "standard")
        & y.keep
        & y.cohort.isin(["pdgm_new", "brain_mri_new"])
        & (y.t == 1)
    ]
    for r in sup.tables[23].rows[1:]:
        v = cells(r)
        g = z[z.model == model(v[0])]
        s = (
            g.groupby(["stem", "cohort"])
            .correct.agg(["mean", "size"])
            .unstack()
            .dropna()
        )
        assert len(s) == 26
        w = s["size"].sum(axis=1)
        values = (s["mean"].mul(w, axis=0).sum() / w.sum()) * 100
        test(
            ("S10", v[0]),
            list(map(float, v[2:])),
            [
                values.pdgm_new,
                values.brain_mri_new,
                values.pdgm_new - values.brain_mri_new,
            ],
        )
    print("discrepancies", len(errors), errors[:4])
    (out / "check_supplement.json").write_text(json.dumps(errors, default=float))


if __name__ == "__main__":
    verify()
