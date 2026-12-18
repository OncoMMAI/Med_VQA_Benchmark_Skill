"""Panel intervals, patient identity and tile-order controls."""

from benchmark.analysis.paired_statistics import *
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

methods = [
    "sighted_direct",
    "wrong_image_direct",
    "text_only_direct",
    "options_only_direct",
    "sighted_two_stage",
    "wrong_image_two_stage",
    "text_only_two_stage",
    "question_only_two_stage",
    "text_only_explicit_refusal",
]
labels = [
    "Original",
    "Replacement",
    "Blind",
    "Options only",
    "Original",
    "Replacement",
    "Blind",
    "Stem only",
    "Abstention offered",
]
colors = ["#245576", "#C78336", "#688A8C", "#9B8199"]


def plot(g, c, d):
    fig, axes = plt.subplots(2, 1, figsize=(10, 6.7), layout="constrained")
    a, b = axes
    x = np.arange(5)
    for i, label in enumerate(labels[:4]):
        values = [100 * g[g.model == m][methods[i]].mean() for m in names]
        bars = a.bar(
            x + (i - 1.5) * 0.21,
            values,
            width=0.198,
            color=colors[i],
            hatch="///" if i == 2 else "",
            edgecolor="white",
            label=label if i != 2 else "Blind (text only)",
        )
        a.bar_label(bars, fmt="%.0f", fontsize=8, padding=1)
    for j, m in enumerate(names):
        for i, key in enumerate(methods[4:]):
            v = g[g.model == m]
            right = v[key].sum()
            refused = v[key + "_decision"].eq("refused").sum()
            other = v[key + "_decision"].isin(["invalid", "unresolved"]).sum()
            bottom = 0
            for k, (value, label, color) in enumerate(
                zip(
                    [right, len(v) - right - refused - other, refused, other],
                    ["Correct", "Incorrect", "Refused", "Unresolved"],
                    ["#256C79", "#DE8967", "#C7CCD1", "#614765"],
                )
            ):
                b.bar(
                    j + (i - 2) * 0.163,
                    value,
                    width=0.15,
                    bottom=bottom,
                    color=color,
                    hatch="///" if i == 2 else "",
                    edgecolor="white",
                    linewidth=0.35,
                    label=label if j == i == 0 else None,
                )
                if k == 0:
                    b.text(
                        j + (i - 2) * 0.163,
                        max(value / 2, 5),
                        str(int(value)),
                        fontsize=8,
                        color="white" if value >= 10 else "black",
                        ha="center",
                        va="center",
                    )
                bottom += value
    for ax, title in zip(axes, ["a   Direct response", "b   Two-stage response"]):
        ax.set_title(title, loc="left", fontweight="bold", fontsize=12, pad=14)
        ax.legend(
            loc="lower right",
            bbox_to_anchor=(1, 1.01),
            ncol=4,
            frameon=False,
            fontsize=9,
        )
        ax.set_ylim(0, 108)
        ax.set_ylabel("Questions (%)")
        ax.set_xticks(x, list(names.values()), fontsize=9)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.grid(axis="y", alpha=0.2)
        ax.set_axisbelow(True)
    b.set_xlabel(
        "Within each model, from left to right\nOriginal image   ·   Replacement image   ·   Blind (text only)   ·   Stem only   ·   Abstention offered",
        fontsize=9,
        labelpad=9,
    )
    fig.savefig(out / (d + ".png"), dpi=230)
    plt.close(fig)


def main():
    df = pd.read_csv(root / "control_completion/predictions.csv").rename(
        columns={"dataset": "cohort", "cluster_key": "patient", "anchor_id": "id"}
    )
    df.model = df.model.str.replace("medgemma", "gemma")
    idx = ["panel", "model", "cohort", "patient", "id"]
    y = (
        df.pivot(index=idx, columns="method", values="correct")
        .join(
            df.pivot(index=idx, columns="method", values="decision").add_suffix(
                "_decision"
            )
        )
        .reset_index()
    )
    assert len(y) == 5000 and not y.isna().any().any()
    own = table(
        "17",
        "Panel|Model|Original %|Replacement %|Δ [95% CI]|Both right|Both wrong|Original only|Replacement only",
    )
    acc = table(
        "18",
        "Cohort|Model|Protocol|Original|Replacement|Blind|Options or stem|Abstention offered",
    )
    x = table(
        "19",
        "Cohort|Model|References|n|Invalid|Original reference|Replacement reference|Δ [95% CI]",
    )
    v = table("20", "Panel|Cohort|Model|n|Invalid|Shuffled % [95% CI]|Δ [95% CI]")
    pairs = pd.read_json(out / "pairs.json").rename(
        columns={"dataset": "cohort", "cluster": "patient"}
    )
    complete = True
    fig, ax = plt.subplots(figsize=(9, 4), layout="constrained")
    for index, m in enumerate(names):
        path = out / (m.replace("gemma", "medgemma") + ".csv")
        new = None
        if path.exists():
            new = pd.read_csv(path)
            assert not new.id.duplicated().any()
            if len(new) != 1126:
                new = None
        if new is None:
            complete = False
        else:
            h = pairs.merge(new.query("arm=='C2'"), on="id", validate="one_to_one")
            assert len(h) == 500
            h["delta"] = h.replacement_correct - h.correct
            for c, g in subsets(h):
                for eq, k in [(True, "Agree"), (False, "Differ")]:
                    z = g[(g.original == g.replacement) == eq]
                    assert (
                        ((z.correct + z.replacement_correct) <= 1).all()
                        if not eq
                        else (z.correct == z.replacement_correct).all()
                    )
                    cols = ["correct", "replacement_correct", "delta"]
                    x.append(
                        [c, names[m], k, len(z), int((z.status != "scored").sum())]
                        + [ci(z[a].mean(), s) for a, s in zip(cols, boot(z, cols))]
                    )
        for key, label in [("screened_500", "Primary"), ("original_500", "Pre-screen")]:
            g = y[(y.panel == key) & (y.model == m)].copy()
            assert len(g) == 500
            a, b = g.sighted_direct, g.wrong_image_direct
            g["diff"] = a - b
            g["own_gain"] = a - g.text_only_direct
            g["rep_gain"] = b - g.text_only_direct
            cols = ["own_gain", "rep_gain", "diff"]
            s = boot(g, cols)
            own.append(
                [
                    label,
                    names[m],
                    pct(a.mean()),
                    pct(b.mean()),
                    ci((a - b).mean(), s[2]),
                ]
                + [
                    int(((a == i) & (b == j)).sum())
                    for i, j in [(1, 1), (0, 0), (1, 0), (0, 1)]
                ]
            )
            if label == "Primary":
                for j, col in enumerate(cols):
                    val = 100 * g[col].mean()
                    l, u = np.percentile(s[j] * 100, [2.5, 97.5])
                    ax.errorbar(
                        val,
                        4 - index + 0.21 * (1 - j),
                        xerr=[[val - l], [u - val]],
                        fmt=["o", "s", "D"][j],
                        capsize=3,
                        color=colors[j],
                        label=(
                            [
                                "Original − blind",
                                "Replacement − blind",
                                "Original − replacement",
                            ][j]
                            if not index
                            else None
                        ),
                    )
                for c, z in subsets(g, False):
                    values = [
                        ci(z[a].mean(), sample)
                        for a, sample in zip(methods, boot(z, methods))
                    ]
                    acc.append([c, names[m], "Direct"] + values[:4] + ["–"])
                    acc.append([c, names[m], "Two-stage"] + values[4:])
            if new is not None:
                h = g.merge(new.query("arm=='C3'"), on="id", validate="one_to_one")
                assert len(h) == 500
                h["change"] = h.correct - h.sighted_direct
                for c, z in subsets(h):
                    cols = ["correct", "change"]
                    v.append(
                        [
                            label,
                            c,
                            names[m],
                            len(z),
                            int((z.status != "answered").sum()),
                        ]
                        + [ci(z[a].mean(), s) for a, s in zip(cols, boot(z, cols))]
                    )
    ax.set_yticks(range(4, -1, -1), list(names.values()))
    ax.axvline(0, color="#333333", lw=0.8, ls="--")
    ax.set_xlabel("Paired accuracy difference (percentage points)")
    ax.legend(
        ncol=3, frameon=False, loc="lower center", bbox_to_anchor=(0.45, 1), fontsize=9
    )
    ax.spines[["top", "right", "left"]].set_visible(False)
    fig.savefig(out / "S6.png", dpi=240)
    plt.close(fig)
    for d, c in list(cohorts.items())[:-1]:
        plot(y[(y.panel == "screened_500") & (y.cohort == d)], c, d)
    if not complete:
        del tables["19"], tables["20"]
    print("complete", complete, own[1::2])
    (out / "panel_tables.json").write_text(json.dumps(tables, default=int))


if __name__ == "__main__":
    main()
