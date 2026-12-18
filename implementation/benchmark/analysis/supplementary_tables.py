"""Generate compact tables from the retained benchmark sensitivity analyses."""

import pandas as pd
from benchmark.analysis.paired_statistics import names, out


def build():
    def read(name, keys):
        return pd.read_csv(out / (name + ".csv")).set_index(keys, verify_integrity=True)

    def span(r):
        return f"{r.delta:+.1f} [{r.low:.1f}, {r.high:.1f}]".replace("-", "−")

    def pair(r):
        return f"{r.standard:.1f} / {r.blind:.1f}"

    a = read("structured_sensitivity", ["group", "model"])
    b = read("structured_swap", "model")
    c = read("pair_weights", ["model", "arm"])
    d = read("narrative_sensitivity", ["group", "model"])
    tables = []

    def new(title, note, header):
        v = [header.split("|")]
        tables.append((title, note, v))
        return v

    v = new(
        "Reference frequency and accuracy on binary questions",
        "Include configurations with at least five patients per reference answer. Cells show image and blind accuracy (%). The balanced difference uses 10,000 patient-level multiplier draws for the 95% interval. Ties contribute only to overall and balanced estimates.",
        "Model|Observed|More frequent|Less frequent|Balanced|Balanced difference",
    )
    for m, name in names.items():
        v.append(
            [name]
            + [
                pair(a.loc[j, m])
                for j in ["binary_5_raw", "all_common", "all_rare", "binary_5"]
            ]
            + [span(a.loc["binary_5", m])]
        )
    v = new(
        "Sensitivity to the minimum number of patients per answer",
        "Image minus blind accuracy in percentage points with equal answer weights. Column headings give the minimum number of patients per answer. The final column applies a minimum of five to each of three or more choices.",
        "Model|1|3|5|10|20|Multiple choices [95% interval]",
    )
    for m, name in names.items():
        v.append(
            [name]
            + [f'{a.loc[f"binary_{j}",m].delta:+.1f}' for j in [1, 3, 5, 10, 20]]
            + [span(a.loc["multi_5", m])]
        )
    v = new(
        "Repeated questions and replacement images",
        "Pair accuracy requires correct answers on both patients. Match wording, ordered choices and image requirements within a cohort and require different patients and reference answers. Overlapping pairs are summarized by pair, question and configuration.",
        "Model|Pair|Question|Configuration|Blind|Original|Replacement|Difference",
    )
    for m, name in names.items():
        r = b.loc[m]
        v.append(
            [name]
            + [
                f'{c.loc[(m,"standard"),j]:.1f} / {c.loc[(m,"blind"),j]:.1f}'
                for j in ["pair", "item", "template"]
            ]
            + [int(r.blind), int(r.own), int(r.other), span(r)]
        )
    v = new(
        "Answer length on narrative-derived questions",
        "Accuracy with images / blind accuracy (%) by whether the reference was the uniquely longest option, another option when one option was longest, or any option when two or more options tied for maximum length. Length was measured in characters after trimming surrounding whitespace. The strata differ in clinical content and number of options.",
        "Model|Longest|Shorter|Tie",
    )
    for m, name in names.items():
        v.append(
            [name]
            + [pair(d.loc["length_" + j, m]) for j in ["longest", "shorter", "tie"]]
        )
    return tables
