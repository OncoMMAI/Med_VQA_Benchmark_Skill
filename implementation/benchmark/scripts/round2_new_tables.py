"""Generate compact tables from the retained benchmark sensitivity analyses."""

import pandas as pd
from round2_stats import names, out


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
        "Each of 37 question configurations had at least five patients per reference answer (3,817 questions from 1,688 patients). Each cell gives accuracy with images / blind accuracy (%). The final column gives the balanced difference in percentage points with a pointwise 95% interval from 10,000 patient-level exponential multiplier draws. The same weight applied to all responses from each patient. The 20 questions from one configuration with tied frequencies contributed to the overall and balanced estimates only.",
        "Model|Observed|More frequent (3,162)|Less frequent (635)|Balanced|Balanced difference",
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
        "Image minus blind accuracy in percentage points after weighting answers equally within each configuration. For the binary analyses, thresholds of 1, 3, 5, 10 and 20 patients retained 5,919, 4,725, 3,817, 3,171 and 1,095 questions, respectively. The last column extends the five-patient threshold to every offered option on questions with three or more choices (419 questions, six configurations).",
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
        "The first three columns give the percentage of pairs answered correctly on both patients with images / blind. The 96,289 pairs involved 9,839 questions with identical wording, ordered options and image requirements within cohort, different patients and different references. We averaged over pairs, then separately over questions and configurations after averaging each question over eligible partners. Pairs overlap. The final columns use the 143 discordant pairs from the separate replacement experiment. Counts are correct against the original reference. Differences are original minus replacement accuracy in percentage points with original-patient clustered 95% intervals.",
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
        "Model|Longest (4,394)|Shorter (6,994)|Tie (981)",
    )
    for m, name in names.items():
        v.append(
            [name]
            + [pair(d.loc["length_" + j, m]) for j in ["longest", "shorter", "tie"]]
        )
    return tables
