"""Build offline supplement tables for the frozen control experiments."""

from collections import Counter

import pandas as pd

from benchmark.controls import evaluate_controls as controls


def length_baselines(cohort, scope, items):
    hits = ties = 0
    weighted_hits = 0.0
    for answer, choices in items:
        lengths = {label: len(choice.strip()) for label, choice in choices.items()}
        maximum = max(lengths.values())
        longest = [label for label, length in lengths.items() if length == maximum]
        eligible = answer in longest
        hits += eligible and len(longest) == 1
        ties += len(longest) > 1
        weighted_hits += int(eligible) / len(longest)
    return [
        dict(scope=scope, cohort=cohort, question_type="report-derived",
             metric=metric, numerator=numerator, denominator=len(items),
             rate=numerator / len(items), ties=ties)
        for metric, numerator in (("unique_longest_correct", hits),
                                  ("longest_uniform_ties", weighted_hits))
    ]


def main():
    out = controls.OUT
    plan, _ = controls.build_plan()
    predictions = pd.read_csv(out / "predictions.csv")
    keys = ["panel", "model", "method", "anchor_id"]
    expected = {(panel, model, method, controls.anchor(task), task["item"]["dataset"])
                for panel, model, method, _, task in plan}
    actual = set(predictions[keys + ["dataset"]].itertuples(index=False, name=None))
    if actual != expected or len(predictions) != len(plan) or predictions.duplicated(keys).any():
        raise ValueError("Predictions must match every planned condition and cohort exactly once.")

    decisions = (
        predictions.groupby(["panel", "dataset", "model", "method", "decision"])
        .size().unstack(fill_value=0)
    )
    decisions["n"] = decisions.sum(axis=1)
    if decisions["n"].sum() != len(plan):
        raise ValueError("Missing response decisions.")
    decisions.to_csv(out / "supplement_response_status.csv")

    transitions = []
    index = ["panel", "dataset", "model", "anchor_id"]
    pairs = predictions.pivot(index=index, columns="method", values="correct")
    for protocol in ("direct", "two_stage"):
        sighted = pairs[f"sighted_{protocol}"]
        text_only = pairs[f"text_only_{protocol}"]
        indicators = pd.DataFrame({
            "both_correct": sighted.eq(1) & text_only.eq(1),
            "both_wrong": sighted.eq(0) & text_only.eq(0),
            "image_corrected": sighted.eq(1) & text_only.eq(0),
            "image_harmed": sighted.eq(0) & text_only.eq(1),
        })
        assert indicators.sum(axis=1).eq(1).all()
        table = indicators.groupby(level=index[:-1]).sum()
        table["n"] = table.sum(axis=1)
        table["delta_pp"] = 100 * (table.image_corrected - table.image_harmed) / table.n
        transitions.append(table.reset_index().assign(protocol=protocol))
    pd.concat(transitions).to_csv(out / "supplement_control_transitions.csv", index=False)

    bias = []
    for cohort in controls.experiment.review.COHORTS:
        bank = controls.experiment.read_bank(cohort, "general")
        labels = Counter(question["correct_answer"] for _, question, _ in bank.values())
        for label, count in sorted(labels.items()):
            bias.append(dict(scope="current_bank", cohort=cohort, question_type="RADS-style",
                             metric=f"always_{label}", numerator=count, denominator=len(bank),
                             rate=count / len(bank), ties=None))
        specific = controls.experiment.read_bank(cohort, "specific")
        bias.extend(length_baselines(cohort, "current_bank", [
            (question["correct_answer"], question["choices"])
            for _, question, _ in specific.values()
        ]))
    panels = {(panel, controls.anchor(task)): task["item"]
              for panel, _, method, _, task in plan if method == "sighted_direct"}
    for panel in controls.PANELS:
        for cohort in controls.experiment.review.COHORTS:
            items = [item for (p, _), item in panels.items() if p == panel and item["dataset"] == cohort]
            assert items and all(item["type"] == "specific" for item in items)
            bias.extend(length_baselines(cohort, panel, [
                (item["answer"], item["choices"]) for item in items
            ]))
    pd.DataFrame(bias).to_csv(out / "supplement_option_bias.csv", index=False)


if __name__ == "__main__":
    main()
