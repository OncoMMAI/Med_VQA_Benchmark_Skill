"""Numerical checks on wholly synthetic groups, including repeat examinations."""

import pandas as pd
import numpy as np

from benchmark.analysis.answer_balance import balanced, names
from benchmark.analysis.repeated_questions import partners


def test_balanced_three_classes_and_unequal_group_sizes():
    x = pd.DataFrame(
        dict(
            template=list("aaabbbb"), patient=[1, 2, 3, 1, 4, 5, 6], pos=list("AABABCC")
        )
    )
    for m in names:
        x["standard" + m] = [1, 0, 0, 1, 1, 1, 0]
        x["blind" + m] = [1, 1, 0, 0, 0, 1, 1]
    point, draws = balanced(x, 200)
    assert np.allclose(point[0], (3 * 0.25 + 4 * 5 / 6) / 7)
    assert np.allclose(point[1], (3 * 0.5 + 4 / 3) / 7)
    assert np.allclose(balanced(x, equal=True)[0][0], (0.25 + 5 / 6) / 2)
    assert np.allclose(draws, balanced(x, 200)[1])
    assert np.isfinite(draws).all()


def test_exclude_same_patient_and_same_answer():
    x = pd.DataFrame(
        dict(template=list("aaaab"), patient=[1, 1, 2, 3, 1], pos=list("ABABA"))
    )
    assert partners(x, 1).tolist() == [1, 1, 2, 2, 0]
    assert partners(x, pd.Series([1, 0, 1, 0, 1])).tolist() == [0, 1, 0, 2, 0]


def test_bootstrap_seed_and_independent_cohort_draws():
    from benchmark import DEFAULT_SEED
    from benchmark.analysis.paired_statistics import boot
    from benchmark.controls import prepare_abstention_sample, prepare_matched_cases
    from benchmark.review import sampling

    assert DEFAULT_SEED == prepare_abstention_sample.SEED == prepare_matched_cases.SEED == sampling.SEED == 42
    data = pd.DataFrame({
        "cohort": ["liver_ct", "liver_ct", "lung_ct", "lung_ct"],
        "patient": ["a", "b", "c", "d"],
        "value": [0, 1, 1, 0],
    })
    draws = boot(data, ["value"], n=100)
    np.testing.assert_array_equal(draws, boot(data, ["value"], n=100))
    # Restarting the same stream in both cohorts would give a constant 0.5.
    assert draws.std() > 0
