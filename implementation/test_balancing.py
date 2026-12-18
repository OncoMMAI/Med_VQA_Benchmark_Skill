"""Numerical checks on wholly synthetic groups, including repeat examinations."""

import sys
from pathlib import Path
import pandas as pd
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "benchmark/scripts"))
from round2_extensions import balanced, names
from round2_repeated import partners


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
