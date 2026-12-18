"""Compute ordinal and binary agreement on paired zero-to-five ratings."""
import numpy as np

def agreement(scores):
    """Linearly weighted Cohen kappa and Gwet AC2 with all six levels."""
    x = np.asarray(scores)
    if x.ndim != 2 or x.shape[1] != 2 or not len(x) or not np.isin(x, range(6)).all():
        raise ValueError("Supply n paired ratings, each an integer from 0 to 5")
    x = x.astype(int)
    w = 1 - np.abs(np.subtract.outer(np.arange(6), np.arange(6))) / 5
    margins = [np.bincount(r, minlength=6) / len(x) for r in x.T]
    p = np.mean(margins, axis=0)
    observed = w[tuple(x.T)].mean()
    chance = w.sum() / 30 * np.sum(p * (1 - p))
    independent = margins[0] @ w @ margins[1]
    return dict(
        weighted_kappa=(observed - independent) / (1 - independent)
        if independent < 1 else float("nan"),
        ac2=(observed - chance) / (1 - chance),
        raw=np.mean((x[:, 0] >= 4) == (x[:, 1] >= 4)),
    )
