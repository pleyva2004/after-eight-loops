"""The allocation rule of P5F.  It sees scores, a tie-breaking ID and a cap.  Nothing else.

This module imports no data loader and no scoring code.  The oracle is the same rule fed the
realized benefit instead of a forecast; only the scoring code does that, and labels it.
"""
from __future__ import annotations

import numpy as np

EXTRA_LOOPS = 24


def cap_runs(percent: int, n: int) -> int:
    """floor(percent/100 * n), in integer arithmetic."""
    return percent * n // 100


def select(scores: np.ndarray, ids: np.ndarray, cap: int) -> np.ndarray:
    """Boolean action z: continue the (at most CAP) runs with the largest strictly positive scores.
    Equal scores are taken in increasing order of ID."""
    scores = np.asarray(scores, dtype=float)
    ids = np.asarray(ids)
    assert cap >= 0 and len(scores) == len(ids) and np.isfinite(scores).all()
    assert len(set(ids.tolist())) == len(ids), "tie-breaking IDs must be distinct"
    order = np.lexsort((ids, -scores))          # last key is primary: score descending, then ID
    order = order[scores[order] > 0][:cap]
    z = np.zeros(len(scores), dtype=bool)
    z[order] = True
    return z
