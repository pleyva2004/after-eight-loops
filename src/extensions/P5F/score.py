"""Loading, checking and scoring for P5F.  This side sees realized outcomes."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from p5 import data  # noqa: E402
from policy import EXTRA_LOOPS, cap_runs, select  # noqa: E402

DEPTHS = np.arange(8, 33)                 # depths a fixed-depth baseline can use
PERCENTS = (0, 5, 10, 15, 20, 25, 50, 75, 100)
FORECASTS = {"confidence": "pred_conf", "confidence_plus_motion": "pred_state"}


def load() -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """One row per prompt and seed, sorted by (prompt, seed), plus NLL and top-1 correctness
    at every depth 8..32 as arrays [row, depth].  Stops on any input mismatch."""
    fc = pd.read_csv(ROOT / "outputs" / "P5" / "forecast.csv")
    assert len(fc) == 360 and not fc.duplicated(["prompt", "seed"]).any()
    assert fc.prompt.nunique() == 120 and fc.family.nunique() == 12 and sorted(fc.seed.unique()) == [11, 23, 47]
    assert (fc.split == "test").all() and (fc.groupby("family").size() == 30).all()
    fc = fc.sort_values(["prompt", "seed"]).reset_index(drop=True)

    loops = data.loops(("test",))
    target = data.prompts().set_index("prompt").target_token_id
    loops["correct"] = (loops.top_token == loops.prompt.map(target)).astype(int)
    keys = ["family", "pair", "prompt", "seed"]
    loops = loops[loops.t.isin(DEPTHS)]
    wide = loops.pivot(index=keys, columns="t", values=["nll", "correct"])
    wide = wide.reindex(pd.MultiIndex.from_frame(fc[keys]))
    assert wide.notna().all().all(), "a forecast row has no matching loop rows"
    nll = wide["nll"][list(DEPTHS)].to_numpy(float)
    correct = wide["correct"][list(DEPTHS)].to_numpy(float)

    y = nll[:, 0] - nll[:, -1]
    mismatch = float(np.abs(y - fc.y.to_numpy()).max())
    assert mismatch < 1e-8, f"Y from P4 differs from forecast.csv by {mismatch}"
    df = fc[keys + ["y", "pred_conf", "pred_state"]].copy()
    df["y_file"] = df.y
    df["y"] = y
    df.attrs["y_mismatch"] = mismatch
    return df, nll, correct


class Sample:
    """A set of rows (the test set, or one bootstrap resample of it) with the arrays scoring needs."""

    def __init__(self, df: pd.DataFrame, nll: np.ndarray, correct: np.ndarray, rows: np.ndarray, ids: np.ndarray):
        self.ids = ids
        self.n = len(rows)
        self.scores = {name: df[col].to_numpy()[rows] for name, col in FORECASTS.items()}
        self.nll = nll[rows]
        self.correct = correct[rows]
        self.l8, self.l32 = self.nll[:, 0], self.nll[:, -1]
        self.c8, self.c32 = self.correct[:, 0], self.correct[:, -1]
        self.y = self.l8 - self.l32

    def outcome(self, z: np.ndarray) -> dict:
        """Metrics of an action vector z; z may be fractional (inclusion probabilities)."""
        z = np.asarray(z, dtype=float)
        k = float(z.sum())
        return {"continued": k, "mean_loops": 8 + EXTRA_LOOPS * k / self.n,
                "mean_loss": float(np.mean(self.l8 - z * self.y)),
                "top1_accuracy": float(np.mean(self.c8 + z * (self.c32 - self.c8))),
                "corrected": float(np.sum(z * (1 - self.c8) * self.c32)),
                "regressed": float(np.sum(z * self.c8 * (1 - self.c32)))}

    def fixed_depth(self, k: int) -> dict:
        """Every run stops at depth floor(L) or floor(L)+1, L = 8 + 24 k / n; the deeper one with
        probability L - floor(L).  Reported as the exact expectation."""
        total = 8 * self.n + EXTRA_LOOPS * k                    # integer, so no rounding in L
        low, rem = divmod(total, self.n)
        w = rem / self.n
        i = low - 8
        j = min(i + 1, len(DEPTHS) - 1)
        loss = (1 - w) * self.nll[:, i] + w * self.nll[:, j]
        acc = (1 - w) * self.correct[:, i] + w * self.correct[:, j]
        return {"continued": np.nan, "mean_loops": total / self.n, "mean_loss": float(loss.mean()),
                "top1_accuracy": float(acc.mean()),
                "corrected": float((1 - w) * np.sum((1 - self.c8) * self.correct[:, i])
                                   + w * np.sum((1 - self.c8) * self.correct[:, j])),
                "regressed": float((1 - w) * np.sum(self.c8 * (1 - self.correct[:, i]))
                                   + w * np.sum(self.c8 * (1 - self.correct[:, j])))}

    def evaluate(self) -> tuple[dict, dict]:
        """All policies at all caps.  Keys are (policy, percent); percent is None for the two fixed
        policies.  Also returns the action vectors of the deterministic policies."""
        res, act = {}, {}
        for name, z in (("always_stop", np.zeros(self.n, bool)), ("always_continue", np.ones(self.n, bool))):
            act[(name, None)] = z
            res[(name, None)] = self.outcome(z)
        for pct in PERCENTS:
            cap = cap_runs(pct, self.n)
            for name in FORECASTS:
                act[(name, pct)] = select(self.scores[name], self.ids, cap)
            act[("oracle_uses_outcomes", pct)] = select(self.y, self.ids, cap)
            k = int(act[("confidence", pct)].sum())
            assert k == int(act[("confidence_plus_motion", pct)].sum()), \
                "the two forecasts spend differently; matched baselines would need one row each"
            for name in (*FORECASTS, "oracle_uses_outcomes"):
                res[(name, pct)] = self.outcome(act[(name, pct)])
            res[("random_same_spend", pct)] = self.outcome(np.full(self.n, k / self.n))
            res[("fixed_depth_same_spend", pct)] = self.fixed_depth(k)
            act[("oracle_matched_count", pct)] = select(self.y, self.ids, k)
            res[("oracle_matched_count", pct)] = self.outcome(act[("oracle_matched_count", pct)])
        return res, act
