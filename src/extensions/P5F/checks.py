"""The writer's own checks of P5F (not an independent verification)."""
from __future__ import annotations

import itertools
from pathlib import Path

import numpy as np
import pandas as pd

from policy import EXTRA_LOOPS, cap_runs, select
from score import PERCENTS, Sample, data


def exhaustive() -> str:
    """All 2^8 action vectors of a small example with ties, zeros and negative scores."""
    scores = np.array([0.5, -0.2, 0.3, 0.3, 0.0, 0.3, -0.7, 0.5])
    ids = np.array(list("hgfedcba"))
    every = np.array(list(itertools.product([0, 1], repeat=len(scores))))
    for budget in range(0, EXTRA_LOOPS * len(scores) + EXTRA_LOOPS, 7):
        z = select(scores, ids, budget // EXTRA_LOOPS)
        feasible = every[EXTRA_LOOPS * every.sum(1) <= budget]
        assert EXTRA_LOOPS * z.sum() <= budget
        assert np.isclose(z @ scores, (feasible @ scores).max())
        assert not (z & (scores <= 0)).any()
    assert not select(scores, ids, 0).any()
    assert sorted(ids[select(scores, ids, 3)]) == ["a", "c", "h"]   # both 0.5 scores, then ID 'c' among three 0.3
    return "Exhaustive example (8 runs, ties, a zero, negatives; every budget 0..192 in steps of 7): the rule is feasible, attains the maximum over all 256 subsets, takes no score <= 0, and breaks ties by ID."


def on_test(sample: Sample, res: dict, act: dict, seed: int = 227) -> list[str]:
    out = []
    for (name, pct), z in act.items():
        if pct is not None:
            assert z.sum() <= cap_runs(pct, sample.n)
    out.append("Every capped policy spends at most 24*floor(cap) extra loops.")
    for name in ("confidence", "confidence_plus_motion", "oracle_uses_outcomes"):
        assert not act[(name, 0)].any() and res[(name, 0)] == res[("always_stop", None)]
    out.append("Zero budget reproduces always stopping.")
    assert np.isclose(res[("always_stop", None)]["mean_loss"], sample.l8.mean())
    assert np.isclose(res[("always_continue", None)]["mean_loss"], sample.l32.mean())
    out.append("Always stopping and always continuing reproduce the mean P4 loss at loops 8 and 32.")
    for pct in PERCENTS:
        best = res[("oracle_uses_outcomes", pct)]["mean_loss"]
        for name in ("confidence", "confidence_plus_motion", "random_same_spend", "always_stop"):
            key = (name, None if name == "always_stop" else pct)
            assert best <= res[key]["mean_loss"] + 1e-12
    out.append("The oracle's loss is no larger than that of every 8-or-32 policy at the same cap.")

    rng = np.random.default_rng(seed)
    for _ in range(20):
        perm = rng.permutation(sample.n)
        for flip in (1, -1):
            other = Sample.__new__(Sample)
            other.__dict__.update(sample.__dict__)
            other.nll = sample.nll[perm] if flip == 1 else sample.nll[:, ::-1]
            other.correct = sample.correct[perm] if flip == 1 else sample.correct[:, ::-1]
            other.l8, other.l32 = other.nll[:, 0], other.nll[:, -1]
            other.c8, other.c32 = other.correct[:, 0], other.correct[:, -1]
            other.y = other.l8 - other.l32
            _, changed = other.evaluate()
            for key, z in act.items():
                if not key[0].startswith("oracle"):
                    assert np.array_equal(z, changed[key]), key
    out.append("Outcomes shuffled (20 permutations) or sign-flipped with scores fixed: no deployable decision changed.")
    return out


def recompute(decisions: Path, policies: Path, policy: str, pct: int) -> str:
    """Rebuild one policy's metrics from P4 rows and the chosen IDs alone, with plain loops."""
    d = pd.read_csv(decisions)
    d = d[(d.policy == policy) & (d.cap_percent == pct)]
    chosen = {(r.prompt, int(r.seed)) for r in d.itertuples() if r.z == 1}
    lp = data.loops(("test",))
    lp = lp[lp.t.isin([8, 32])]
    target = data.prompts().set_index("prompt").target_token_id.to_dict()
    rows = {(r.prompt, int(r.seed), int(r.t)): (r.nll, int(r.top_token) == int(target[r.prompt])) for r in lp.itertuples()}
    keys = sorted({(p, s) for p, s, _ in rows})
    assert len(keys) == 360 and chosen <= set(keys)
    loss = sum(rows[(p, s, 32 if (p, s) in chosen else 8)][0] for p, s in keys) / len(keys)
    acc = sum(rows[(p, s, 32 if (p, s) in chosen else 8)][1] for p, s in keys) / len(keys)
    row = pd.read_csv(policies)
    row = row[(row.policy == policy) & (row.cap_percent == pct)].iloc[0]
    assert abs(loss - row.mean_loss) < 1e-9 and abs(acc - row.top1_accuracy) < 1e-9 and len(chosen) == row.continued
    return (f"Recomputed `{policy}` at the {pct}% cap from P4 rows and the IDs in decisions.csv with plain loops: "
            f"{len(chosen)} continued, loss {loss:.7f}, top-1 {acc:.7f}; agrees with policies.csv within 1e-9.")
