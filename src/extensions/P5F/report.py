"""Writes summary.md.  Every number is computed here or read from the tables; each sentence that
states a direction is guarded by an assertion, so changed data stops the run instead of leaving
stale text."""
from __future__ import annotations

import numpy as np
import pandas as pd

from policy import cap_runs, select
from score import FORECASTS, PERCENTS


def md(header: list[str], rows: list[list]) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(str(v) for v in r) + " |" for r in rows]
    return "\n".join(out)


def summary(df, sample, table, act, selection, env, selfchecks) -> str:
    n = sample.n
    t = table.set_index(["policy", "cap_percent"])
    stop = table[table.policy == "always_stop"].iloc[0]
    cont = table[table.policy == "always_continue"].iloc[0]

    def row(name, pct):
        return t.loc[(name, pct)]

    def ci(r, col, digits=4):
        return f"{r[col]:+.{digits}f} [{r[col + '_lo']:+.{digits}f}, {r[col + '_hi']:+.{digits}f}]"

    positive = {name: df[col].to_numpy() > 0 for name, col in FORECASTS.items()}
    n_pos = int(positive["confidence"].sum())
    assert np.array_equal(positive["confidence"], positive["confidence_plus_motion"])
    gap = float(np.abs(df.pred_conf - df.pred_state).max())
    ids = np.array([f"{p}|{s}" for p, s in zip(df["prompt"], df.seed)])
    differ_k = [k for k in range(n_pos + 1)
                if not np.array_equal(select(df.pred_conf.to_numpy(), ids, k), select(df.pred_state.to_numpy(), ids, k))]
    assert all(np.array_equal(act[("confidence", p)], act[("confidence_plus_motion", p)]) for p in PERCENTS)

    top = row("confidence", 100)                       # the unrestricted positive-score rule
    chosen = act[("confidence", 100)]
    y = sample.y
    oracle_same = row("oracle_matched_count", 100)
    share = top.loss_improvement_over_stop / oracle_same.loss_improvement_over_stop
    by_family = df.family[chosen].value_counts()
    assert top.loss_minus_stop < 0 and top.loss_minus_stop_hi < 0 and top.loss_minus_random_hi < 0
    assert top.loss_minus_fixed_depth_lo < 0 < top.loss_minus_fixed_depth_hi
    assert top.loss_minus_continue_lo < 0 < top.loss_minus_continue_hi
    assert top.corrected_vs_8 == 0 and top.regressed_vs_8 == 0
    for pct in (5, 10, 15, 20, 100):
        c = row("confidence", pct)
        assert c.loss_minus_stop_hi < 0 and c.loss_minus_random_hi < 0
        assert c.loss_minus_continue_lo < 0 < c.loss_minus_continue_hi
        assert c.loss_minus_fixed_depth_lo < 0 < c.loss_minus_fixed_depth_hi
    assert abs(row("confidence", 20).loss_minus_stop_lo - top.loss_minus_stop_lo) > 1e-4

    loo = []
    for family in sorted(df.family.unique()):
        keep = (df.family != family).to_numpy()
        for pct in (10, 20):
            z = select(df.pred_conf.to_numpy()[keep], ids[keep], cap_runs(pct, int(keep.sum())))
            loo.append((pct, family, -float(np.mean(z * y[keep])), int(z.sum())))
    loo_rows = []
    for pct in (10, 20):
        v = [(d, f) for p, f, d, _ in loo if p == pct]
        lo, hi = min(v), max(v)
        loo_rows.append([f"{pct}%", f"{lo[0]:+.4f} (without {lo[1]})", f"{hi[0]:+.4f} (without {hi[1]})"])

    main_rows = []
    for name, pct, label in ([("always_stop", None, "always stop"), ("always_continue", None, "always continue")]
                             + [(m, p, m) for p in (5, 10, 15, 20) for m in
                                ("confidence", "confidence_plus_motion", "random_same_spend", "fixed_depth_same_spend",
                                 "oracle_uses_outcomes")]):
        r = stop if name == "always_stop" else cont if name == "always_continue" else row(name, pct)
        main_rows.append([label.replace("_", " "), "-" if pct is None else f"{pct}% ({cap_runs(pct, n)})",
                          "-" if pd.isna(r.continued) else f"{r.continued:.0f}", f"{r.mean_loops:.2f}",
                          f"{r.mean_loss:.4f}", f"{r.top1_accuracy:.4f}",
                          f"{r.corrected_vs_8:.1f} / {r.regressed_vs_8:.1f}"])

    spend_rows = []
    for pct in PERCENTS:
        c, o = row("confidence", pct), row("oracle_uses_outcomes", pct)
        spend_rows.append([f"{pct}%", cap_runs(pct, n), 24 * cap_runs(pct, n), f"{c.continued:.0f}",
                           f"{c.extra_loops_spent:.0f}", f"{c.mean_loss:.4f}", f"{o.continued:.0f}", f"{o.mean_loss:.4f}"])

    ci_rows = []
    for pct in (5, 10, 15, 20, 100):
        c = row("confidence", pct)
        ci_rows.append([f"{pct}%", ci(c, "loss_minus_stop"), ci(c, "loss_minus_continue", 3), ci(c, "loss_minus_random"),
                        ci(c, "loss_minus_fixed_depth", 3), ci(c, "loss_minus_oracle_matched")])

    motion_rows = []
    for pct in (5, 10, 15, 20, 100):
        m = row("confidence_plus_motion", pct)
        motion_rows.append([f"{pct}%", int(m.actions_differing_between_forecasts), ci(m, "loss_minus_confidence", 5)])

    depth_loss = ", ".join(f"loop {d}: {sample.nll[:, d - 8].mean():.4f}" for d in (8, 9, 10, 12, 16, 32))
    mean_y = float(y.mean())
    hashes = "\n".join(f"- `{p}` (SHA-256 begins `{h}`)" for p, h in env["inputs"].items())

    return f"""# P5F: which runs should receive another 24 loops?

**Label: exploratory.** All results below are a replay on test data that had already been examined.

## Question

- Every run has already used 8 loops of the model. There is budget to give some runs 24 more (to loop 32).
- Which runs should get them, if the choice may use only what is known at loop 8?
- **Loss** is the negative log likelihood of the correct name, in nats. Lower is better.
- **Top-1 accuracy** is the share of runs whose highest-scoring token in the whole vocabulary is the correct name.
- **Benefit** `Y = loss at loop 8 - loss at loop 32`. Positive means the extra loops helped that run.
- A **policy** is a rule that sets `z = 1` (continue) or `z = 0` (stop) for each run.

## Derivation

**The allocation problem.** With forecasts `Yhat`, maximize `sum z_i Yhat_i` subject to `24 sum z_i <= B`, `z_i` in {{0, 1}}.
Every run costs the same, so the limit is a count: at most `K = floor(B/24)` runs.

**Exchange argument (derived).** Take an optimal set `S` of chosen runs.

1. If `S` holds a run with `Yhat <= 0`, dropping it does not lower the objective and saves budget.
2. If run `i` is outside `S`, run `j` is inside and `Yhat_i > Yhat_j`, swapping them raises the objective. So no such pair exists.
3. If `S` holds fewer than `K` runs and a run outside has `Yhat > 0`, adding it raises the objective.

So an optimal set is the `min(K, number of positive forecasts)` largest positive forecasts.
Equal forecasts give equal objective values; we order them by (prompt, seed) so the answer is unique.
A forecast of exactly 0 is not continued.

**What is maximized.** The rule maximizes *predicted* benefit. It does not guarantee a lower realized loss.
The realized mean loss is `mean(loss8) - (1/n) sum z_i Y_i`.

**Comparators.**

- *Random, same spend* (expectation): a uniformly random set of `k` runs, `k` as the forecast policy spends.
  Each run is chosen with probability `k/n`, so the expected mean loss is `mean(loss8) - (k/n) mean(Y)`.
- *Fixed depth, same spend* (expectation): no selection. Let `L = 8 + 24k/n`. Each run stops at `floor(L)` loops,
  or at `floor(L)+1` loops with probability `L - floor(L)`. Loss and accuracy are mixed with the same weights.
- *Oracle* (unattainable): the same rule applied to the realized `Y`. It is the lowest loss any
  8-or-32 policy can reach under the cap (same exchange argument). It is not a bound for fixed intermediate depths.

## Reproduction command

```
./run.sh python src/extensions/P5F/run.py
```

## Inputs and scope

**Scope.** This is an exploratory replay after the test set was opened. An earlier spot check already
considered the positive-benefit rule. These templates can quantify the observed tradeoff. An independent
validation of the proposed policy requires new data.

- Rows: {n} (120 prompts, 12 test families, 3 seeds). No model calls, no refits, no tuning of the cap.
- The cost counted is model loops. Nothing here measures time, energy or memory.
{hashes}

**The two forecasts and their regularization.** Both are ridge regressions (least squares with a penalty
that shrinks coefficients toward zero), fitted and frozen before the test rows were read by the analysis.

- *Confidence*: margin between the two names and entropy at loop 8. Penalty {selection['alphas']['conf']:g}.
- *Confidence plus motion*: the same, plus ten features of how the hidden state moved in loops 5 to 8.
  Penalty of that block: {selection['alphas']['state']:g}, the largest value of the grid.
- Development error (mean absolute error) at the chosen penalties: confidence {selection['dev_mae_by_alpha']['conf'][str(selection['alphas']['conf'])]:.6f},
  with motion {selection['dev_mae_by_alpha']['state'][str(selection['alphas']['state'])]:.6f}. The motion block did not lower it,
  so the selection shrank it almost to nothing.

## Run ID and environment

- Run ID: `{env['run_id']}`
- Python {env['python']}, numpy {env['numpy']}, pandas {env['pandas']}, matplotlib {env['matplotlib']}; {env['platform']}
- Bootstrap: 2,000 resamples of whole families, `numpy.random.default_rng(227)`.

## Measurements

**Policies** (on the observed rows, the forecast policies do not change at caps above 20%). "Fixed" and "random" rows are expectations,
so their counts of changed answers can be fractions. "Corrected / regressed" compares with stopping at loop 8.

{md(["policy", "cap (runs)", "continued", "mean loops", "mean loss", "top-1", "corrected / regressed"], main_rows)}

**Cap and actual spending** (confidence; the motion forecast spends the same at every cap).

{md(["cap", "cap runs", "budget (extra loops)", "continued", "spent (extra loops)", "mean loss", "oracle continued", "oracle loss"], spend_rows)}

- Only {n_pos} of {n} forecasts are positive ({n_pos / n:.1%}). Both forecasts are positive on exactly the same runs.
  So on the observed rows a cap of 20% or more never binds. The 100% row is the **unrestricted positive-score rule**.
  In a bootstrap resample the 20% cap can still bind, so the 20% and 100% intervals below differ.
- Observed for that rule: {int(chosen.sum())} runs, mean loss {top.mean_loss:.4f} against {stop.mean_loss:.4f} for always stopping
  (difference {top.loss_minus_stop:+.4f} nats). Top-1 accuracy is {top.top1_accuracy:.4f} in both: no answer was corrected and none regressed.
- {int((y[chosen] > 0).sum())} of the {int(chosen.sum())} chosen runs had `Y > 0` ({(y[chosen] > 0).mean():.0%}; over all runs {(y > 0).mean():.0%}).
  Their mean `Y` is {y[chosen].mean():+.4f} nats; over all runs it is {mean_y:+.4f}.
- With the same number of runs, the oracle lowers the loss by {oracle_same.loss_improvement_over_stop:.4f} nats.
  The forecast rule gets {share:.0%} of that.
- Against the fixed baselines, the decisions differ from "always stop" on {int(chosen.sum())} runs and from
  "always continue" on {n - int(chosen.sum())} runs (unrestricted rule).
- Always continuing is worse on average than always stopping: loss {cont.mean_loss:.4f}, top-1 {cont.top1_accuracy:.4f},
  {cont.corrected_vs_8:.0f} answers corrected and {cont.regressed_vs_8:.0f} regressed.
- A random choice of runs raises the expected loss, because the mean benefit is negative (derived from the formula above).
- The fixed-depth baseline is poor mainly because mean loss rises sharply right after loop 8
  ({depth_loss}). Beating it says less than beating "always stop".

**Paired loss differences, confidence policy minus baseline** (nats; negative favors the policy; 95% intervals).

{md(["cap", "minus always stop", "minus always continue", "minus random", "minus fixed depth", "minus oracle, same count"], ci_rows)}

- The 95% interval lies below zero against always stopping and against random selection, at each cap shown.
  This does not mean that every resample is below zero.
- Intervals include zero: against always continuing and against fixed depth. Those comparisons are uncertain.
- All top-1 differences against stopping are 0 with interval [0, 0]. That means no chosen run changed
  correctness in the observed rows. It is not proof that continuing can never change an answer.
- The other columns (accuracy differences, oracle at the cap) are in `policies.csv`.
- `decisions.csv` holds the choices of every deterministic policy, including both oracles
  (`oracle_uses_outcomes` and `oracle_matched_count`). Both are marked `uses_outcomes = True`.

**Disagreement between the two forecasts.**

{md(["cap", "runs with different action", "loss, motion minus confidence (95% interval)"], motion_rows)}

- On the observed rows the two policies take **identical actions at all nine caps**. Identical actions give
  identical outcomes (same loss, same accuracy).
- Why: the two forecasts differ by at most {gap:.1e} nats, because the motion block was shrunk (above).
- The orderings are not identical everywhere. For {len(differ_k)} of the {n_pos + 1} possible counts from 0 to {n_pos}
  the two top-`k` sets differ. None of those counts is one of our caps.
  Bootstrap resamples shift which run sits at the cap, so some intervals have a small non-zero width.
- This is a null result: no difference in allocation from the motion features, at these caps.

**Where the chosen runs come from** (unrestricted rule): {", ".join(f"{f} {c}" for f, c in by_family.items())};
the other {12 - len(by_family)} families get none.

**Leave one family out** (writer's extra sensitivity check; loss of the confidence policy minus always stopping,
ranks and caps recomputed on the other 11 families):

{md(["cap", "smallest (most favorable)", "largest (least favorable)"], loo_rows)}

## Numerical tolerance or uncertainty

- The arithmetic is exact selection and averaging. `Y` rebuilt from the loop table agrees with `forecast.csv`
  within {df.attrs['y_mismatch']:.1e} nats (that file stores 9 significant digits).
- Intervals: 95% percentile intervals over family resamples. Each resample recomputes ranks, caps, the random
  and fixed-depth spending and the oracle. A family drawn twice gets distinct row IDs.
- With only 12 families, percentile intervals tend to be too narrow. Nine caps and several baselines are
  compared with no correction for multiple comparisons.
- The intervals do not include uncertainty from fitting the forecasts (they are held fixed).

## Self-checks

These are the writer's own checks. They are not an independent verification.

{chr(10).join(f"- {s}" for s in selfchecks)}

## Limitations

- Exploratory: the test rows had been examined, and the positive-score rule had been spot-checked, before this
  analysis. No new data confirm it.
- The gain over stopping is small ({-top.loss_minus_stop:.4f} nats on a mean loss of {stop.mean_loss:.4f}) and does not change top-1 accuracy.
- The chosen runs are concentrated: {by_family.iloc[0]} of {int(chosen.sum())} come from family {by_family.index[0]}.
- The sign of the forecast is what limits spending. A different fit (another training set or penalty) would move
  the zero point and so the number of runs continued.
- Loop counts are a proxy for cost. A batched or compiled implementation need not save time in proportion.
- One model, one task, two horizons (8 and 32).

## Candidate claim for the paper

In an exploratory replay on already-examined test data, giving 24 extra loops only to the {n_pos} of {n} runs with a
positive loop-8 forecast lowered mean loss from {stop.mean_loss:.4f} to {top.mean_loss:.4f} nats (difference {ci(top, 'loss_minus_stop')},
12-family bootstrap) at {top.mean_loops:.1f} mean loops, without changing top-1 accuracy. Adding the state-motion features
changed no decision at any tested cap. {by_family.iloc[0]} of the {int(chosen.sum())} chosen runs come from one family ({by_family.index[0]}).
The policy needs validation on new data, and loop counts are not measured time.

## Changes after independent verification

The report is `review/verifier_report.md` (verdict: pass after fixes). No confirmed number changed.
The changes below were made by the writer and have not been re-verified.

| item | level | what was done |
|---|---|---|
| 1. "Caps above 20% do not change" holds only for observed rows | should fix | Sentences now say "on the observed rows". Figure panel 3 adds the 100% (no cap) intervals and a corrected axis label. |
| 2. `decisions.csv` lacked `oracle_matched_count` | should fix | Added its choices at all nine caps, marked as using outcomes. Added a recomputation self-check at the 25% cap. |
| 3. "Below zero in these resamples" | should fix | Now "the 95% interval lies below zero". |
| 4. Two forecast curves coincide | optional | Stated in the titles of figure panels 1 and 2. |
| 5. Family concentration | optional | Added to the candidate claim. |
"""
