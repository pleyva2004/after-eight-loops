"""P1A: where does feedback change the limit of x_{t+1} = tanh(w x_t)?

One command regenerates branches.csv, p1_check.csv, figure.pdf and summary.md:

    ./run.sh python src/extensions/P1A/run.py

Numpy, pandas, scipy and matplotlib only; double precision; no randomness.
"""

from __future__ import annotations

import platform
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
from matplotlib.backends.backend_pdf import PdfPages
from scipy.optimize import brentq

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "outputs" / "extensions" / "P1A"
P1_FILES = {
    "P1 core": ROOT / "outputs" / "P1" / "trajectories.csv",
    "P1 control w=-0.5": ROOT / "data" / "control_w_neg_half" / "trajectories.csv",
}

# Numerical rule, fixed before any result was looked at.
MAX_UPDATES = 20_000
TAIL = 32  # consecutive two-step differences that must all be small
TOL_RES = 1e-12  # on |x_t - x_{t-2}|
TOL_ERR = 1e-8  # on the distance to the predicted limit, both parities
STARTS = (-0.01, 0.0, 0.01)
P1_LIMIT = 1e-10


def positive_root(weight: float) -> float:
    """Positive solution of tanh(W a) = a for W > 1, bracketed away from 0."""
    g = lambda a: np.tanh(weight * a) - a
    lo, hi = 0.5, 1.0
    while g(lo) <= 0:  # g > 0 between 0 and the root
        lo /= 2
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if mid in (lo, hi):
            break
        lo, hi = (mid, hi) if g(mid) > 0 else (lo, mid)
    return lo if abs(g(lo)) <= abs(g(hi)) else hi


def predict(w: float, x0: float, a: float) -> tuple[str, float, float, float, str, str]:
    """Type, limit on even steps, limit on odd steps, multiplier, its kind, note."""
    if x0 == 0.0:
        note = "exact zero start; origin unstable" if abs(w) > 1 else "exact zero start"
        return "fixed_zero", 0.0, 0.0, w, "one_step", note
    if abs(w) <= 1:
        note = "threshold: slope test inconclusive, decay is algebraic" if abs(w) == 1 else ""
        return "fixed_zero", 0.0, 0.0, w, "one_step", note
    s = np.sign(x0)
    mu = abs(w) * (1 - a * a)
    if w > 1:
        kind = "fixed_positive" if s > 0 else "fixed_negative"
        return kind, s * a, s * a, mu, "one_step", ""
    return "two_cycle", s * a, -s * a, mu * mu, "two_step", "even/odd values are phases of one cycle"


def iterate(w: np.ndarray, x0: np.ndarray) -> dict[str, np.ndarray]:
    """Run all starts together; freeze each run when the tail rule is first met."""
    n = w.size
    prev2 = x0.copy()
    prev1 = np.tanh(w * x0)
    count = np.zeros(n, dtype=int)
    done = np.zeros(n, dtype=bool)
    out = {k: np.zeros(n) for k in ("final_even", "final_odd", "res1", "res2")}
    out["steps"] = np.zeros(n, dtype=int)
    hist = np.zeros((TAIL + 2, n))
    hist[0], hist[1] = prev2, prev1
    for t in range(2, MAX_UPDATES + 1):
        x = np.tanh(w * prev1)
        hist[t % (TAIL + 2)] = x
        count = np.where(np.abs(x - prev2) <= TOL_RES, count + 1, 0)
        stop = ~done & ((count >= TAIL) | (t == MAX_UPDATES))
        if stop.any():
            idx = np.flatnonzero(stop)
            tail = hist[np.ix_([(t - TAIL - 1 + j) % (TAIL + 2) for j in range(TAIL + 2)], idx)]
            out["res1"][idx] = np.abs(np.diff(tail, axis=0))[-TAIL:].max(axis=0)
            out["res2"][idx] = np.abs(tail[2:] - tail[:-2]).max(axis=0)
            even, odd = (x, prev1) if t % 2 == 0 else (prev1, x)
            out["final_even"][idx] = even[idx]
            out["final_odd"][idx] = odd[idx]
            out["steps"][idx] = t
            done |= stop
            if done.all():
                break
        prev2, prev1 = prev1, x
    return out


def sweep() -> pd.DataFrame:
    rows = []
    for k in range(-500, 501):
        w = k / 100
        a = positive_root(abs(w)) if abs(w) > 1 else 0.0
        for x0 in STARTS:
            kind, even, odd, mult, mkind, note = predict(w, x0, a)
            rows.append(
                dict(k=k, w=w, x0=x0, start_class="exact_zero" if x0 == 0 else "nonzero",
                     predicted_type=kind, branch_a=a, limit_even=even, limit_odd=odd,
                     multiplier=mult, multiplier_kind=mkind, note=note)
            )
    df = pd.DataFrame(rows)
    res = iterate(df["w"].to_numpy(), df["x0"].to_numpy())
    for key, val in res.items():
        df[key] = val
    df["error_to_limit"] = np.maximum(
        np.abs(df.final_even - df.limit_even), np.abs(df.final_odd - df.limit_odd))
    df["resolved"] = (df.res2 <= TOL_RES) & (df.error_to_limit <= TOL_ERR)
    # Successive states closer than the distance tolerance are not two separate phases.
    observed = np.where(df.res1 <= TOL_ERR, "fixed", "two_cycle")
    df["observed_type"] = np.where(df.res2 <= TOL_RES, observed, "unresolved")
    cols = ["k", "w", "x0", "start_class", "predicted_type", "branch_a", "limit_even",
            "limit_odd", "multiplier", "multiplier_kind", "observed_type", "final_even",
            "final_odd", "steps", "res1", "res2", "error_to_limit", "resolved", "note"]
    return df[cols]


def p1_check() -> pd.DataFrame:
    rows = []
    for source, path in P1_FILES.items():
        data = pd.read_csv(path, dtype=str).astype(float)  # exact decimal-to-double parsing
        for (w, x0), g in data.groupby(["w", "x0"], sort=True):
            g = g.sort_values("t")
            t = g["t"].to_numpy()
            assert np.array_equal(t, np.arange(51)), f"{source}: expected t = 0..50"
            x = np.empty(51)
            x[0] = x0
            for i in range(50):
                x[i + 1] = np.tanh(w * x[i])
            diff = np.abs(x - g["x"].to_numpy())
            rows.append(dict(source=source, w=w, x0=x0, states=51,
                             start_in_sweep=bool(x0 in STARTS),
                             max_abs_diff=diff.max(), t_of_max=int(diff.argmax()),
                             within_1e_10=bool(diff.max() <= P1_LIMIT)))
    return pd.DataFrame(rows)


def self_checks(df: pd.DataFrame) -> dict[str, float]:
    c: dict[str, float] = {}
    weights = np.array([k / 100 for k in range(101, 501)])
    a = np.array([positive_root(w) for w in weights])
    c["root_residual"] = np.abs(np.tanh(weights * a) - a).max()
    # Two routes that do not use the bisection: the inverse formula w = atanh(a)/a and Brent.
    c["inverse_formula"] = np.abs(np.arctanh(a) / a - weights).max()
    brent = np.array([brentq(lambda z: np.tanh(w * z) - z, 1e-3, 1.0, xtol=1e-15) for w in weights])
    c["brent"] = np.abs(brent - a).max()
    c["min_root"] = a.min()
    c["max_branch_slope"] = (weights * (1 - a * a)).max()

    # x_t(-w) = (-1)^t x_t(w) for all weights and starts, over 200 updates.
    w = np.array([k / 100 for k in range(1, 501) for _ in STARTS])
    xp = np.array([x0 for _ in range(500) for x0 in STARTS])
    xm = xp.copy()
    worst = 0.0
    for t in range(1, 201):
        xp = np.tanh(w * xp)
        xm = np.tanh(-w * xm)
        worst = max(worst, np.abs(xm - (-1) ** t * xp).max())
    c["orbit_symmetry"] = worst

    pos = df[df.k > 0].set_index(["k", "x0"]).sort_index()
    neg = df[df.k < 0].assign(k=lambda d: -d.k).set_index(["k", "x0"]).sort_index()
    c["table_even_symmetry"] = np.abs(pos.final_even - neg.final_even).max()
    c["table_odd_symmetry"] = np.abs(pos.final_odd + neg.final_odd).max()

    a15 = positive_root(1.5)
    F = lambda x: np.tanh(-1.5 * x)
    h = 1e-6
    c["a15"] = a15
    c["slope15"] = 1.5 * (1 - a15**2)
    c["mult15"] = c["slope15"] ** 2
    c["mult15_fd"] = (F(F(a15 + h)) - F(F(a15 - h))) / (2 * h)

    x = np.zeros(1001)
    ws = np.arange(-500, 501) / 100
    for _ in range(1000):
        x = np.tanh(ws * x)
    c["zero_start_max"] = np.abs(x).max()
    return c


def branch_curves() -> tuple[np.ndarray, np.ndarray]:
    w = 1 + np.concatenate([[0.0], np.logspace(-6, np.log10(4.0), 600)])
    a = np.array([0.0] + [positive_root(v) for v in w[1:]])
    return w, a


BLUE, ORANGE, RED = "#1f5fa8", "#d9701a", "#c0182b"


def draw_branches(ax: plt.Axes) -> None:
    w, a = branch_curves()
    ax.plot([-1, 1], [0, 0], color="black", lw=2, label="x = 0, stable")
    ax.plot([-5, -1], [0, 0], color="black", lw=1.6, ls="--", label="x = 0, unstable")
    ax.plot([1, 5], [0, 0], color="black", lw=1.6, ls="--")
    ax.plot(w, a, color=BLUE, lw=1.6, label="two separate equilibria ±a (w > 1), stable")
    ax.plot(w, -a, color=BLUE, lw=1.6)
    ax.plot(-w, a, color=ORANGE, lw=1.6, label="two phases ±a of one 2-cycle (w < −1), stable")
    ax.plot(-w, -a, color=ORANGE, lw=1.6)
    for v in (-1, 1):
        ax.axvline(v, color="grey", lw=1, ls=":", label="thresholds w = ±1" if v == -1 else None)


def draw_endpoints(ax: plt.Axes, df: pd.DataFrame, size: float, labels: bool) -> None:
    lab = lambda s: s if labels else None
    ok = df[df.resolved & (df.x0 != 0)]
    rest = ok[ok.w >= -1]
    cyc = ok[(ok.w < -1) & (ok.x0 > 0)]  # the mirror start only swaps the phases
    ax.plot(rest.w, rest.final_even, "o", ms=size, mfc="none", color=BLUE, ls="none",
            label=lab("endpoints, one resting value (starts ±0.01)"))
    ax.plot(cyc.w, cyc.final_even, "^", ms=size, color=ORANGE, ls="none",
            label=lab("2-cycle from start +0.01, state at even t"))
    ax.plot(cyc.w, cyc.final_odd, "v", ms=size, mfc="none", color=ORANGE, ls="none",
            label=lab("2-cycle from start +0.01, state at odd t"))
    zero = df[df.x0 == 0]
    ax.plot(zero.w, zero.final_even, "+", ms=size + 1.5, color="black", ls="none",
            label=lab("endpoints, start exactly 0"))
    bad = df[~df.resolved]
    ax.plot(np.r_[bad.w, bad.w], np.r_[bad.final_even, bad.final_odd], "x", ms=8, mew=1.8,
            color=RED, ls="none", label=lab("unresolved at 20,000 updates"))


def figure(df: pd.DataFrame, path: Path) -> None:
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 9.5, "legend.fontsize": 8})
    xlabel = "feedback weight w (dimensionless)"
    ylabel = "state x (dimensionless)"
    with PdfPages(path, metadata={"CreationDate": None}) as pdf:
        fig = plt.figure(figsize=(8.5, 11))
        gs = fig.add_gridspec(3, 2, height_ratios=[1.35, 1.1, 0.8], hspace=0.42, wspace=0.28,
                              left=0.09, right=0.97, top=0.955, bottom=0.14)
        top = fig.add_subplot(gs[0, :])
        draw_branches(top)
        draw_endpoints(top, df[(df.k % 20 == 0) | ~df.resolved], 3.6, True)
        top.set(title="A. Limit sets of x → tanh(wx); points: every 20th grid weight",
                xlabel=xlabel, ylabel=ylabel, xlim=(-5.1, 5.1), ylim=(-1.15, 1.15))
        handles, labels = top.get_legend_handles_labels()

        for col, (lo, hi, title) in enumerate([
                (-1.15, -0.85, "B. Near w = −1: 0 loses stability,\na stable 2-cycle appears"),
                (0.85, 1.15, "C. Near w = +1: 0 loses stability,\nstable equilibria ±a appear")]):
            ax = fig.add_subplot(gs[1, col])
            draw_branches(ax)
            draw_endpoints(ax, df[(df.w >= lo - 1e-9) & (df.w <= hi + 1e-9)], 3.6, False)
            ax.set(title=title, xlabel=xlabel, ylabel=ylabel, xlim=(lo, hi), ylim=(-0.66, 0.66))

        for col, (w, title) in enumerate([
                (-1.5, "D. w = −1.5: one orbit keeps alternating"),
                (1.5, "E. w = +1.5: each start rests at its own value")]):
            ax = fig.add_subplot(gs[2, col])
            for x0, color, marker in [(0.01, BLUE, "o"), (-0.01, RED, "s")]:
                if w < 0 and x0 < 0:
                    continue  # the mirror orbit is the same cycle, half a period later
                x = [x0]
                for _ in range(30):
                    x.append(np.tanh(w * x[-1]))
                ax.plot(range(31), x, marker=marker, ms=3, lw=0.9,
                        color=ORANGE if w < 0 else color, label=f"start {x0:+}")
            ax.set(title=title, xlabel="step t (updates)", ylabel=ylabel, ylim=(-1.1, 1.1))
            ax.legend(loc="upper left")
        fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False)
        pdf.savefig(fig)
        plt.close(fig)

        fig, axes = plt.subplots(2, 1, figsize=(8.5, 8))
        t = np.unique(np.round(np.logspace(0, np.log10(MAX_UPDATES), 500)).astype(int))
        for ax, sign in zip(axes, (1, -1)):
            for mag, color, ls in [(0.99, "grey", "-."), (1.0, RED, "-"), (1.01, BLUE, "-")]:
                x, vals = 0.01, []
                for i in range(1, MAX_UPDATES + 1):
                    x = np.tanh(sign * mag * x)
                    vals.append(abs(x))
                vals = np.array(vals)[t - 1]
                ax.loglog(t, np.where(vals > 1e-14, vals, np.nan), color=color, ls=ls,
                          label=f"w = {sign * mag:+.2f}")
            ax.loglog(t, (1e4 + 2 * t / 3) ** -0.5, color="black", ls=":", lw=2,
                      label="derived for |w| = 1: (x₀⁻² + 2t/3)^(−1/2)")
            ax.set(title=("F. " if sign > 0 else "G. ") + f"Distance from 0 near w = {sign:+d}, start 0.01",
                   xlabel="step t (updates, log scale)", ylabel="|x_t| (dimensionless, log scale)",
                   ylim=(1e-13, 1))
            ax.legend(loc="lower left")
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)


def md_table(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return "\n".join(lines + ["| " + " | ".join(r) + " |" for r in rows])


def summary(df: pd.DataFrame, p1: pd.DataFrame, c: dict[str, float], run_id: str) -> str:
    nz = df[df.x0 != 0]
    zero = df[df.x0 == 0]
    bad = df[~df.resolved]

    regions = [("w < -1", df.w < -1), ("w = -1", df.k == -100), ("-1 < w < 1", df.w.abs() < 1),
               ("w = +1", df.k == 100), ("w > 1", df.w > 1)]
    reg_rows = []
    for name, mask in regions:
        g = df[mask & (df.x0 != 0)]
        reg_rows.append([name, str(len(g)), str(int(g.resolved.sum())), str(int((~g.resolved).sum())),
                         str(int(g.steps.max())),
                         f"{g[g.resolved].error_to_limit.max():.1e}" if g.resolved.any() else "none"])

    near_rows = []
    for k in (-101, -99, 99, 101, -110, 110):
        r = df[(df.k == k) & (df.x0 == 0.01)].iloc[0]
        near_rows.append([f"{r.w:+.2f}", r.predicted_type, f"{r.branch_a:.10f}", f"{r.multiplier:.6f}",
                          str(r.steps), f"{r.error_to_limit:.1e}"])

    bad_rows = []
    for r in bad.itertuples():
        derived = (1e4 + 2 * MAX_UPDATES / 3) ** -0.5
        bad_rows.append([f"{r.w:+.0f}", f"{r.x0:+}", f"{r.final_even:+.10f}", f"{r.final_odd:+.10f}",
                         f"{r.res1:.2e}", f"{r.res2:.2e}", f"{abs(abs(r.final_even) - derived):.1e}"])

    p1_rows = [[r.source, f"{r.w:+}", f"{r.x0:+.3g}", "yes" if r.start_in_sweep else "no",
                f"{r.max_abs_diff:.2e}"] for r in p1.itertuples()]

    late = df[(df.k == 100) & (df.x0 == 0.01)].iloc[0]
    late_ratio = late.final_even / np.sqrt(3 / (2 * late.steps))

    mism = int(((df.resolved) & (df.observed_type != np.where(
        df.predicted_type == "two_cycle", "two_cycle", "fixed"))).sum())

    return f"""# P1A: when does feedback change the limiting behavior?

Model: `x_(t+1) = F_w(x_t) = tanh(w x_t)`, one real number, no bias (no constant input). Everything here is about this map only.

## Question

For which feedback weights `w` does the long-run behavior change, and what does it change into?

Answer: at `w = +1` and at `w = -1`. At `w = 1`, 0 loses stability and two stable equilibria `+a` and `-a` appear (an **equilibrium** is a resting value, the same as a fixed point). At `w = -1`, 0 loses stability and a stable 2-cycle appears. In both cases 0 is still a fixed point.

## Derivation

Words used:
- A **fixed point** is a state with `x = F(x)`.
- A **2-cycle** is a pair `p != q` with `F(p) = q` and `F(q) = p`. Each value is one **phase** of the cycle.
- The **multiplier** is the factor by which a small distance from a fixed point or cycle is scaled per period.

All statements in this section are derived, not measured.

**Slope.** `F'(x) = w (1 - F(x)^2)`. At a fixed point `x*` this is `w (1 - x*^2)`. On a 2-cycle the two-step derivative is the product `F'(p) F'(q) = w^2 (1 - p^2)(1 - q^2)` (chain rule; `F(p) = q`, `F(q) = p`).

**Negative weights.** `tanh` is odd, so `F_(-w)(x) = -F_w(x)`. Hence `x_t(-w) = (-1)^t x_t(w)` from the same start, and `F_(-w)` applied twice equals `F_w` applied twice.

**Fixed points.**
- `-1 <= w <= 1`: for `x != 0`, `|tanh(wx)| < |wx| <= |x|` when `w != 0`, and `F = 0` when `w = 0`. So only `x = 0`.
- `w > 1`: put `g(x) = tanh(wx) - x`. `g(0) = 0`, `g'(0) = w - 1 > 0`, `g(1) < 0`, and `g` is strictly concave for `x > 0`. So there is exactly one positive root `a(w)`, and `-a` by oddness.
- `w < -1`: `F` is decreasing, so `x - F(x)` is increasing and 0 is the only fixed point.

**Stability.**
- `|w| < 1`: `|x_(t+1)| <= |w| |x_t|`, so every orbit goes to 0.
- `w > 1`: 0 has multiplier `w > 1` (unstable). At `a`, concavity gives slope `mu = w (1 - a^2) < (F(a) - F(0))/a = 1`, and `mu > 0`. So `+a` and `-a` are stable. `F` is increasing, so positive starts go monotonically to `+a` and negative starts to `-a`.
- `w < -1`: by the sign rule, `F(a) = -a` and `F(-a) = a`, where `a = a(|w|)`. So `{{a, -a}}` is one 2-cycle with two-step multiplier `mu^2 < 1` (stable). 0 has multiplier `w` (unstable). A positive start is near `+a` on even steps and `-a` on odd steps; a negative start has the opposite phase. These are two phases of one cycle, not two equilibria.

**The thresholds `w = +1` and `w = -1`.** The multiplier at 0 has size exactly 1, so the slope test says nothing. But `|tanh x| < |x|` for `x != 0`, so `|x_t|` decreases strictly. Its limit `L` satisfies `L = |tanh L|`, so `L = 0`. Both thresholds are therefore stable. The decay is slow: `coth^2 x = 1/x^2 + 2/3 + x^2/15 + ...`, so `1/x_(t+1)^2 ≈ 1/x_t^2 + 2/3` and `|x_t| ≈ (x_0^-2 + 2t/3)^(-1/2)`, about `sqrt(3/(2t))` for large `t`. The dropped `x^2` term only adds a logarithm: `1/x_t^2 = 2t/3 + (1/10) ln t + O(1)`, where `O(1)` is a bounded remainder that depends on the start. The value `sqrt(3/(2t))` is approached only once `2t/3` is much larger than `x_0^-2`: at `t = {MAX_UPDATES}` from 0.01 the computed state is still only `{late_ratio:.3f}` of it. This is algebraic decay (a power of `t`), not geometric (a fixed factor per step). From 0.01 to reach `1e-8` would take about `1.5e16` updates. No run of 20,000 updates can show this limit; the argument above does.

**Just past a threshold.** Expanding `tanh(|w| a) = a` for small `a` gives `a^2 ≈ 3(|w| - 1)/|w|^3`. So the new branches start at 0 and grow like a square root.

**Why no longer cycles.**
- If `F` is increasing (`w > 0`) and `x_1 > x_0`, then `x_2 > x_1`, and so on. If `x_1 < x_0`, the same argument with the inequalities reversed gives a decreasing orbit. If `x_1 = x_0`, the start is a fixed point. So the orbit is monotone and cannot return to an earlier value unless it is constant. Only period 1 is possible.
- If `F` is decreasing (`w < 0`), then `F` applied twice is increasing and by the same argument has only fixed points. So every periodic orbit of `F` has period 1 or 2.
- `w = 0` gives `x_1 = 0`.

## Reproduction command

```
./run.sh python src/extensions/P1A/run.py
```

## Inputs and scope

- Read only: `outputs/P1/trajectories.csv` and `data/control_w_neg_half/trajectories.csv`.
- Sweep: `w = k/100`, integer `k = -500..500` (1,001 weights, so -1, 0 and 1 are exact). Starts `-0.01`, `0`, `+0.01`, each run independently at each weight ({len(df)} runs). The zero start is marked `exact_zero` in the `start_class` column.
- Not covered: nonzero bias, other starts (except the P1 reproduction), noise, `|w| > 5`.

## Run ID and environment

- Run ID: `{run_id}`
- Python {platform.python_version()}, numpy {np.__version__}, pandas {pd.__version__}, scipy {scipy.__version__}, matplotlib {matplotlib.__version__}
- {platform.system()} {platform.machine()}, IEEE double precision, CPU only

## Measurements

These are numerical observations from `branches.csv`.

**Numerical rule (fixed in the code before the results).** Iterate up to {MAX_UPDATES:,} updates. A run stops at the first step where the last {TAIL} two-step differences `|x_t - x_(t-2)|` are all at most `{TOL_RES:g}`. It is `resolved` only if it met that and both the last even-step and odd-step states are within `{TOL_ERR:g}` of the predicted limit. A resolved run is read as a fixed point if the {TAIL} one-step differences are also at most `{TOL_ERR:g}` (the distance tolerance), otherwise as a 2-cycle. Columns `res1` and `res2` are the largest one-step and two-step differences in the tail.

One change was made after seeing results. The first version used `{TOL_RES:g}` for the fixed-point versus 2-cycle label. That mislabelled 86 runs with `-0.99 <= w <= -0.54`, which alternate in sign while shrinking to 0. Only the `observed_type` label rule changed; the stopping rule and `resolved` flag did not.

Nonzero starts (`±0.01`), by region:

{md_table(["region", "runs", "resolved", "unresolved", "most updates", "largest error (resolved)"], reg_rows)}

- Total: {len(df)} runs; {int(df.resolved.sum())} resolved; **{len(bad)} unresolved**, all at `w = ±1` with nonzero starts.
- Zero start: {len(zero)} runs, {int(zero.resolved.sum())} resolved, largest final size {zero[["final_even", "final_odd"]].abs().to_numpy().max():.1g}. It stays at 0 for every `w`, including where 0 is unstable. So it does not show where nearby states go.
- Resolved runs whose observed type (fixed or 2-cycle) differs from the prediction: {mism}.

The unresolved runs (they are still far from 0, as derived):

{md_table(["w", "x0", "x at t = 20000", "x at t = 19999", "res1", "res2", "distance from derived decay formula"], bad_rows)}

At `w = -1` these two residuals could be misread as a small 2-cycle: the sign alternates. The size is still shrinking, and the derivation shows the limit is the single value 0.

Close to the thresholds (start `+0.01`):

{md_table(["w", "predicted", "a(|w|)", "multiplier", "updates used", "error"], near_rows)}

Multiplier: one-step for fixed points, two-step for 2-cycles. For `-0.99` and `0.99` it is the slope at 0.

Reproduction of P1 through `t = 50`:

{md_table(["source", "w", "x0", "start in sweep", "largest difference"], p1_rows)}

Largest overall: `{p1.max_abs_diff.max():.2e}`. {"All are below `1e-10`; nothing needed investigation." if p1.within_1e_10.all() else "**Some exceed `1e-10`; see p1_check.csv.**"}

## Numerical tolerance or uncertainty

- Stopping and agreement tolerances are `{TOL_RES:g}` and `{TOL_ERR:g}`, as above.
- The roots `a(w)` come from bisection to adjacent doubles; largest residual on the 400 grid weights `1.01..5`: `{c["root_residual"]:.1e}`.
- No statistical uncertainty: the map is deterministic. Different `tanh` libraries can change the last bits.

## Self-checks

These are the writer's own checks. They are not independent verification.

| check | result |
|---|---|
| P1 reproduction, {len(p1)} runs of 51 states, largest difference | {p1.max_abs_diff.max():.2e} |
| Root residual `|tanh(wa) - a|` | {c["root_residual"]:.1e} |
| Inverse formula `atanh(a)/a` returns `w` (largest error) | {c["inverse_formula"]:.1e} |
| Bisection against scipy Brent | {c["brent"]:.1e} |
| Smallest positive root on the grid (separate from 0) | {c["min_root"]:.10f} |
| Largest slope on the nonzero branch (must be below 1) | {c["max_branch_slope"]:.6f} |
| `x_t(-w) = (-1)^t x_t(w)`, all weights and starts, 200 updates | {c["orbit_symmetry"]:.1e} |
| Final even states at `+w` and `-w` | {c["table_even_symmetry"]:.1e} |
| Final odd states, sign reversed | {c["table_odd_symmetry"]:.1e} |
| `a` at `|w| = 1.5` (P1: 0.8585596366) | {c["a15"]:.10f} |
| Slope there (P1: 0.3943130255) | {c["slope15"]:.10f} |
| Two-step multiplier at `w = -1.5` (P1: 0.1554827621) | {c["mult15"]:.10f} |
| The same by finite difference of `F(F(x))` | {c["mult15_fd"]:.10f} |
| Zero start after 1,000 updates, all weights, largest size | {c["zero_start_max"]:.1g} |

The symmetry between the final states is not forced by the stopping code: each weight is iterated separately.

## Limitations

- One state variable, zero bias, fixed weight, no input or noise.
- Three starts per weight. "Every start" statements rest on the derivation, not on the sweep.
- Very close to `|w| = 1` but not on it (closer than the 0.01 grid), convergence is geometric with a factor near 1 and 20,000 updates may not be enough.
- The limits at exactly `w = ±1` are established by analysis only.
- Figure panel A shows endpoints for every 20th weight to keep points readable; all weights are in `branches.csv`.
- A nonzero bias would break the odd symmetry. These results do not cover it.

## One class-ready interpretation

Think of `w` as how strongly the output is fed back. If `|w| <= 1`, feedback can only shrink the state, so it forgets its start and goes to 0. If `w > 1`, feedback reinforces the current sign: from a nonzero start the state picks a side and stays there, approaching `+a` or `-a`, so the sign of the start is remembered. If `w < -1`, feedback reverses the sign each step: from a nonzero start the state flips forever, approaching an alternation between `+a` and `-a`, and the start only decides which value comes first. A start of exactly 0 stays at 0 for every `w`. The same size `a` appears on both sides, but `w > 1` gives two different resting places and `w < -1` gives one rhythm.

## Candidate claim for the paper

For the scalar map `x -> tanh(wx)`, analysis shows two changes of long-run behavior: at `w = 1`, 0 loses stability and two stable equilibria `+a` and `-a` appear, and at `w = -1`, 0 loses stability and a stable 2-cycle appears, with no longer cycles for any `w`. Iteration on 1,001 weights agrees wherever it converged; the {len(bad)} nonzero-start runs at exactly `w = ±1` did not converge in 20,000 updates and are settled by analysis. This is a statement about the scalar map only.

## Changes after independent verification

Report: `outputs/extensions/P1A/review/verifier_report.md` (verdict: pass after fixes). All five items were applied in `run.py`. No computation behind `branches.csv` or `p1_check.csv` was changed.

1. SHOULD FIX, wording "0 splits": the "Question", the "Candidate claim" and the titles of figure panels B and C now say that 0 loses stability and that stable equilibria `±a`, or a stable 2-cycle, appear.
2. SHOULD FIX, "Class-ready interpretation": added "from a nonzero start", "approaching", and that a zero start stays at 0.
3. OPTIONAL, "Why no longer cycles": added the cases `x_1 < x_0` and `x_1 = x_0`.
4. OPTIONAL, decay rate: added the logarithm term and the ratio to `sqrt(3/(2t))` at `t = {MAX_UPDATES}`.
5. OPTIONAL, overlapping triangles: figure panels A and B now plot the 2-cycle endpoints from start +0.01 only. The start -0.01 visits the same two values with the phases swapped. `branches.csv` keeps both starts.
"""


def main() -> None:
    run_id = "P1A-" + time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    OUT.mkdir(parents=True, exist_ok=True)
    df = sweep()
    p1 = p1_check()
    c = self_checks(df)
    df.to_csv(OUT / "branches.csv", index=False, float_format="%.17g")
    p1.to_csv(OUT / "p1_check.csv", index=False, float_format="%.17g")
    figure(df, OUT / "figure.pdf")
    (OUT / "summary.md").write_text(summary(df, p1, c, run_id))
    print(f"run_id {run_id}")
    print(f"runs {len(df)}, unresolved {(~df.resolved).sum()}")
    print(df[~df.resolved][["w", "x0", "final_even", "final_odd", "res1", "res2"]].to_string(index=False))
    print(f"P1 max discrepancy {p1.max_abs_diff.max():.3e} over {len(p1)} runs")
    for key, val in c.items():
        print(f"{key}: {val:.12g}")


if __name__ == "__main__":
    main()
