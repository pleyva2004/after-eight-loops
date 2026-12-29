"""P2A: temporary growth of the nonnormal map h_{t+1} = tanh(W h_t) near the origin.

Writes comparison.csv, figure.pdf and summary.md into outputs/extensions/P2A/.
"""
import datetime
import platform
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "outputs" / "extensions" / "P2A"

LAM, OFF = 0.7, 2.0
W = np.array([[LAM, OFF], [0.0, LAM]])
NEAR = [(0.01, 0.0), (-0.01, 0.0), (0.0, 0.01), (0.0, -0.01)]
LARGE = [(0.0, 0.225), (0.9, 0.9)]
FOCUS, CONTROL = (0.0, 0.01), (0.01, 0.0)


def closed_x(t, x0, y0):
    return LAM**t * x0 + OFF * t * LAM ** (t - 1.0) * y0


def gain(t):
    """Largest ||W^t v|| over unit v (derived in summary.md)."""
    return LAM ** (t - 1.0) * (t + np.sqrt(t**2 + LAM**2))


def linear_table(traj: pd.DataFrame, start_id: str) -> pd.DataFrame:
    traj = traj.sort_values("t")
    t = traj["t"].to_numpy()
    x0, y0 = float(traj["h1_0"].iloc[0]), float(traj["h2_0"].iloc[0])
    h0 = np.array([x0, y0])
    assert np.array_equal(t, np.arange(t.size))
    assert np.array_equal(traj[["h1", "h2"]].to_numpy()[0], h0)

    power = np.array([np.linalg.matrix_power(W, int(n)) @ h0 for n in t])
    rec = np.empty(t.size)
    rec[0], rec[1] = x0, LAM * x0 + OFF * y0
    for n in range(t.size - 2):
        rec[n + 2] = 2 * LAM * rec[n + 1] - LAM**2 * rec[n]

    x_nl, y_nl = traj["h1"].to_numpy(), traj["h2"].to_numpy()
    y_lin = LAM**t * y0
    x_cl = closed_x(t, x0, y0)
    return pd.DataFrame(
        {
            "start_id": start_id,
            "t": t,
            "h1_0": x0,
            "h2_0": y0,
            "x_matrix_power": power[:, 0],
            "x_recurrence": rec,
            "x_closed_form": x_cl,
            "x_nonlinear": x_nl,
            "y_linear": y_lin,
            "y_nonlinear": y_nl,
            "norm_linear": np.hypot(x_cl, y_lin),
            "norm_nonlinear": np.hypot(x_nl, y_nl),
            "abs_error_x": np.abs(x_cl - x_nl),
            "abs_error_state": np.hypot(x_cl - x_nl, y_lin - y_nl),
        }
    )


def by_hand_nonlinear(x0, y0, steps):
    x, y = x0, y0
    out = [x]
    for _ in range(steps):
        x, y = float(np.tanh(LAM * x + OFF * y)), float(np.tanh(LAM * y))
        out.append(x)
    return out


def fmt_start(s):
    return f"({s[0]:g}, {s[1]:g})"


def md_table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(lines)


def make_figure(tables):
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "legend.fontsize": 8})
    fig, ax = plt.subplots(3, 2, figsize=(8.0, 10.0), constrained_layout=True)
    n = 15
    tt = np.arange(n + 1)

    for a, starts, title in (
        (ax[0, 0], [(0.0, 0.01), (0.0, -0.01)], r"(a) starts $(0,\pm0.01)$: grows, then decays"),
        (ax[0, 1], [(0.01, 0.0), (-0.01, 0.0)], r"(b) control $(\pm0.01,0)$: only decays"),
    ):
        for k, s in enumerate(starts):
            d = tables[s].iloc[: n + 1]
            lab = (lambda name: name if k == 0 else None)
            a.plot(d.t, d.x_closed_form, "-", color="C0", lw=1, label=lab("closed form"))
            a.plot(d.t, d.x_matrix_power, "o", mfc="none", color="C1", ms=7, label=lab("matrix power"))
            a.plot(d.t, d.x_recurrence, "+", color="C2", ms=7, label=lab("recurrence"))
            a.plot(d.t, d.x_nonlinear, ".", color="k", ms=4, label=lab("saved tanh run"))
        a.set_title(title)
        a.set_ylim(-0.034, 0.042)
        a.set_ylabel("first component $x_t$ (dimensionless)")
    d = tables[FOCUS]
    peak = int(np.argmax(d.x_closed_form))
    ax[0, 0].annotate(
        f"peak t = {peak}, x = {d.x_closed_form[peak]:.4f}",
        xy=(peak, d.x_closed_form[peak]),
        xytext=(5.0, 0.0245),
        arrowprops={"arrowstyle": "->"},
    )
    ax[0, 0].legend(loc="lower right")
    ax[0, 1].annotate("peak of |x| at t = 0", xy=(0, 0.01), xytext=(3, 0.018), arrowprops={"arrowstyle": "->"})

    a = ax[1, 0]
    a.plot(tt, gain(tt.astype(float)), "s-", ms=3, label=r"$\|W^t\|$: worst direction at each $t$")
    for s, style in ((FOCUS, "o--"), (CONTROL, "^-")):
        d = tables[s].iloc[: n + 1]
        a.plot(d.t, d.norm_linear / d.norm_linear.iloc[0], style, ms=3, label=f"linear norm ratio, {fmt_start(s)}")
    a.plot(tt, LAM**tt, ":", color="k", lw=2, zorder=4, label="off-diagonal 2 set to 0 (lies on control)")
    a.axhline(1, color="gray", lw=0.6)
    a.text(
        0.98, 0.47,
        "The entry 2 feeds $y$ into $x$,\n"
        r"adding $2t\,0.7^{t-1}y_0$ to $x_t$." "\n"
        "With 0 instead of 2, $x$ only\n"
        r"decays: $x_t=0.7^t x_0$.",
        transform=a.transAxes, ha="right", va="center", fontsize=8,
    )
    a.set_ylim(0, 4.3)
    a.set_title("(c) growth factor of the state (linear map)")
    a.set_ylabel(r"$\|h_t\| / \|h_0\|$ (ratio)")
    a.legend(loc="upper right")

    a = ax[1, 1]
    for s, style in ((FOCUS, "o-"), (CONTROL, "^-"), ((0.0, 0.225), "s-"), ((0.9, 0.9), "d-")):
        d = tables[s].iloc[: 31]
        d = d[d.abs_error_state > 0]
        a.semilogy(d.t, d.abs_error_state, style, ms=3, label=f"start {fmt_start(s)}")
        m = d.abs_error_state.idxmax()
        a.semilogy(d.t[m], d.abs_error_state[m], "*", color="k", ms=9)
    a.set_ylim(1e-12, 1e4)
    a.set_title("(d) linear vs tanh state error (star = largest)")
    a.set_ylabel("absolute error (dimensionless)")
    a.legend(loc="upper right", ncol=2)

    for a, s, title in (
        (ax[2, 0], (0.0, 0.225), "(e) larger start (0, 0.225)"),
        (ax[2, 1], (0.9, 0.9), "(f) grid corner (0.9, 0.9): linearization fails"),
    ):
        d = tables[s].iloc[: n + 1]
        a.plot(d.t, d.x_closed_form, "o-", ms=3, label="linear closed form")
        a.plot(d.t, d.x_nonlinear, "k.-", label="saved tanh run")
        a.axhline(1, color="gray", ls="--", lw=0.8, label="tanh bound $x=1$")
        a.set_title(title)
        a.set_ylabel("first component $x_t$ (dimensionless)")
        a.legend(loc="upper right")

    for a in ax.flat:
        a.set_xlabel("step $t$ (iterations)")
        a.grid(alpha=0.3)
    fig.savefig(OUT / "figure.pdf", metadata={"CreationDate": None})
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    run_id = "P2A-" + datetime.datetime.now().strftime("%Y%m%dT%H%M%S")

    dyn = pd.read_csv(ROOT / "outputs" / "P2" / "dynamics.csv")
    dyn = dyn[dyn.matrix == "nonnormal"]
    all_tables = {}
    for sid, g in dyn.groupby("start_id", sort=False):
        key = (float(g.h1_0.iloc[0]), float(g.h2_0.iloc[0]))
        # A coordinate pair can be saved twice (near-zero set and grid); they must be distinct here.
        assert key not in all_tables or np.array_equal(all_tables[key].x_nonlinear, g.sort_values("t").h1)
        all_tables[key] = linear_table(g, sid)

    def find(s):
        hits = [k for k in all_tables if np.allclose(k, s, rtol=0, atol=1e-12)]
        assert len(hits) == 1, (s, hits)
        return all_tables[hits[0]]

    tables = {s: find(s) for s in NEAR + LARGE}
    comp = pd.concat(tables.values(), ignore_index=True)
    comp.to_csv(OUT / "comparison.csv", index=False, float_format="%.17g")

    # ---- agreement of the three linear calculations
    agree = []
    for s, d in tables.items():
        three = d[["x_matrix_power", "x_recurrence", "x_closed_form"]].to_numpy()
        spread = three.max(axis=1) - three.min(axis=1)
        scale = np.abs(d.x_closed_form.to_numpy())
        rel = np.divide(spread, scale, out=np.zeros_like(spread), where=scale > 0)
        agree.append((fmt_start(s), f"{spread.max():.2e}", f"{rel.max():.2e}"))
        assert rel.max() < 1e-9

    # ---- initial conditions
    for s, d in tables.items():
        x1 = LAM * s[0] + OFF * s[1]
        for col in ("x_matrix_power", "x_recurrence", "x_closed_form"):
            assert abs(d[col][0] - s[0]) < 1e-15 and abs(d[col][1] - x1) < 1e-15

    # ---- spectrum table
    spec = pd.read_csv(ROOT / "outputs" / "P2" / "spectra.csv")
    spec = spec[spec.matrix == "nonnormal"].sort_values("n")
    eig = spec[["eig1_real", "eig2_real"]].iloc[0].to_numpy()
    eig_err = max(np.max(np.abs(eig - LAM)), float(spec[["eig1_imag", "eig2_imag"]].abs().to_numpy().max()))
    norm_err = float(np.max(np.abs(spec.norm_Wn.to_numpy() - gain(spec.n.to_numpy().astype(float)))))
    rank = int(np.linalg.matrix_rank(W - LAM * np.eye(2)))
    assert eig_err < 1e-12 and norm_err < 1e-10 and rank == 1

    f = tables[FOCUS]
    third = float(f.x_closed_form[3])
    assert abs(third - 0.0294) < 1e-15
    hand = by_hand_nonlinear(*FOCUS, 3)
    hand_err = float(np.max(np.abs(np.array(hand) - f.x_nonlinear.to_numpy()[:4])))

    c = tables[CONTROL]
    peak_x = int(np.argmax(f.x_closed_form))
    peak_x_nl = int(np.argmax(f.x_nonlinear))
    peak_norm = int(np.argmax(f.norm_linear))
    peak_norm_nl = int(np.argmax(f.norm_nonlinear))
    tgrid = np.arange(201).astype(float)
    peak_gain = int(np.argmax(gain(tgrid)))
    first_below = int(np.argmax((gain(tgrid) < 1) & (tgrid > 0)))
    _, _, vt = np.linalg.svd(np.linalg.matrix_power(W, peak_gain))
    worst = vt[0] * np.sign(vt[0][1])
    assert peak_x == 3 and int(np.argmax(np.abs(c.x_closed_form))) == 0

    errors = []
    for s, d in tables.items():
        ix, ih = int(d.abs_error_x.idxmax()), int(d.abs_error_state.idxmax())
        errors.append(
            (fmt_start(s), f"{d.abs_error_x[ix]:.4g}", ix, f"{d.abs_error_state[ih]:.4g}", ih,
             f"{d.abs_error_state[ih] / d.norm_nonlinear[ih]:.3g}")
        )
    worst_key = max(all_tables, key=lambda k: all_tables[k].abs_error_state.max())
    worst_tab = all_tables[worst_key]
    worst_t = int(worst_tab.abs_error_state.idxmax())

    # cubic scaling of the error: ratio of focus-start errors at t = 3 between sizes 0.01 and 0.001
    small = by_hand_nonlinear(0.0, 0.001, 3)[3]
    ratio = float(f.abs_error_x[3]) / abs(closed_x(3, 0.0, 0.001) - small)

    make_figure(tables)

    meas = md_table(
        ["t", "linear x_t", "tanh x_t (saved)", "|difference|", "linear norm ratio", "tanh norm ratio",
         "largest gain ‖W^t‖", "control linear x_t"],
        [
            (t, f"{f.x_closed_form[t]:.8f}", f"{f.x_nonlinear[t]:.8f}", f"{f.abs_error_x[t]:.3e}",
             f"{f.norm_linear[t] / f.norm_linear[0]:.6f}", f"{f.norm_nonlinear[t] / f.norm_nonlinear[0]:.6f}",
             f"{gain(float(t)):.6f}", f"{c.x_closed_form[t]:.8f}")
            for t in range(7)
        ],
    )

    summary = f"""# P2A: why can a stable system grow at first?

## Question

The map is `h_(t+1) = tanh(W h_t)`, with `tanh` applied to each component and `W` having rows `(0.7, 2)` and `(0, 0.7)`. Both eigenvalues of `W` are 0.7, so small states near the origin die out in the long run. Why does the start `(0, 0.01)` first grow about threefold, and how far can a linear model describe it?

## Derivation

Write `h_t = (x_t, y_t)`.

**Linearization (derived).** A *linearization* replaces a function by its first-order approximation at a point. Here `tanh(z) = z - z^3/3 + ...`, so near the origin

    x_(t+1) = 0.7 x_t + 2 y_t,     y_(t+1) = 0.7 y_t.                      (L)

Every linear formula from here to "Limits of the linear model" is exact for (L). It is only an approximation for the tanh map. Values labelled "tanh" come from the saved runs of the original map.

**Eliminate y.** The first equation gives `y_t = (x_(t+1) - 0.7 x_t)/2`. Put this into the second:

    x_(t+2) - 0.7 x_(t+1) = 0.7 (x_(t+1) - 0.7 x_t)
    x_(t+2) - 1.4 x_(t+1) + 0.49 x_t = 0.

The *characteristic equation* (the condition for `x_t = r^t` to solve it) is `(r - 0.7)^2 = 0`. The root 0.7 is repeated.

**Solve.** With a repeated root the general solution is `x_t = (A + B t) 0.7^t`. The starts are `x_0` and `x_1 = 0.7 x_0 + 2 y_0`. So `A = x_0` and `B = 2 y_0 / 0.7`:

    x_t = 0.7^t x_0 + 2 t 0.7^(t-1) y_0,     y_t = 0.7^t y_0.

This holds for `t >= 1`, and also gives `x_0` at `t = 0`. In matrix form `W^t` has rows `(0.7^t, 2t 0.7^(t-1))` and `(0, 0.7^t)`.

**What the entry 2 does.** It feeds the second component into the first. Nothing feeds the second. The second shrinks by 0.7 per step, while the first gets a fresh input `2 y_t` each step. This produces the factor `t` in `2t 0.7^(t-1) y_0`. With the entry set to 0, `x_t = 0.7^t x_0` only decays. `W` has only one independent eigenvector (`W - 0.7 I` has rank {rank}), so the state cannot be split into two directions that each simply decay by 0.7.

**Peak of the first component (derived).** Subtract consecutive terms:

    x_(t+1) - x_t = 0.7^(t-1) [ -0.21 x_0 + (1.4 - 0.6 t) y_0 ].

For `x_0 = 0` and `y_0 > 0` this is positive while `t < 7/3` (t = 0, 1, 2) and negative from t = 3. So the prediction is a **peak at t = 3**, with `x_3 = 6 (0.49) y_0 = 2.94 y_0 = 0.0294`. For `y_0 < 0` the sign flips and `|x_t|` peaks at the same step. For the control `y_0 = 0`, the difference is `-0.21 (0.7^(t-1)) x_0`, so `|x_t|` only decreases from t = 0. More generally, for `y_0 > 0` the peak of `x_t` is at the first whole `t >= 0` with `t >= 7/3 - 0.35 x_0/y_0`.

**Three different quantities (derived).**

1. First component of one trajectory: `x_t`.
2. Norm (length) of the state of that trajectory. For `x_0 = 0` it is `|y_0| 0.7^(t-1) sqrt(4t^2 + 0.49)`.
3. Largest gain over all directions, the *matrix norm* `‖W^t‖`: the largest `‖W^t v‖` over unit vectors `v`. Write `W^t = 0.7^(t-1) M`, where `M` has rows `(0.7, 2t)` and `(0, 0.7)`. The two stretch factors of `M` have product 0.49 and difference `2t`. So `‖W^t‖ = 0.7^(t-1) (t + sqrt(t^2 + 0.49))`.

Quantity 3 is a maximum taken separately at each t, so it is at least as large as the norm ratio of any one start. For a general off-diagonal entry `k >= 0`, `‖W‖ = (k + sqrt(k^2 + 1.96))/2`, which exceeds 1 only when `k > 0.51`. For `k <= 0.51` no linear state can grow.

## Reproduction command (exact)

From the project root:

    ./run.sh python src/extensions/P2A/run.py

## Inputs and scope

- `outputs/P2/dynamics.csv`, rows with `matrix == nonnormal` (the saved tanh runs, t = 0 to 200). Starts are chosen by their recorded coordinates.
- `outputs/P2/spectra.csv`, for the eigenvalue and norm check.
- `comparison.csv` holds the four near-zero starts and two larger grid starts, (0, 0.225) and (0.9, 0.9), for t = 0 to 200.
- Statements are about this 2 x 2 map only.

## Run ID and environment

- Run ID: `{run_id}`
- Python {platform.python_version()} ({sys.platform}), numpy {np.__version__}, pandas {pd.__version__}, scipy {scipy.__version__} (not used in the calculations), matplotlib {matplotlib.__version__}. IEEE double precision, CPU only, no random numbers.

## Measurements

Focus start (0, 0.01) and control (0.01, 0). Numerical values from the script:

{meas}

Peak steps:

{md_table(["Quantity", "linear (derived)", "saved tanh run"],
          [("first component, start (0, 0.01)", f"t = {peak_x}, value {f.x_closed_form[peak_x]:.6f}", f"t = {peak_x_nl}, value {f.x_nonlinear[peak_x_nl]:.8f}"),
           ("state norm ratio, same start", f"t = {peak_norm}, ratio {f.norm_linear[peak_norm] / 0.01:.6f}", f"t = {peak_norm_nl}, ratio {f.norm_nonlinear[peak_norm_nl] / 0.01:.6f}"),
           ("largest gain over directions", f"t = {peak_gain}, ‖W^t‖ = {gain(float(peak_gain)):.11f}", "not a single trajectory")])}

The worst direction at t = {peak_gain} is `v = ({worst[0]:.5f}, {worst[1]:.5f})`, close to but not equal to the y-axis. `‖W^t‖` is first below 1 at t = {first_below}.

**Absolute approximation errors** (linear closed form against the saved tanh run, maximum over t = 0 to 200):

{md_table(["start", "max error in x", "at t", "max state error", "at t", "state error / tanh norm there"], errors)}

- Over all {len(all_tables)} distinct saved starts, the largest state error is {worst_tab.abs_error_state[worst_t]:.4f}, at start {fmt_start(worst_key)}, t = {worst_t}. The map is odd, so the start with both signs flipped has the same error.
- For the near-zero starts the error is small because `tanh` differs from its argument by about `z^3/3`. Shrinking the focus start tenfold divides the error at t = 3 by {ratio:.1f} (cubic scaling predicts 1000).

### Limits of the linear model

- The equations in the derivation are exact for (L). The saved runs apply `tanh`, so they differ.
- `tanh` keeps every component inside (-1, 1). The linear model does not. From (0.9, 0.9) it predicts `x_1 = {tables[(0.9, 0.9)].x_closed_form[1]:.2f}`; the tanh run has `x_1 = {tables[(0.9, 0.9)].x_nonlinear[1]:.4f}`.
- From (0, 0.225) the linear peak is {tables[(0.0, 0.225)].x_closed_form.max():.4f} at t = {int(tables[(0.0, 0.225)].x_closed_form.idxmax())}. The tanh peak is {tables[(0.0, 0.225)].x_nonlinear.max():.4f} at t = {int(tables[(0.0, 0.225)].x_nonlinear.idxmax())}.
- A large start still decays in the long run in the saved runs, but its early values and settle time are not given by the linear formula.

## Numerical tolerance or uncertainty

Matrix powers, the scalar recurrence and the closed form compute the same linear quantity in three ways. Their differences are at rounding level:

{md_table(["start", "max absolute spread", "max relative spread"], agree)}

The accepted relative tolerance is 1e-9. There is no sampling uncertainty.

## Self-checks

These are the writer's own checks, run by `run.py`. They are not independent verification.

- The three linear calculations agree within the table above (all six starts, t = 0 to 200).
- All three give `x_0` and `x_1 = 0.7 x_0 + 2 y_0` within 1e-15.
- `spectra.csv` eigenvalues differ from 0.7 by at most {eig_err:.1e}. Its `norm_Wn` (n = 1 to {int(spec.n.max())}) differs from the formula for `‖W^t‖` by at most {norm_err:.1e}.
- Third linear step from (0, 0.01): `x_3 = {third:.4f}` (brief: 0.0294).
- Third tanh step from (0, 0.01): the saved row has `x_3 = {f.x_nonlinear[3]:.12f}`. Three hand-coded applications of the map agree for t = 0 to 3 within {hand_err:.1e}.

## Limitations

- One matrix, four near-zero starts and two larger ones in detail.
- The linear analysis gives no error bound for large states. Errors there are only measured.
- The peak rule is stated for the cases shown. Starts with mixed signs can make `x_t` cross zero, and then the peak of `|x_t|` needs a separate look.
- Nothing here tests a neural network.

## Candidate claim for the paper

In the linearization of a two-variable tanh map with both eigenvalues 0.7, the repeated root gives a term proportional to `t 0.7^(t-1)`, so the start (0, 0.01) grows to its largest first component at step 3 (0.0294 linear, {f.x_nonlinear[3]:.5f} with tanh) before decaying. Stable eigenvalues therefore do not rule out temporary growth; the statement is about this small map near the origin and fails for large states.

## Changes after independent verification

Report: `outputs/extensions/P2A/review/verifier_report.md` (verdict: pass after fixes, no numerical or derivation errors). These notes are the writer's.

- MUST FIX: the report lists none.
- SHOULD FIX (figure did not explain the off-diagonal entry): done. Panel (c) now has a note saying that the entry 2 feeds `y` into `x` and adds `2t 0.7^(t-1) y_0`, and that with 0 in its place `x_t = 0.7^t x_0` only decays. The dotted line for the entry set to 0 is now drawn thicker and on top of the control curve, so it can be seen.
- OPTIONAL ("every equation" covered a part that also reports tanh values): done. The sentence now says "every linear formula" and says where the tanh values come from.
- No measured or derived value was changed. The run ID is new because the script was rerun.
"""
    (OUT / "summary.md").write_text(summary, encoding="utf-8")
    print(run_id)
    print(meas)
    print(errors, worst_key, worst_t, ratio, eig_err, norm_err, hand_err, sep="\n")


if __name__ == "__main__":
    main()
