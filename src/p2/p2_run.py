"""Driver for phase P2: writes the P2 tables, figures and generated analysis into outputs/P2/.

Run from the project root:  ./run.sh python src/p2/p2_run.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from p2_model import F, iterate, jacobian, jacobian_products
import p2_figures
import p2_draft

OUT = Path(__file__).resolve().parents[2] / "outputs" / "P2"

MATRICES = {
    "contraction": np.array([[0.5, 0.0], [0.0, 0.5]]),
    "nonnormal": np.array([[0.7, 2.0], [0.0, 0.7]]),
    "quarter_turn": np.array([[0.0, -1.2], [1.2, 0.0]]),
}
AXIS_STARTS = [("axis1", (0.01, 0.0)), ("axis2", (-0.01, 0.0)),
               ("axis3", (0.0, 0.01)), ("axis4", (0.0, -0.01))]
GRID_VALUES = [(k - 4) * 0.225 for k in range(9)]  # exact zero and exact symmetry
GRID_STARTS = [(f"grid{9 * i + j:02d}", (x, y))
               for i, x in enumerate(GRID_VALUES) for j, y in enumerate(GRID_VALUES)]
STARTS = AXIS_STARTS + GRID_STARTS
T = 200
TOL = 1e-10
MAX_PERIOD = 8
TAIL = 16
GAIN_T = 60
DELTA = 1e-8
N_DIRS = 16
FD_EPS = 1e-6
POWERS = 30
CHECK_POINTS = [(0.0, 0.0), (0.3, -0.2), (-0.6, 0.5)]
CHECK_DIRS = [(1.0, 0.0), (0.0, 1.0), (0.6, 0.8)]
REL_FLAG = 1e-2

LOG = []


def log(msg: str = "") -> None:
    print(msg)
    LOG.append(msg)


def write_csv(df: pd.DataFrame, name: str) -> None:
    df.to_csv(OUT / name, index=False, float_format="%.17g", lineterminator="\n")
    log(f"wrote outputs/P2/{name} ({len(df)} rows)")


def vec(v) -> str:
    return "(" + ", ".join(f"{x:.12g}" for x in v) + ")"


def cnum(z: complex) -> str:
    z = complex(z)
    if z.imag == 0:
        return f"{z.real:.12g}"
    return f"{z.real:.12g} {'+' if z.imag > 0 else '-'} {abs(z.imag):.12g}i"


# ---------------------------------------------------------------- dynamics
def simulate() -> dict:
    return {m: {sid: iterate(np.array(h0), W, T) for sid, h0 in STARTS}
            for m, W in MATRICES.items()}


def dynamics_table(traj: dict) -> pd.DataFrame:
    frames = []
    for m in MATRICES:
        for sid, h0 in STARTS:
            s = traj[m][sid]
            frames.append(pd.DataFrame({
                "matrix": m, "start_id": sid, "h1_0": h0[0], "h2_0": h0[1],
                "t": np.arange(T + 1), "h1": s[:, 0], "h2": s[:, 1]}))
    return pd.concat(frames, ignore_index=True)


def known_limit_sets() -> tuple:
    """Every periodic orbit of the three maps (argument in the analysis draft)."""
    a = brentq(lambda x: np.tanh(1.2 * x) - x, 0.1, 1.0, xtol=1e-16, rtol=8.9e-16)
    origin = np.array([[0.0, 0.0]])
    sets = {
        "contraction": {"origin": origin},
        "nonnormal": {"origin": origin},
        "quarter_turn": {
            "origin": origin,
            "axis cycle": np.array([[a, 0], [0, a], [-a, 0], [0, -a]]),
            "corner cycle": np.array([[a, a], [-a, a], [-a, -a], [a, -a]]),
        },
    }
    return a, sets


def detect_period(s: np.ndarray) -> int:
    """Smallest p with |h_{t+p} - h_t| < TOL for the TAIL pairs ending at T; 0 if none."""
    end = len(s) - 1
    for p in range(1, MAX_PERIOD + 1):
        d = np.linalg.norm(s[end - TAIL + 1:] - s[end - TAIL + 1 - p:end + 1 - p], axis=1)
        if np.all(d < TOL):
            return p
    return 0


def classify(s: np.ndarray, sets: dict) -> tuple:
    p = detect_period(s)
    for name, pts in sets.items():
        dist = np.min(np.linalg.norm(s[:, None, :] - pts[None, :, :], axis=2), axis=1)
        if p == len(pts) and np.all(dist[-TAIL:] < TOL):
            far = np.nonzero(dist >= TOL)[0]
            return name, p, int(far[-1] + 1) if len(far) else 0
    return "unresolved", p, None


def summary_table(traj: dict, sets: dict) -> pd.DataFrame:
    rows = []
    for m in MATRICES:
        for sid, h0 in STARTS:
            s = traj[m][sid]
            name, p, settle = classify(s, sets[m])
            if name == "unresolved":
                limit = "unresolved"
            elif name == "origin":
                limit = "fixed point (origin)"
            else:
                limit = f"cycle of period {p} ({name})"
            row = {"matrix": m, "start_id": sid, "h1_0": h0[0], "h2_0": h0[1],
                   "limit_set": limit, "period": p if p else "none"}
            for k in range(1, 5):
                row[f"return_{k}"] = np.linalg.norm(s[T] - s[T - k])
            row.update({"settle_step": "" if settle is None else settle,
                        "final_h1": s[T, 0], "final_h2": s[T, 1]})
            rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- checks
def jacobian_checks() -> pd.DataFrame:
    rows = []
    for m, W in MATRICES.items():
        for h in CHECK_POINTS:
            for v in CHECK_DIRS:
                h_, v_ = np.array(h), np.array(v)
                an = jacobian(h_, W) @ v_
                fd = (F(h_ + FD_EPS * v_, W) - F(h_ - FD_EPS * v_, W)) / (2 * FD_EPS)
                rows.append({"matrix": m, "h1": h[0], "h2": h[1], "v1": v[0], "v2": v[1],
                             "formula_1": an[0], "formula_2": an[1],
                             "central_diff_1": fd[0], "central_diff_2": fd[1],
                             "relative_error": np.linalg.norm(fd - an) / np.linalg.norm(an)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- spectra
def spectra() -> tuple:
    rows, info = [], {}
    for m, W in MATRICES.items():
        eig = np.linalg.eigvals(W)
        sv = np.linalg.svd(W, compute_uv=False)
        norms = [np.linalg.norm(np.linalg.matrix_power(W, n), 2) for n in range(1, POWERS + 1)]
        peak = int(np.argmax(norms)) + 1
        below = next((n for n in range(peak, POWERS + 1) if norms[n - 1] < 1), None)
        info[m] = {"eig": eig, "sv": sv, "norms": norms, "peak_n": peak,
                   "peak": norms[peak - 1], "below_one_n": below}
        for n in range(1, POWERS + 1):
            rows.append({"matrix": m,
                         "eig1_real": eig[0].real, "eig1_imag": eig[0].imag, "eig1_abs": abs(eig[0]),
                         "eig2_real": eig[1].real, "eig2_imag": eig[1].imag, "eig2_abs": abs(eig[1]),
                         "sing1": sv[0], "sing2": sv[1], "n": n, "norm_Wn": norms[n - 1],
                         "is_peak": int(n == peak)})
    return pd.DataFrame(rows), info


# ---------------------------------------------------------------- gain
def gain_table(traj: dict) -> pd.DataFrame:
    angles = 2 * np.pi * np.arange(N_DIRS) / N_DIRS
    dirs = np.stack([np.cos(angles), np.sin(angles)], axis=1)
    rows = []
    for m, W in MATRICES.items():
        for sid, h0 in AXIS_STARTS:
            s = traj[m][sid]
            prods = jacobian_products(s, W, GAIN_T)
            ratios = []
            for u in dirs:
                start = np.array(h0) + DELTA * u
                s2 = iterate(start, W, GAIN_T)
                ratios.append(np.linalg.norm(s2 - s[:GAIN_T + 1], axis=1)
                              / np.linalg.norm(start - np.array(h0)))
            measured = np.max(ratios, axis=0)
            for t in range(1, GAIN_T + 1):
                P = prods[t - 1]
                norm = np.linalg.norm(P, 2)
                # same 16 directions through the linearisation: isolates the sampling error
                sampled = np.max(np.linalg.norm(dirs @ P.T, axis=1))
                rows.append({"matrix": m, "start_id": sid, "t": t, "product_norm": norm,
                             "measured_max_ratio": measured[t], "linear_16dir": sampled,
                             "rel_diff": (measured[t] - norm) / norm,
                             "rel_diff_vs_linear_16dir": (measured[t] - sampled) / sampled})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- report
def report_setup() -> None:
    log("== SETUP ==")
    log("h_{t+1} = tanh(W h_t + b), h in R^2, b = 0; J(h) = diag(1 - F_i(h)^2) W")
    for m, W in MATRICES.items():
        log(f"W[{m}] = [[{W[0,0]:g}, {W[0,1]:g}], [{W[1,0]:g}, {W[1,1]:g}]]")
    log("axis starts: " + ", ".join(f"{sid} = ({h[0]:g}, {h[1]:g})" for sid, h in AXIS_STARTS))
    log(f"grid starts: 9 x 9 = {len(GRID_STARTS)} points on [-0.9, 0.9]^2, step 0.225, "
        f"ids grid00 ... grid80; total starts per matrix: {len(STARTS)}")
    log(f"horizon T = {T} (states 0 ... {T}); tolerance = {TOL:g}; IEEE double precision")
    log(f"period search p = 1 ... {MAX_PERIOD} over the last {TAIL} steps")
    log(f"gain: t = 1 ... {GAIN_T}, delta = {DELTA:g}, {N_DIRS} directions, "
        f"disagreement flag |rel diff| > {REL_FLAG:g}")
    log(f"Jacobian check: eps = 1e-6, target relative error below 1e-5; matrix powers n = 1 ... {POWERS}")


def report_checks(jc: pd.DataFrame) -> dict:
    log("\n== JACOBIAN CHECKS ==")
    lines = ["| matrix | h | v | J(h)v formula | central difference | rel. error |",
             "|---|---|---|---|---|---|"]
    for r in jc.itertuples():
        lines.append(f"| {r.matrix} | ({r.h1:g}, {r.h2:g}) | ({r.v1:g}, {r.v2:g}) | "
                     f"({r.formula_1:.8g}, {r.formula_2:.8g}) | "
                     f"({r.central_diff_1:.8g}, {r.central_diff_2:.8g}) | {r.relative_error:.2e} |")
    for line in lines:
        log(line)
    worst = jc.loc[jc.relative_error.idxmax()]
    log(f"largest relative error = {worst.relative_error:.3e} ({worst['matrix']}, "
        f"h = ({worst.h1:g}, {worst.h2:g}), v = ({worst.v1:g}, {worst.v2:g}))")
    return {"table": lines, "max": f"{worst.relative_error:.3e}"}


def report_spectra(info: dict) -> None:
    log("\n== SPECTRA ==")
    for m, d in info.items():
        log(f"{m}: eigenvalues {', '.join(cnum(z) for z in d['eig'])}; "
            f"magnitudes {', '.join(f'{abs(z):.12g}' for z in d['eig'])}; "
            f"singular values {', '.join(f'{x:.12g}' for x in d['sv'])}")
        if d["peak_n"] == POWERS:
            log(f"{m}: ||W^n|| is still growing at n = {POWERS}, the end of the window; "
                f"||W^{POWERS}|| = {d['norms'][-1]:.6e}")
        else:
            log(f"{m}: ||W^n|| peaks at n = {d['peak_n']} with {d['peak']:.12g}; "
                f"first n >= peak with ||W^n|| < 1: {d['below_one_n']}; "
                f"||W^{POWERS}|| = {d['norms'][-1]:.6e}")
        log(f"{m}: ||W^n||, n = 1 ... 8: " + ", ".join(f"{x:.6g}" for x in d["norms"][:8]))


def report_dynamics(summary: pd.DataFrame, traj: dict) -> dict:
    log("\n== DYNAMICS ==")
    out = {}
    for m in MATRICES:
        sub = summary[summary["matrix"] == m]
        out[m] = []
        for name, g in sub.groupby("limit_set", sort=True):
            settle = [int(x) for x in g.settle_step if x != ""]
            d = {"limit": name, "count": len(g),
                 "settle_min": min(settle) if settle else None,
                 "settle_max": max(settle) if settle else None,
                 "ret": [f"{g[f'return_{k}'].min():.6g} to {g[f'return_{k}'].max():.6g}"
                         for k in range(1, 5)],
                 "ids": list(g.start_id)}
            out[m].append(d)
            log(f"{m}: {d['count']} starts -> {name}; settle step {d['settle_min']} to {d['settle_max']}")
            for k in range(1, 5):
                log(f"    |h_200 - h_{200 - k}| (k = {k}): {d['ret'][k - 1]}")
            log(f"    start ids: {' '.join(d['ids'])}")
    log("\nnonnormal: largest |h_t| / |h_0| along each axis start")
    amp = {}
    for sid, h0 in AXIS_STARTS:
        r = np.linalg.norm(traj["nonnormal"][sid], axis=1) / np.linalg.norm(h0)
        t = int(np.argmax(r))
        amp[sid] = (f"{r[t]:.6g}", t)
        log(f"    {sid}: {amp[sid][0]} at t = {t}")
    out["amp"] = amp
    return out


def report_gain(gain: pd.DataFrame) -> dict:
    log("\n== GAIN: derivative product norm vs measured ratio ==")
    out = {}
    for (m, sid), g in gain.groupby(["matrix", "start_id"], sort=False):
        i = g.product_norm.idxmax()
        j = g.rel_diff.abs().idxmax()
        flagged = g[g.rel_diff.abs() > REL_FLAG]
        d = {"peak": f"{g.product_norm[i]:.6g}", "peak_t": int(g.t[i]),
             "meas_peak": f"{g.measured_max_ratio.max():.6g}",
             "end": f"{g.product_norm.iloc[-1]:.6e}", "meas_end": f"{g.measured_max_ratio.iloc[-1]:.6e}",
             "max_rel": f"{g.rel_diff[j]:.3e}", "max_rel_t": int(g.t[j]),
             "max_rel_lin": f"{g.rel_diff_vs_linear_16dir.abs().max():.3e}",
             "flag_times": [int(t) for t in flagged.t]}
        out[(m, sid)] = d
        log(f"{m} {sid}: product norm max {d['peak']} at t = {d['peak_t']}, at t = {GAIN_T}: {d['end']}; "
            f"measured max {d['meas_peak']}, at t = {GAIN_T}: {d['meas_end']}")
        log(f"    rel diff (measured - product) / product of largest size: {d['max_rel']} "
            f"at t = {d['max_rel_t']}; "
            f"largest |rel diff| against the same 16 directions linearised {d['max_rel_lin']}; "
            f"steps with |rel diff| > {REL_FLAG:g}: {len(d['flag_times'])}"
            + (f" (t = {' '.join(map(str, d['flag_times']))})" if d["flag_times"] else ""))
    q = gain[(gain["matrix"] == "quarter_turn") & (gain["start_id"] == "axis1")]
    ref = 1.2 ** q.t.to_numpy()
    log(f"quarter_turn axis1: the product norm equals 1.2^t for t = 1 ... {GAIN_T} to relative "
        f"{np.abs(q.product_norm.to_numpy() / ref - 1).max():.1e}; 1.2^{GAIN_T} = {1.2 ** GAIN_T:.6f}")
    return out


def report_orbits(a: float, sets: dict, traj: dict, summary: pd.DataFrame) -> dict:
    log("\n== QUARTER TURN: PERIODIC ORBITS ==")
    W = MATRICES["quarter_turn"]
    log(f"a = positive root of a = tanh(1.2 a): {a:.12g}; f'(a) = 1.2 (1 - a^2) = {1.2 * (1 - a * a):.12g}; "
        f"f'(0) = 1.2")
    out = {"a": f"{a:.12g}", "fa": f"{1.2 * (1 - a * a):.12g}", "orbits": {}}
    q = summary[summary["matrix"] == "quarter_turn"]
    for name, pts in sets["quarter_turn"].items():
        members = q[q.limit_set.str.contains(name, regex=False)]
        first = members.start_id.iloc[0]
        p = len(pts)
        sim = traj["quarter_turn"][first][T - p + 1:]  # points as computed by iteration
        P = np.eye(2)
        for h in sim:
            P = jacobian(h, W) @ P
        eig = sorted(np.linalg.eigvals(P), key=lambda z: abs(z))
        kind = ("attracting" if abs(eig[-1]) < 1 else
                "repelling" if abs(eig[0]) > 1 else "saddle")
        err = max(np.min(np.linalg.norm(pts - h, axis=1)) for h in sim)
        shorter = []
        for k in range(1, p):
            dmin = min(np.linalg.norm(sim[(i + k) % p] - sim[i]) for i in range(p))
            shorter.append(f"k = {k}: {dmin:.6g}")
        d = {"period": p, "points": [vec(h) for h in sim], "eig": [cnum(z) for z in eig],
             "abs": [f"{abs(z):.12g}" for z in eig], "kind": kind,
             "count": len(members), "shorter": "; ".join(shorter)}
        out["orbits"][name] = d
        log(f"{name}: period {p}, approached by {len(members)} starts (simulated from {first})")
        log(f"    points: {' -> '.join(d['points'])}")
        log(f"    largest distance of simulated points from the exact points: {err:.3e}")
        log(f"    derivative product = [[{P[0,0]:.12g}, {P[0,1]:.6g}], [{P[1,0]:.6g}, {P[1,1]:.12g}]]")
        log(f"    eigenvalues {', '.join(d['eig'])}; magnitudes {', '.join(d['abs'])}; {kind}")
        if shorter:
            log(f"    shorter periods excluded, smallest |F^k(p) - p| over the orbit: {d['shorter']}")
    log("four-step and shorter return distances at the end of the run, every start:")
    for r in q.itertuples():
        log(f"    {r.start_id} ({r.h1_0:g}, {r.h2_0:g}) {r.limit_set}: d4 = {r.return_4:.3e}, "
            f"d1 = {r.return_1:.6g}, d2 = {r.return_2:.6g}, d3 = {r.return_3:.6g}")

    log("\nsupplementary check (not one of the prescribed starts): h_0 = (0.01, 1e-12)")
    for horizon in (T, 2 * T):
        s = iterate(np.array([0.01, 1e-12]), W, horizon)
        name, p, settle = classify(s, sets["quarter_turn"])
        d4 = np.linalg.norm(s[-1] - s[-5])
        out[f"offaxis{horizon}"] = (name, settle, f"{d4:.3e}", vec(s[-1]))
        log(f"    horizon {horizon}: {name}, period detected {p}, settle step {settle}, "
            f"final state {vec(s[-1])}, d4 = {d4:.3e}")
    return out


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    report_setup()
    traj = simulate()
    a, sets = known_limit_sets()
    write_csv(dynamics_table(traj), "dynamics.csv")
    summary = summary_table(traj, sets)
    write_csv(summary, "summary.csv")
    jc = jacobian_checks()
    write_csv(jc, "jacobian_checks.csv")
    spec, info = spectra()
    write_csv(spec, "spectra.csv")
    gain = gain_table(traj)
    write_csv(gain, "gain.csv")

    res = {"checks": report_checks(jc)}
    report_spectra(info)
    res["spectra"] = info
    res["dynamics"] = report_dynamics(summary, traj)
    res["gain"] = report_gain(gain)
    res["orbits"] = report_orbits(a, sets, traj, summary)

    p2_figures.make_all(OUT / "portraits.pdf", MATRICES, STARTS, traj, sets, info, gain, TOL)
    log("\nwrote outputs/P2/portraits.pdf")

    draft = p2_draft.build(res)
    (OUT / "analysis_generated.md").write_text(draft, encoding="utf-8")
    log("wrote outputs/P2/analysis_generated.md")

    text = "\n".join(LOG) + "\n"
    (OUT / "run_log.txt").write_text(text, encoding="utf-8")
    missing = p2_draft.numbers_missing(draft, text)
    print(f"draft numbers not found in run_log.txt: {missing if missing else 'none'}")


if __name__ == "__main__":
    main()
