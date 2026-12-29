"""P5E: finite-time Lyapunov exponents. See work/briefs/extensions/P5E.md.

    ./run.sh python src/extensions/P5E/run.py --math-only   # P1 and P2 only
    ./run.sh python src/extensions/P5E/run.py               # plus the Huginn part

All rates are natural-log units per loop (step). Reads saved tables only.
"""

from __future__ import annotations

import argparse
import hashlib
import platform
import sys
from pathlib import Path
from typing import Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
from matplotlib.backends.backend_pdf import PdfPages
from scipy.optimize import brentq
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "outputs/extensions/P5E"
SCRATCH = ROOT / "work/extensions/P5E"

P1_FILES = {
    "P1": "outputs/P1/trajectories.csv",
    "P1ctl": "data/control_w_neg_half/trajectories.csv",
}
GAIN = "outputs/P2/gain.csv"
DYN = "outputs/P2/dynamics.csv"
JAC = "outputs/P5/jacobians.csv"
FORECAST = "outputs/P5/forecast.csv"

MATRICES = {
    "contraction": np.array([[0.5, 0.0], [0.0, 0.5]]),
    "nonnormal": np.array([[0.7, 2.0], [0.0, 0.7]]),
    "quarter_turn": np.array([[0.0, -1.2], [1.2, 0.0]]),
}
TITLES = {
    "contraction": "Contraction",
    "nonnormal": "Nonnormal",
    "quarter_turn": "Quarter-turn",
}

KEY = ["family", "pair", "prompt", "seed"]
DEPTH_FROM = 8
DEPTHS_TO = (16, 32)
N_PROMPTS_TEST = 12

COLUMNS = [
    "system", "run_key", "family", "pair", "prompt", "seed",
    "start_depth", "end_depth", "horizon", "log_stretch", "rate",
    "stretch_status", "method", "check_value", "check_rel_diff",
    "observed_rate", "limit_rate", "residual", "iterations", "converged",
    "eligible", "note",
]


def rel_diff(a: float, b: float) -> float:
    scale = max(abs(a), abs(b))
    return 0.0 if scale == 0 else abs(a - b) / scale


# ---------------------------------------------------------------- P1

def limit_rate(w: float, x0: float) -> tuple[float, str]:
    """Log of the per-step multiplier of the limit set reached from x0."""
    if w == 0:
        return -np.inf, "origin, multiplier 0"
    if abs(w) <= 1 or x0 == 0:
        return float(np.log(abs(w))), f"origin, multiplier {w:g}"
    a = brentq(lambda z: np.tanh(abs(w) * z) - z, 1e-9, 1.0, xtol=1e-15)
    m = abs(w) * (1 - a * a)
    kind = "fixed point" if w > 0 else "2-cycle"
    value = np.sign(x0) * a if w > 0 else a
    sign = "" if w > 0 else "+-"
    return float(np.log(m)), f"{kind} {sign}{value:.6f}, multiplier size {m:.6f}"


def p1_rates(checks: dict) -> pd.DataFrame:
    rows = []
    max_map = max_prod = max_fd = 0.0
    n_runs = n_fd = 0
    for source, path in P1_FILES.items():
        table = pd.read_csv(ROOT / path)
        for (w, x0), run in table.groupby(["w", "x0"], sort=True):
            run = run.sort_values("t")
            t = run["t"].to_numpy()
            x = run["x"].to_numpy(float)
            if len(x) < 51 or not np.array_equal(t[:51], np.arange(51)):
                raise SystemExit(f"{path}: run w={w} x0={x0} lacks t = 0..50")
            x = x[:51]
            n_runs += 1
            max_map = max(max_map, float(np.max(np.abs(np.tanh(w * x[:-1]) - x[1:]))))
            lim, lim_note = limit_rate(float(w), float(x0))
            key = f"{source}:w={w:g}:x0={x0:g}"
            total, product, status = 0.0, 1.0, "finite"
            for T in range(1, 51):
                slope = 1 - x[T] ** 2
                factor = abs(w * slope)
                if status == "finite":
                    if w == 0:
                        status = "zero_stretch"
                    elif not np.isfinite(factor) or slope <= 0:
                        # the exact factor is positive; a 0 here is rounding
                        status = "unavailable"
                    else:
                        total += float(np.log(factor))
                product *= factor
                if status == "finite":
                    log_s, rate = total, total / T
                elif status == "zero_stretch":
                    log_s, rate = -np.inf, -np.inf
                else:
                    log_s, rate = np.nan, np.nan
                # second route: derivative of the T-step map by central difference
                check, diff = np.nan, np.nan
                if status == "finite" and T <= 10:
                    eps = 1e-6
                    hi, lo = x0 + eps, x0 - eps
                    for _ in range(T):
                        hi, lo = np.tanh(w * hi), np.tanh(w * lo)
                    fd = abs(hi - lo) / (2 * eps)
                    if product > 1e-4:
                        check, diff = fd, rel_diff(fd, float(np.exp(log_s)))
                        max_fd = max(max_fd, diff)
                        n_fd += 1
                if status == "finite" and product > 1e-290:
                    max_prod = max(max_prod, rel_diff(product, float(np.exp(log_s))))
                rows.append(dict(
                    system="P1", run_key=key, start_depth=0, end_depth=T, horizon=T,
                    log_stretch=log_s, rate=rate, stretch_status=status,
                    method="sum of log|w(1-x^2)|", check_value=check,
                    check_rel_diff=diff, limit_rate=lim,
                    eligible=status != "unavailable", note=lim_note,
                ))
    checks["P1 runs (each must give 50 rows)"] = f"{n_runs} runs, {len(rows)} rows, expected {50 * n_runs}"
    checks["P1 saved states obey x_{t+1}=tanh(w x_t), largest error"] = f"{max_map:.2e}"
    checks["P1 exp(log sum) against the direct product, largest relative difference"] = f"{max_prod:.2e}"
    checks["P1 exp(log sum) against a central difference of the T-step map (T<=10, derivative>1e-4)"] = (
        f"largest relative difference {max_fd:.2e} over {n_fd} cases")
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- P2

def p2_rates(checks: dict) -> pd.DataFrame:
    gain = pd.read_csv(ROOT / GAIN)
    dyn = pd.read_csv(ROOT / DYN)
    rows = []
    max_svd = max_map = max_eig = 0.0
    n = 0
    for (name, start), g in gain.groupby(["matrix", "start_id"], sort=False):
        W = MATRICES[name]
        d = dyn[(dyn.matrix == name) & (dyn.start_id == start)].sort_values("t")
        coords = d[["h1_0", "h2_0"]].drop_duplicates()
        if len(coords) != 1:
            raise SystemExit(f"{DYN}: {name}/{start} does not identify one start")
        a, b = coords.iloc[0]
        h = d[["h1", "h2"]].to_numpy(float)
        g = g.sort_values("t")
        T_max = int(g.t.max())
        if len(h) <= T_max + 1 or not np.array_equal(g.t.to_numpy(), np.arange(1, T_max + 1)):
            raise SystemExit(f"{name}/{start}: time steps are not contiguous")
        max_map = max(max_map, float(np.max(np.abs(np.tanh(h[:-1] @ W.T) - h[1:]))))
        M, log_scale = np.eye(2), 0.0
        first_size = np.linalg.norm(h[0])
        for T, norm in zip(g.t.to_numpy(), g.product_norm.to_numpy(float)):
            J = np.diag(1 - h[T] ** 2) @ W
            M = J @ M
            s = np.linalg.norm(M)
            M, log_scale = M / s, log_scale + np.log(s)
            sigma = np.linalg.svd(M, compute_uv=False)[0]
            rebuilt_log = log_scale + np.log(sigma)
            # third route: largest eigenvalue of M^T M by the 2x2 formula
            G = M.T @ M
            half = (G[0, 0] + G[1, 1]) / 2
            root = np.hypot((G[0, 0] - G[1, 1]) / 2, G[0, 1])
            max_eig = max(max_eig, rel_diff(float(np.sqrt(half + root)), float(sigma)))
            log_s = float(np.log(norm))
            rebuilt = float(np.exp(rebuilt_log))
            diff = rel_diff(rebuilt, float(norm))
            max_svd = max(max_svd, diff)
            size = np.linalg.norm(h[T])
            observed = float(np.log(size / first_size) / T) if size > 0 else -np.inf
            n += 1
            rows.append(dict(
                system=f"P2_{name}", run_key=f"{name}:h0=({a:g},{b:g})",
                start_depth=0, end_depth=int(T), horizon=int(T), log_stretch=log_s,
                rate=log_s / T, stretch_status="finite",
                method="log(product_norm)/t from gain.csv", check_value=rebuilt,
                check_rel_diff=diff, observed_rate=observed,
                limit_rate=float(np.log(max(abs(np.linalg.eigvals(W))))) if name != "quarter_turn"
                else float(np.log(1.2)),
                eligible=True,
                note=f"start_id {start}; observed_rate = log(|h_T| / |h_0|)/T",
            ))
    out = pd.DataFrame(rows)
    mirror = 0.0
    for name in MATRICES:
        d = out[out.system == f"P2_{name}"].assign(k=lambda x: x.run_key.str.replace("-", "", regex=False))
        g = d.groupby(["k", "end_depth"]).log_stretch
        mirror = max(mirror, float((g.max() - g.min()).max()))
    checks["P2 starts of opposite sign, largest difference in log stretch"] = f"{mirror:.2e}"
    checks["P2 saved states obey h_{t+1}=tanh(W h_t), largest error"] = f"{max_map:.2e}"
    checks["P2 product_norm against SVD of the rebuilt product, largest relative difference"] = (
        f"{max_svd:.2e} over {n} products")
    checks["P2 SVD against the 2x2 eigenvalue formula, largest relative difference"] = f"{max_eig:.2e}"
    return out


def quarter_turn_grid(horizons: tuple[int, ...] = (60, 64)) -> list[dict]:
    """Largest-direction rate for the saved grid starts, which gain.csv does not cover."""
    dyn = pd.read_csv(ROOT / DYN)
    d = dyn[(dyn.matrix == "quarter_turn") & dyn.start_id.str.startswith("grid")]
    W = MATRICES["quarter_turn"]
    rates: dict[int, list[float]] = {T: [] for T in horizons}
    for _, g in d.groupby("start_id"):
        h = g.sort_values("t")[["h1", "h2"]].to_numpy(float)
        M, log_scale = np.eye(2), 0.0
        for T in range(1, max(horizons) + 1):
            M = np.diag(1 - h[T] ** 2) @ W @ M
            size = np.linalg.norm(M)
            M, log_scale = M / size, log_scale + np.log(size)
            if T in rates:
                rates[T].append((log_scale + np.log(np.linalg.svd(M, compute_uv=False)[0])) / T)
    return [dict(T=T, n=len(v), negative=int(np.sum(np.array(v) < 0)), median=float(np.median(v)))
            for T, v in rates.items()]


# ---------------------------------------------------------------- model part

def product_rows(jac_path: Path, split: str, n_prompts: int) -> tuple[Optional[pd.DataFrame], str]:
    """The required product measurements, or None and the reason they are absent."""
    if not jac_path.exists():
        return None, f"{jac_path.name} does not exist."
    j = pd.read_csv(jac_path)
    q = j[(j.set == "fixed") & (j.split == split) & (j.seed == 11) & (j.block == "last")
          & (j.quantity == "sigma_max_product") & (j.depth_from == DEPTH_FROM)
          & (j.depth_to.isin(DEPTHS_TO))].copy()
    dup = int(q.duplicated(KEY + ["depth_to"]).sum())
    n_pr = q[KEY].drop_duplicates().shape[0]
    n_fam = q.family.nunique()
    want = 2 * n_prompts
    if dup or len(q) != want or n_pr != n_prompts or n_fam != n_prompts:
        return None, (f"{jac_path.name} holds {len(q)} of {want} required product rows "
                      f"({n_pr} prompts, {n_fam} families, {dup} duplicates).")
    return q.sort_values(["family", "prompt", "depth_to"]).reset_index(drop=True), ""


def model_rates(q: pd.DataFrame, checks: dict) -> pd.DataFrame:
    rows = []
    max_rec = 0.0
    for r in q.itertuples(index=False):
        T = int(r.depth_to - r.depth_from)
        value = float(r.value)
        converged = str(r.converged).strip().lower() == "true"
        residual = float(r.residual)
        if np.isfinite(value) and value > 0:
            status, log_s = "finite", float(np.log(value))
        elif value == 0:
            status, log_s = "zero_stretch", -np.inf
        else:
            status, log_s = "unavailable", np.nan
        rate = log_s / T
        check, diff = np.nan, np.nan
        if status == "finite":
            check = float(np.exp(T * rate))
            diff = rel_diff(check, value)
            max_rec = max(max_rec, diff)
        reasons = []
        if status != "finite":
            reasons.append(f"value {value} ({status})")
        if not converged:
            reasons.append("power iteration did not converge")
        if not np.isfinite(residual):
            reasons.append("residual missing")
        rows.append(dict(
            system="Huginn_last_token", run_key=f"{r.family}:{r.pair}:{r.prompt}:seed{r.seed}",
            family=r.family, pair=r.pair, prompt=r.prompt, seed=int(r.seed),
            start_depth=int(r.depth_from), end_depth=int(r.depth_to), horizon=T,
            log_stretch=log_s, rate=rate, stretch_status=status,
            method="log(sigma_max_product)/horizon", check_value=check, check_rel_diff=diff,
            residual=residual, iterations=r.iterations, converged=converged,
            eligible=not reasons, note="; ".join(reasons),
        ))
    checks["Model exp(T*rate) against the recorded singular value, largest relative difference"] = f"{max_rec:.2e}"
    checks["Model denominators: horizons used"] = ", ".join(
        str(h) for h in sorted({row["horizon"] for row in rows})) + " (expected 8, 24)"
    return pd.DataFrame(rows)


def associate(model: pd.DataFrame, fc_path: Path, split: str, checks: dict) -> pd.DataFrame:
    f = pd.read_csv(fc_path)
    f = f[(f.split == split)][KEY + ["y"]]
    if f.duplicated(KEY).any():
        raise SystemExit(f"{fc_path.name}: repeated row keys")
    a = model.merge(f, on=KEY, how="left", validate="many_to_one", indicator="matched")
    reasons = []
    for r in a.itertuples(index=False):
        why = [r.note] if r.note else []
        if r.matched != "both":
            why.append("no forecast row")
        elif not np.isfinite(r.y):
            why.append("benefit not finite")
        reasons.append("; ".join(why))
    a["exclusion_reason"] = reasons
    t = pd.read_csv(fc_path)
    t = t[t.split == split]
    first = t[t.pair == t.groupby("family").pair.transform("min")].groupby("family").prompt.min()
    got = model.drop_duplicates("family").set_index("family").prompt
    checks["Prompts follow protocol 7.4 (lowest prompt of the lowest pair of each test family)"] = (
        f"{int((got == first.reindex(got.index)).sum())} of {len(got)}")
    a["status"] = np.where(a.exclusion_reason == "", "included", "excluded")
    checks["Join: product rows matched to a forecast row"] = f"{int((a.matched == 'both').sum())} of {len(a)}"
    cols = ["run_key"] + KEY + ["start_depth", "end_depth", "horizon", "log_stretch", "rate",
                                "stretch_status", "residual", "iterations", "converged", "y",
                                "status", "exclusion_reason"]
    return a[cols]


def rank_corr(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 3 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return np.nan
    return float(spearmanr(x, y)[0])


def sensitivity(assoc: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for end, g in assoc.groupby("end_depth"):
        ok = g[g.status == "included"]
        base = dict(end_depth=end, horizon=int(g.horizon.iloc[0]), n_total=len(g), n_included=len(ok),
                    rate_constant=bool(len(ok) > 1 and np.ptp(ok.rate) == 0),
                    y_constant=bool(len(ok) > 1 and np.ptp(ok.y) == 0))
        rows.append(dict(base, omitted_family="none", n=len(ok),
                         spearman=rank_corr(ok.rate.to_numpy(), ok.y.to_numpy())))
        for fam in sorted(ok.family.unique()):
            k = ok[ok.family != fam]
            rows.append(dict(base, omitted_family=fam, n=len(k),
                             spearman=rank_corr(k.rate.to_numpy(), k.y.to_numpy())))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- figure

def page_p1(pdf: PdfPages, p1: pd.DataFrame) -> None:
    keys = p1.run_key.unique()
    ws = sorted({float(k.split(":w=")[1].split(":")[0]) for k in keys})
    ncol = 2
    nrow = int(np.ceil(len(ws) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(8.5, 2.7 * nrow + 0.6), squeeze=False)
    for ax in axes.flat[len(ws):]:
        ax.axis("off")
    styles = ["-", "--", "-.", ":"]
    for ax, w in zip(axes.flat, ws):
        sel = [k for k in keys if float(k.split(":w=")[1].split(":")[0]) == w]
        ax.axhline(0, color="black", lw=0.8)
        for i, k in enumerate(sel):
            d = p1[p1.run_key == k]
            x0 = k.split("x0=")[1]
            ax.plot(d.horizon, d.rate.where(np.isfinite(d.rate)), styles[i % 4],
                    lw=1.6, label=f"$x_0$={x0}")
        lims = sorted({float(v) for v in p1[p1.run_key.isin(sel)].limit_rate if np.isfinite(v)})
        for j, v in enumerate(lims):
            ax.axhline(v, color="0.5", ls=(0, (1, 1)), lw=1.4,
                       label="limit (long-run) rate" if j == 0 else None)
        if (p1[p1.run_key.isin(sel)].stretch_status == "zero_stretch").all():
            ax.text(0.5, 0.5, "zero stretch: rate = $-\\infty$", transform=ax.transAxes, ha="center")
        ax.set_title(f"P1 scalar map, w = {w:g}", fontsize=10)
        ax.set_xlabel("horizon T (steps)", fontsize=9)
        ax.set_ylabel("rate (nats per step)", fontsize=9)
        ax.tick_params(labelsize=8)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    fig.suptitle("Finite-time rates from step 0, scalar map $x_{t+1}=\\tanh(w x_t)$; black line = zero\n"
                 "starts of opposite sign give coinciding curves", fontsize=11)
    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)


def page_p2(pdf: PdfPages, p2: pd.DataFrame) -> None:
    fig, axes = plt.subplots(3, 1, figsize=(8.5, 10))
    colors = ["C0", "C1", "C2", "C3"]
    styles = ["-", "--", "-.", ":"]
    for ax, name in zip(axes, MATRICES):
        d = p2[p2.system == f"P2_{name}"]
        ax.axhline(0, color="black", lw=0.8)
        shown = [k for k in d.run_key.unique() if "-" not in k.split("h0=")[1]]
        for i, key in enumerate(shown):
            r = d[d.run_key == key]
            start = key.split("h0=")[1]
            ax.plot(r.horizon, r.rate, color=colors[i % 4], ls=styles[i % 4], lw=2.6 - 1.2 * i,
                    label=f"largest direction, $h_0$={start}")
            obs = r.observed_rate.where(np.isfinite(r.observed_rate))
            ax.plot(r.horizon, obs, color=colors[i % 4], marker="os"[i % 2], ms=4,
                    ls="none", markevery=(2 * i, 5), label=f"size of that orbit's state, $h_0$={start}")
        ax.axhline(d.limit_rate.iloc[0], color="0.5", ls=(0, (1, 1)), lw=1.6,
                   label=f"log spectral radius at origin = {d.limit_rate.iloc[0]:.3f}")
        ax.set_title(f"P2 {TITLES[name]} matrix, axis starts only", fontsize=10)
        ax.set_xlabel("horizon T (steps)", fontsize=9)
        ax.set_ylabel("rate (nats per step)", fontsize=9)
        ax.tick_params(labelsize=8)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7.5, ncol=2, loc="best")
        lo, hi = ax.get_ylim()
        ax.set_ylim(lo - 0.55 * (hi - lo), hi)
    fig.suptitle("Largest-direction rate (lines) against $\\log(|h_T|/|h_0|)/T$ of one orbit (markers)\n"
                 "black line = zero; axis starts only; starts with the opposite sign give the same values", fontsize=11)
    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)


def page_model(pdf: PdfPages, assoc: Optional[pd.DataFrame], sens: Optional[pd.DataFrame],
               reason: str, label: str) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(8.5, 9))
    for ax, end in zip(axes, DEPTHS_TO):
        T = end - DEPTH_FROM
        ax.set_title(f"Huginn last token, loops {DEPTH_FROM} to {end} (horizon {T})", fontsize=10)
        ax.set_xlabel("finite-time rate (nats per loop)", fontsize=9)
        ax.set_ylabel("benefit Y = NLL(8) - NLL(32) (nats)", fontsize=9)
        ax.tick_params(labelsize=8)
        ax.grid(alpha=0.3)
        if assoc is None:
            ax.text(0.5, 0.5, "NOT YET AVAILABLE\n" + reason.replace("; ", ";\n"), transform=ax.transAxes,
                    ha="center", va="center", fontsize=9, wrap=True)
            ax.set_xticks([])
            ax.set_yticks([])
            continue
        g = assoc[assoc.end_depth == end]
        ok = g[g.status == "included"]
        ax.axhline(0, color="0.5", lw=0.8, label="Y = 0")
        ax.axvline(0, color="black", lw=0.8, label="rate = 0")
        ax.scatter(ok.rate, ok.y, s=34, color="C0", label=f"reliable prompts (n={len(ok)})")
        bad = g[(g.status != "included") & np.isfinite(g.rate) & np.isfinite(g.y)]
        if len(bad):
            ax.scatter(bad.rate, bad.y, s=40, marker="x", color="C3", label=f"excluded (n={len(bad)})")
        for r in pd.concat([ok, bad]).itertuples():
            ax.annotate(r.family, (r.rate, r.y), fontsize=7, xytext=(3, 3), textcoords="offset points")
        rho = sens[(sens.end_depth == end) & (sens.omitted_family == "none")].spearman.iloc[0]
        ax.set_title(ax.get_title() + (f": rank correlation {rho:.2f} (n={len(ok)})" if np.isfinite(rho)
                                       else ": rank correlation undefined"), fontsize=10)
        ax.legend(fontsize=8)
    fig.suptitle(label, fontsize=11)
    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)


# ---------------------------------------------------------------- summary

def null_threshold(n: int, draws: int = 200_000) -> float:
    """Size of Spearman's rho exceeded by 5% of random pairings of n distinct values."""
    rng = np.random.default_rng(227)
    base = np.arange(n, dtype=float) - (n - 1) / 2
    perm = rng.permuted(np.tile(base, (draws, 1)), axis=1)
    return float(np.quantile(np.abs(perm @ base / (base @ base)), 0.95))


def negative_margin(assoc: Optional[pd.DataFrame]) -> list[str]:
    if assoc is None:
        return []
    neg = assoc[(assoc.end_depth == DEPTHS_TO[1]) & (assoc.rate < 0)]
    return [f"- For any of the {len(neg)} negative 24-loop rates to be wrong in sign, the true singular value would "
            f"have to be at least {float(np.exp(-neg.log_stretch.max())):.2f} times the estimate."]


def model_reading(assoc: pd.DataFrame, sens: pd.DataFrame) -> list[str]:
    ok = assoc[assoc.status == "included"]
    short, long_ = (assoc[assoc.end_depth == d].set_index("family") for d in DEPTHS_TO)
    L = ["Reading of the model numbers. **Exploratory**: added after the analysis plan was fixed and after "
         "the held-out data were opened.",
         f"- Of the {len(assoc)} estimated rates, {int((assoc.rate > 0).sum())} are positive and "
         f"{int((assoc.rate < 0).sum())} negative. Range {assoc.rate.min():.3f} to {assoc.rate.max():.3f} "
         "nats per loop."]
    for end in DEPTHS_TO:
        g, k = assoc[assoc.end_depth == end], ok[ok.end_depth == end]
        L.append(f"- Loops 8 to {end}: {int((g.rate > 0).sum())} of {len(g)} positive, "
                 f"{int((g.rate < 0).sum())} negative. Reliable rows: {int((k.rate > 0).sum())} of {len(k)} positive, "
                 f"range {k.rate.min():.3f} to {k.rate.max():.3f}.")
    bad = assoc[assoc.status != "included"]
    bad_text = "; ".join(f"{r.family} loops 8 to {r.end_depth} (rate {r.rate:.3f}, residual {r.residual:.3f}: "
                         f"{r.exclusion_reason})" for r in bad.itertuples()) or "none"
    L.append(f"- Excluded rows: {bad_text}. Invalid values: "
             f"{int((assoc.stretch_status == 'unavailable').sum())}. Zero stretch: "
             f"{int((assoc.stretch_status == 'zero_stretch').sum())}.")
    both = ok.pivot(index="family", columns="end_depth", values="rate").dropna()
    L += [f"- **8 loops against 24 loops:** the rate over 24 loops is below the rate over 8 loops in "
          f"{int((long_.rate < short.rate).sum())} of {len(long_)} prompts. The estimated stretch of the product "
          f"itself (not only the per-loop rate) is also smaller after 24 loops in "
          f"{int((long_.log_stretch < short.log_stretch).sum())} of {len(long_)}. It is below 1 after 24 loops in "
          f"{int((long_.log_stretch < 0).sum())} prompts.",
          f"- Rank correlation between the two rates, prompts reliable at both: "
          f"{rank_corr(both[DEPTHS_TO[0]].to_numpy(), both[DEPTHS_TO[1]].to_numpy()):.2f} (n={len(both)})."]
    L.append(f"- Benefit Y (all {len(long_)} prompts): {int((long_.y > 0).sum())} positive, "
             f"{int((long_.y < 0).sum())} negative. The prompts with a positive rate over 24 loops have "
             + ", ".join(f"Y = {r.y:.3f} ({f})" for f, r in long_[long_.rate > 0].iterrows()) + ".")
    for end in DEPTHS_TO:
        g = sens[sens.end_depth == end]
        full = g[g.omitted_family == "none"].iloc[0]
        loo = g[g.omitted_family != "none"].spearman.dropna()
        every = assoc[assoc.end_depth == end]
        extra = ""
        if len(every) != int(full.n):
            extra = (f" With the unconverged rows put back (n={len(every)}, a sensitivity only): "
                     f"{rank_corr(every.rate.to_numpy(), every.y.to_numpy()):.2f}.")
        L.append(f"- Loops 8 to {end}: rank correlation with Y {full.spearman:.2f} (n={int(full.n)}); leaving out "
                 f"one family at a time gives {loo.min():.2f} to {loo.max():.2f}. With random pairing, 5% of cases "
                 f"exceed {null_threshold(int(full.n)):.2f} in size.{extra}")
    rhos = sens[sens.omitted_family == "none"].spearman.abs()
    limit = min(null_threshold(int(n)) for n in sens[sens.omitted_family == "none"].n)
    if rhos.max() < limit:
        L.append("- Both correlations are inside the range that random pairing produces. Their size, and at "
                 "8 loops even their sign, should not be read as a finding.")
    L += ["- What so few prompts can show: a very strong monotone link, if present, would tend to stand out. What "
          "they cannot show: a weak or moderate link, or the absence of a link. One prompt per family, one seed.",
          "- The rates need the states of the later loops (up to loop 16 or 32), so they are not available "
          "at loop 8. They describe what happened; they are not forecast inputs.", ""]
    return L


def p1_reading(p1: pd.DataFrame) -> list[str]:
    size = p1.run_key.str.extract(r":w=([^:]+):")[0].astype(float).abs()
    out = []
    for w in sorted(size.unique(), reverse=True):
        d = p1[size == w]
        def span(v: pd.Series) -> str:
            low, high = f"{v.min():.3f}", f"{v.max():.3f}"
            return low if low == high else f"{v.max():.2f} to {v.min():.2f} (depending on x0)"

        first, last = d[d.horizon == 1].rate, d[d.horizon == 50].rate
        lim = d.limit_rate.iloc[0]
        positive = d[d.rate > 0].horizon
        upto = f" It stays positive up to T = {int(positive.max())}." if len(positive) else ""
        out.append(f"- Scalar, |w| = {w:g}: rate {span(first)} at T = 1 and {span(last)} at T = 50; "
                   f"limit {lim:.3f}.{upto}")
    return out


# ---------------------------------------------------------------- tables

def md_table(df: pd.DataFrame) -> str:
    def cell(v) -> str:
        if isinstance(v, (float, np.floating)):
            if np.isneginf(v):
                return "-inf"
            return "n/a" if np.isnan(v) else f"{v:.4g}"
        return str(v)
    head = "| " + " | ".join(df.columns) + " |"
    rule = "|" + "---|" * len(df.columns)
    body = ["| " + " | ".join(cell(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join([head, rule] + body)


def p1_table(p1: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for key, d in p1.groupby("run_key", sort=False):
        at = d.set_index("horizon")
        rows.append({"run": key, "T=1": at.rate[1], "T=5": at.rate[5], "T=10": at.rate[10],
                     "T=50": at.rate[50], "limit": at.limit_rate[1], "status": at.stretch_status[50]})
    return pd.DataFrame(rows)


def p2_table(p2: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for key, d in p2.groupby("run_key", sort=False):
        at = d.set_index("horizon")
        peak = d.loc[d.log_stretch.idxmax()]
        rows.append({"run": key, "T=1": at.rate[1], "T=10": at.rate[10], "T=60": at.rate[60],
                     "origin log radius": at.limit_rate[1], "peak gain": float(np.exp(peak.log_stretch)),
                     "at T": int(peak.horizon), "orbit size rate T=3": at.observed_rate[3],
                     "orbit size rate T=60": at.observed_rate[60]})
    return pd.DataFrame(rows)


def run_id(paths: list[str]) -> str:
    h = hashlib.sha256(Path(__file__).read_bytes())
    for p in paths:
        h.update((ROOT / p).read_bytes())
    return "P5E-" + h.hexdigest()[:12]


def write_summary(math_only: bool, inputs: list[str], p1: pd.DataFrame, p2: pd.DataFrame,
                  model: Optional[pd.DataFrame], assoc: Optional[pd.DataFrame],
                  sens: Optional[pd.DataFrame], reason: str, checks: dict) -> None:
    command = "./run.sh python src/extensions/P5E/run.py" + (" --math-only" if math_only else "")
    L: list[str] = []
    L += ["# P5E: when do small changes grow or shrink?", ""]
    if assoc is None:
        L += [f"**Status: PARTIAL.** The model part is not available. {reason} "
              "Only statements about the scalar and two-dimensional maps are made here.", ""]
    L += ["## Question", "",
          "- Over a chosen window of steps, is the most stretched small change larger or smaller at the end?",
          "- The **finite-time rate** is `lambda(s,T) = log(largest singular value of J_{s+T-1}...J_s) / T`.",
          "- `J_t` is the **Jacobian**: the matrix that carries a small change across step t.",
          "- Units are natural-log units per step (per loop). Positive: at least one direction grew over the window.",
          "- A positive finite-time rate describes its window only. It says nothing by itself about the long run.", "",
          "## Derivation", "",
          "**Scalar map** `x_{t+1} = tanh(w x_t)` (derived).",
          "- `J_t = w (1 - x_{t+1}^2)`. By the chain rule the T-step derivative is the product of the `J_t`.",
          "- So `lambda(0,T) = (1/T) sum_{t<T} log|w (1 - x_{t+1}^2)|`. Logs are added; factors are not multiplied first.",
          "- The orbit tends to a fixed point or 2-cycle, so the average tends to the log of its per-step multiplier size.",
          "- `|w| <= 1`: limit `log|w|`. `|w| > 1`, `x0 != 0`: limit `log(|w|(1-a^2))` with `a = tanh(|w| a) > 0`.",
          "- `w = 0` is **zero stretch**: the factor is exactly 0 and the rate is -inf. This differs from **unavailable**.",
          "- At `w = 1` the multiplier is 1. There `x_t^2` falls like `3/(2t)`, so the rate tends to 0, eventually like `-(3/2) log(T)/T`. "
          "That form is reached very late (from x0 = 0.01 it is far off even at T = 10^6). No saved run uses w = 1.",
          "",
          "**Two-dimensional maps** `h_{t+1} = tanh(W h_t)` (derived).",
          "- `J_t = diag(1 - h_{t+1}^2) W`, so saved states are enough to rebuild every product.",
          "- Near the origin the product is close to `W^T`.",
          "- Contraction `W = 0.5 I`: `W^T = 0.5^T I`, so the rate near 0 tends to `log 0.5`.",
          "- Nonnormal `W`: `|W^T| = 0.7^(T-1) (T + sqrt(T^2 + 0.49))`. Its rate is positive for small T and tends to `log 0.7` slowly (the extra term is about `log(2T/0.7)/T`).",
          "- Quarter-turn, start on an axis: the slope is 1 across the axis, so a sideways change grows by exactly 1.2 per step.",
          "",
          "**Huginn** (design).",
          "- Product of the last-token Jacobians from loop 8 to 16 and to 32, earlier tokens held on the reference path.",
          "- Rate = log of the recorded largest singular value divided by 8 or 24.",
          "- The largest singular values of single loops are never multiplied together: that only bounds the product norm from above.",
          "- This is not the full-prefix estimate.",
          "- **Benefit** `Y = NLL(8) - NLL(32)`, where NLL(k) is the negative log-likelihood (the prediction "
          "loss, in nats) after k loops. Positive Y means 24 more loops helped.", "",
          "## Reproduction command", "", "```", command, "```", "",
          "- Full analysis: `./run.sh python src/extensions/P5E/run.py`.", "",
          "## Inputs and scope", ""]
    L += [f"- `{p}` (sha256 {hashlib.sha256((ROOT / p).read_bytes()).hexdigest()[:12]})" for p in inputs]
    L += ["- Scalar and 2-D statements are about those maps only.",
          "- The model part is **exploratory**: added after the analysis plan was fixed and after the test data were opened.",
          "- Model part scope: test split, seed 11, last-token block, one prompt in each of 12 families.", "",
          "## Run ID and environment", "",
          f"- Run ID: `{run_id(inputs)}` (hash of the script and inputs).",
          f"- Python {platform.python_version()}, numpy {np.__version__}, pandas {pd.__version__}, "
          f"scipy {scipy.__version__}, matplotlib {matplotlib.__version__}.", "",
          "## Measurements", "",
          "**Scalar map**, rate from step 0 (nats per step). Numerical observations.", "",
          md_table(p1_table(p1)), "",
          "**Two-dimensional maps.** `peak gain` is the largest product norm over T = 1..60.",
          "`orbit size rate` is `log(|h_T| / |h_0|)/T`: how the one saved orbit actually moves.", "",
          md_table(p2_table(p2)), ""]
    q = p2[p2.system == "P2_quarter_turn"]
    lo_q, hi_q = f"{q.rate.min():.4f}", f"{q.rate.max():.4f}"
    q_text = f"equals {lo_q} at every T" if lo_q == hi_q else f"stays between {lo_q} and {hi_q}"
    grid = "; ".join(f"T = {g['T']}: {g['negative']} of {g['n']} negative, median {g['median']:.2f}"
                     for g in quarter_turn_grid())
    n2 = p2[(p2.system == "P2_nonnormal") & (p2.rate > 0)]
    L += ["Reading (numerical observations):",
          *p1_reading(p1),
          f"- Nonnormal: the largest-direction rate is positive up to T = {int(n2.horizon.max()) if len(n2) else 0} "
          "although both eigenvalues are 0.7. Temporary growth is not long-run instability.",
          f"- Quarter-turn, axis starts only: the rate {q_text} (log 1.2 = {np.log(1.2):.4f}) "
          "while the size of the orbit's state levels off (the orbit approaches a 4-cycle). "
          "The largest direction is not the direction the orbit moves in.",
          "- Quarter-turn, other starts: the axis-start value does not carry over. Over the grid starts saved in "
          f"`dynamics.csv` the largest-direction rate is mostly negative ({grid}).",
          "- Contraction: in every direction the per-step factor is at most 0.5, so every small change at least halves.", "",
          "**Huginn**", ""]
    if assoc is None:
        L += [f"Not available. {reason} No model rate and no association is reported.", ""]
    else:
        counts = []
        for end, g in model.groupby("end_depth"):
            ok = g[g.eligible]
            counts.append({"loops": f"8 to {end}", "rows": len(g), "reliable": len(ok),
                           "not converged": int((~g.converged.astype(bool)).sum()),
                           "invalid": int((g.stretch_status == "unavailable").sum()),
                           "zero stretch": int((g.stretch_status == "zero_stretch").sum()),
                           "median rate": ok.rate.median(), "min": ok.rate.min(), "max": ok.rate.max(),
                           "positive": int((ok.rate > 0).sum())})
        L += [md_table(pd.DataFrame(counts)), "",
              "All rows, reliable or not:", "",
              md_table(assoc[["family", "prompt", "horizon", "rate", "y", "residual", "iterations",
                              "converged", "status"]]), "",
              "Rank correlation (Spearman) of rate with benefit Y, reliable rows. Exploratory.", ""]
        rows = []
        for end, g in sens.groupby("end_depth"):
            full = g[g.omitted_family == "none"].iloc[0]
            loo = g[g.omitted_family != "none"].spearman.dropna()
            rows.append({"loops": f"8 to {end}", "n": int(full.n), "rank correlation": full.spearman,
                         "leave one family out, min": loo.min(), "max": loo.max(),
                         "rate constant": bool(full.rate_constant), "Y constant": bool(full.y_constant)})
        ok = assoc[assoc.status == "included"]
        L += [md_table(pd.DataFrame(rows)), "",
              f"- Benefit Y is positive in {int((ok[ok.end_depth == 32].y > 0).sum())} of "
              f"{int((ok.end_depth == 32).sum())} reliable prompts at horizon 24.", ""]
        L += model_reading(assoc, sens)
    L += ["## Numerical tolerance or uncertainty", "",
          "- Scalar and 2-D: double precision; agreement figures are listed under Self-checks.",
          "- Model: single precision on the GPU. For products, power iteration stops when the estimate changes by less "
          "than 1e-3 (relative) twice in a row, at most 25 iterations (protocol 7.4). This is what `converged` means.",
          "- The residual `|J^T u - s v| / s` is a separate diagnostic (zero for an exact singular pair). It is in "
          "`rates.csv`. A small change between iterations does not guarantee that the largest singular value was found.",
          "- Derived: in exact arithmetic `|J v|` with a unit vector v cannot exceed the largest singular value. "
          "So the model rates are lower estimates, apart from rounding. A positive sign is the firmer of the two.",
          *negative_margin(assoc),
          "- Model rank correlations rest on at most 12 prompts, one per family. No interval or p-value is claimed.", "",
          "## Self-checks", "",
          "Run by the writer's own script. They are not an independent verification.", ""]
    L += [f"- {k}: {v}" for k, v in checks.items()]
    L += ["", "## Limitations", "",
          "- A finite-time rate describes one window along one path. It does not give a limit or show long-run behavior.",
          "- The largest-direction rate is a worst case. A given change, or the orbit itself, may shrink.",
          "- Model rates describe the last token with earlier tokens fixed, not the whole prefix.",
          "- Both rates (loops 8 to 16 and 8 to 32) use states that do not exist at loop 8. They are not forecasting "
          "features and are kept out of P5F and the primary predictors.",
          "- 12 prompts, one seed. Exploratory.", "",
          "## Candidate claim for the paper", ""]
    if assoc is None:
        L += ["For the nonnormal two-dimensional map, the largest finite-time rate is positive over short windows "
              "although both eigenvalues are 0.7, and it becomes negative over long ones. So a positive finite-time "
              "rate shows growth over its window only (a statement about this map, not about the language model)."]
    else:
        ok = assoc[assoc.status == "included"]
        a, b = (ok[ok.end_depth == d] for d in DEPTHS_TO)
        r8, r24 = (sens[(sens.end_depth == d) & (sens.omitted_family == "none")].spearman.iloc[0] for d in DEPTHS_TO)
        short = assoc[assoc.end_depth == DEPTHS_TO[0]]
        unconverged = short[~short.converged.astype(bool)]
        sign = "also positive" if (unconverged.rate > 0).all() else "not all positive"
        L += ["Along the last-token path of 12 test prompts (one per family), the finite-time rate over loops 8 to "
              f"16 was positive in {int((a.rate > 0).sum())} of {len(a)} reliable estimates ({len(unconverged)} of "
              f"{len(short)} did not converge; their estimates were {sign}), but over loops 8 to 32 "
              f"it was positive in only {int((b.rate > 0).sum())} of {len(b)}. Neither rate showed a clear rank "
              f"association with the benefit of 24 more loops ({r8:.2f}, n={len(a)}; {r24:.2f}, n={len(b)}).",
              "",
              "Caveat: exploratory (added after the analysis plan was fixed and the held-out data were opened); "
              "lower estimates from power iteration; earlier tokens held fixed; not available at loop 8; too few "
              "prompts to rule out a weak or moderate association."]
    L += ["", "## Changes after independent verification", "",
          "Report: `outputs/extensions/P5E/review/verifier_report.md` (verdict: pass after fixes). "
          "Items by its numbers:", "",
          "1. SHOULD FIX, done. The quarter-turn value is now stated for axis starts only, in the text and on "
          "figure page 2; the grid-start result is added.",
          "2. SHOULD FIX, done. Y is defined under Derivation.",
          "3. SHOULD FIX, done. The scalar rate at T = 50 is now a range, not the mean of the runs.",
          "4. SHOULD FIX, done. The candidate claim states the unconverged estimates.",
          "5. OPTIONAL, done. The smallest factor is given to two decimals.",
          "6. OPTIONAL, done. The quarter-turn rate is stated as one value at every T.",
          "7. OPTIONAL, done. The w = 1 form is described as eventual.", "",
          "These are changes of wording and rounding, plus the grid-start counts. The CSV tables are built as "
          "before. The run ID changed because the script changed."]
    (OUT / "summary.md").write_text("\n".join(L) + "\n")


# ---------------------------------------------------------------- main

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--math-only", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    SCRATCH.mkdir(parents=True, exist_ok=True)

    checks: dict = {}
    p1 = p1_rates(checks)
    p2 = p2_rates(checks)
    inputs = list(P1_FILES.values()) + [GAIN, DYN]

    model = assoc = sens = None
    reason = (f"This was a --math-only run; {JAC} "
              + ("exists but was not read." if (ROOT / JAC).exists() else "did not exist yet."))
    if not args.math_only:
        q, reason = product_rows(ROOT / JAC, "test", N_PROMPTS_TEST)
        if q is not None and not (ROOT / FORECAST).exists():
            q, reason = None, "forecast.csv does not exist."
        if q is None:
            print(f"MODEL PART SKIPPED: {reason} association.csv is not written.")
        else:
            model = model_rates(q, checks)
            assoc = associate(model, ROOT / FORECAST, "test", checks)
            # eligibility in rates.csv also reflects a failed join
            bad = assoc.set_index(["run_key", "end_depth"]).status
            model["eligible"] = [bad.loc[(r.run_key, r.end_depth)] == "included"
                                 for r in model.itertuples()]
            sens = sensitivity(assoc)
            inputs += [JAC, FORECAST]

    stale = OUT / "association.csv"
    if assoc is None and stale.exists():
        stale.replace(SCRATCH / "association_previous.csv")

    rates = pd.concat([d for d in (p1, p2, model) if d is not None], ignore_index=True)
    rates = rates.reindex(columns=COLUMNS)
    if rates.duplicated(["system", "run_key", "end_depth"]).any():
        raise SystemExit("rates.csv row identities are not unique")
    checks["Row identities (system, run_key, end_depth) unique"] = f"yes, {len(rates)} rows"
    rates.to_csv(OUT / "rates.csv", index=False)
    if assoc is not None:
        assoc.to_csv(OUT / "association.csv", index=False)
        sens.to_csv(OUT / "sensitivity.csv", index=False)

    with PdfPages(OUT / "figure.pdf", metadata={"CreationDate": None}) as pdf:
        page_p1(pdf, p1)
        page_p2(pdf, p2)
        page_model(pdf, assoc, sens, reason,
                   "EXPLORATORY: finite-time rate against benefit of more loops\n"
                   "(added after the analysis plan was fixed and test data opened)")

    write_summary(args.math_only, inputs, p1, p2, model, assoc, sens, reason, checks)
    print(f"run id {run_id(inputs)}")
    for k, v in checks.items():
        print(f"{k}: {v}")


if __name__ == "__main__":
    main()
