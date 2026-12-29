"""P6 geometry analysis of the recurrent model's last-position state.

A trace is the state of one (prompt, seed) after loops 1..64, an array (64, 5280).

1. PCA of the training states (all loops, all training traces), and variance captured
   on training and held-out traces.
2. How well the first k components reproduce original-space distances on held-out traces.
3. SVD of unit-normalised state changes (loops 9..32): agreement between seeds, against
   random subspaces and on held-out traces.
4. Predictive check (the only part that uses outcomes): do the first 10 PCA coordinates
   of the loop-8 state improve the ridge forecast of experiment A?
5. Figures, a JSON summary and a long-format CSV.

Run from the project root:
  ./run.sh python work/P6/geometry/geometry.py --split dev
  ./run.sh python work/P6/geometry/geometry.py --split test   (only after the freeze)
(or src/p6/geometry.py after the move).  Under work/ the outputs go to work/P6/geometry/out/,
otherwise to outputs/P6/.  With --split dev every file name gets the suffix _dev.
"""
from __future__ import annotations

import argparse
import json
import resource
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from scipy.spatial.distance import pdist  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402

SCRIPT = Path(__file__).resolve()
ROOT = next(p for p in SCRIPT.parents if (p / "PROJECT_PLAN.md").is_file())
sys.dont_write_bytecode = True  # importing src/p5 must not write into the project
sys.path.insert(0, str(ROOT / "src"))
from p5 import data  # noqa: E402
from p5.exp_a_forecast import ALPHAS, CONF, STATE, family_bootstrap, fit_blocks, label_mae, select, table  # noqa: E402

# ---- frozen settings ----
SEED = 227
N_LOOPS, WIDTH = 64, 5280
N_COMPONENTS = 50
VARIANCE_K = (1, 2, 3, 5, 10, 20, 50)
DISTANCE_K = (2, 10, 50)
RATIO_LOOPS = (1, 2, 4, 8, 16, 32, 48)
ALL_POINT_K = (2, 10)
BETWEEN_LOOP, BETWEEN_SEED = 32, 11
CHANGE_LOOPS = (9, 32)             # first and last loop t of the changes H_t - H_(t-1)
SUBSPACE_K = 10
N_RANDOM = 20
REFERENCE_SEED = 11
SPECTRUM_K = (1, 2, 5, 10)
FORECAST_DEPTH = 8
N_PC_FEATURES = 10
N_BOOT, BOOT_SEED = 2000, 227      # the defaults of family_bootstrap, passed explicitly
PAIRS_PER_FAMILY = 2
TRAJECTORY_SEED = 11
FIGSIZE = (9.0, 6.5)

Key = tuple  # (prompt, seed)


def load_traces(split: str) -> tuple[list[Key], np.ndarray]:
    """All traces of a split as keys and one float32 array (traces, 64, 5280)."""
    pr = data.prompts()
    pairs = sorted(pr[pr.split == split].pair.unique())
    raw = data.states(pairs, (split,))
    keys = sorted(raw)
    arr = np.empty((len(keys), N_LOOPS, WIDTH), dtype=np.float32)
    for i, k in enumerate(keys):
        arr[i] = raw.pop(k)
    assert np.isfinite(arr).all(), f"non-finite states in {split}"
    return keys, arr


def project(arr: np.ndarray, mean: np.ndarray, comps: np.ndarray) -> np.ndarray:
    """PCA coordinates (traces, 64, n_components)."""
    out = np.empty((len(arr), N_LOOPS, len(comps)), dtype=np.float64)
    for i, h in enumerate(arr):
        out[i] = (h - mean) @ comps.T
    return out


def centred_energy(arr: np.ndarray, mean: np.ndarray) -> float:
    return float(sum(np.square((h - mean).astype(np.float64)).sum() for h in arr))


def variance_shares(z: np.ndarray, total: float) -> np.ndarray:
    """Cumulative share of the energy around the training mean, for 1..n components."""
    return np.cumsum(np.square(z).sum(axis=(0, 1))) / total


def distance_to_final(arr: np.ndarray) -> np.ndarray:
    """|H_t - H_64| for every trace and loop, shape (traces, 64)."""
    return np.stack([np.linalg.norm((h - h[-1]).astype(np.float64), axis=1) for h in arr])


def unit_changes(arr: np.ndarray) -> tuple[np.ndarray, int]:
    """Unit-length changes of loops CHANGE_LOOPS, (traces * n, 5280), and the number of zero changes."""
    a, b = CHANGE_LOOPS
    d = (arr[:, a - 1:b] - arr[:, a - 2:b - 1]).reshape(-1, WIDTH)
    norm = np.linalg.norm(d.astype(np.float64), axis=1)
    keep = norm > 0
    d = d[keep] / norm[keep, None].astype(np.float32)
    return d, int((~keep).sum())


def overlap(a: np.ndarray, b: np.ndarray) -> float:
    """||A^T B||_F^2 / k for matrices with k orthonormal columns."""
    return float(np.square(a.astype(np.float64).T @ b.astype(np.float64)).sum() / a.shape[1])


def energy_share(d: np.ndarray, basis: np.ndarray) -> float:
    return float(np.square((d @ basis.astype(np.float32)).astype(np.float64)).sum()
                 / np.square(d, dtype=np.float64).sum())


def pc_table(keys: list[Key], z: np.ndarray) -> pd.DataFrame:
    cols = [f"pc{i + 1}" for i in range(N_PC_FEATURES)]
    df = pd.DataFrame(z[:, FORECAST_DEPTH - 1, :N_PC_FEATURES], columns=cols)
    df["prompt"] = [k[0] for k in keys]
    df["seed"] = [k[1] for k in keys]
    return df


def forecast(split: str, coords: dict) -> dict:
    """Do the PCA coordinates of the depth-8 state improve the primary forecast of experiment A?
    The margin-and-entropy model and the state block are fitted exactly as in experiment A, with its
    development-chosen penalties.  The ten PCA coordinates form a third block, fitted to the residuals
    with its own penalty, so a large penalty leaves the experiment-A forecast untouched."""
    pcs = pd.concat([pc_table(*coords[s]) for s in coords], ignore_index=True)
    pc_cols = [f"pc{i + 1}" for i in range(N_PC_FEATURES)]

    def rows(splits: tuple) -> pd.DataFrame:
        t = table(splits)
        out = t.merge(pcs, on=["prompt", "seed"], how="left", validate="one_to_one")
        assert not out[pc_cols].isna().any().any()
        return out

    tv = rows(("train", "dev"))
    train, dev = tv[tv.split == "train"], tv[tv.split == "dev"]
    ev = (dev if split == "dev" else rows((split,))).copy()
    base = select(train, dev)["alphas"]                      # the penalties of experiment A, recomputed
    grid = {a: float(np.abs(fit_blocks(train, [CONF, STATE, pc_cols], [base["conf"], base["state"], a])(dev) - dev.y).mean())
            for a in ALPHAS}
    a_pc = float(min(ALPHAS, key=lambda a: (grid[a], -a)))
    ev["err state"] = np.abs(fit_blocks(train, [CONF, STATE], [base["conf"], base["state"]])(ev) - ev.y)
    ev["err state + pcs"] = np.abs(fit_blocks(train, [CONF, STATE, pc_cols], [base["conf"], base["state"], a_pc])(ev) - ev.y)

    def diff(x: pd.DataFrame) -> float:
        return float(x["err state"].mean() - x["err state + pcs"].mean())

    lo, hi = family_bootstrap(ev, diff, n=N_BOOT, seed=BOOT_SEED)
    res = {"mean absolute error of state": float(ev["err state"].mean()),
           "mean absolute error of state plus pcs": float(ev["err state + pcs"].mean()),
           "error reduction from pcs (positive means they help)": diff(ev),
           "95 percent interval of the reduction": [lo, hi],
           "label": label_mae(diff(ev), lo, hi),
           "chosen penalties": {"conf": base["conf"], "state block": base["state"], "pca block": a_pc},
           "dev mean absolute error by penalty of the pca block": {str(a): v for a, v in grid.items()},
           "number of pca features": N_PC_FEATURES,
           "training rows": int(len(train)), "penalty selection rows": int(len(dev)),
           "held-out rows": int(len(ev)), "held-out families": int(ev.family.nunique()),
           "bootstrap": {"resamples": N_BOOT, "unit": "template family", "seed": BOOT_SEED}}
    if split == "dev":
        res["note"] = ("The penalty is chosen and evaluated on the same dev rows, "
                       "so the dev errors are optimistic.")
    return res


# ---- figures ----
def new_axes(title: str, xlabel: str, ylabel: str) -> tuple:
    fig, ax = plt.subplots(figsize=FIGSIZE, layout="constrained")
    ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
    ax.grid(True, alpha=0.3)
    return fig, ax


def loop_axis(ax: plt.Axes) -> None:
    ax.set_xscale("log", base=2)
    ticks = [1, 2, 4, 8, 16, 32, 64]
    ax.set_xticks(ticks, [str(t) for t in ticks])


def figures(path: Path, split: str, shares: dict, keys: list, z: np.ndarray, orig: np.ndarray,
            ratios: dict, seed_pairs: dict, rand: list) -> None:
    pr = data.prompts().set_index("prompt")
    loops = np.arange(1, N_LOOPS + 1)
    with PdfPages(path, metadata={"CreationDate": None}) as pdf:
        def save(fig: plt.Figure) -> None:
            pdf.savefig(fig)
            plt.close(fig)

        fig, ax = new_axes("Variance explained by principal components",
                           "number of components", "share of variance around the training mean")
        n = np.arange(1, N_COMPONENTS + 1)
        for name, s in shares.items():
            ax.plot(n, s, marker="o", ms=3, label=name)
        ax.set_xscale("log")
        ax.set_xticks(VARIANCE_K, [str(k) for k in VARIANCE_K])
        ax.set_ylim(0, 1.02)
        ax.legend()
        save(fig)

        fig, ax = new_axes(f"Held-out ({split}) state paths in the first two components, seed {TRAJECTORY_SEED}",
                           "component 1", "component 2")
        fams = sorted(pr[pr.split == split].family.unique())
        cmap = plt.get_cmap("tab10" if len(fams) <= 10 else "tab20")
        step = 1 if len(fams) <= 10 else 2  # tab20: take the dark shades first
        colors = [cmap(i * step) if i * step < 20 else cmap((i * step) % 20 + 1) for i in range(len(fams))]
        handles = []
        index = {k: i for i, k in enumerate(keys)}
        for f, c in zip(fams, colors):
            fp = pr[pr.family == f]
            chosen = sorted(fp.pair.unique())[:PAIRS_PER_FAMILY]
            for q in fp[fp.pair.isin(chosen)].index:
                x = z[index[(q, TRAJECTORY_SEED)], :, :2]
                ax.plot(x[:, 0], x[:, 1], color=c, lw=0.7, alpha=0.8)
                ax.plot(*x[0], "o", ms=6, mfc="none", mec=c)
                ax.plot(*x[7], "s", ms=5, color=c)
                ax.plot(*x[-1], "o", ms=6, color=c)
            handles.append(Line2D([], [], color=c, lw=2, label=str(f)))
        for marker, fill, text in (("o", "none", "loop 1"), ("s", "black", "loop 8"), ("o", "black", "loop 64")):
            handles.append(Line2D([], [], ls="", marker=marker, mfc=fill, mec="black", label=text))
        ax.legend(handles=handles, loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=8)
        save(fig)

        fig, ax = new_axes(f"Component 1 against loop, held-out ({split}) traces, all seeds",
                           "loop (log scale)", "component 1")
        ax.plot(loops, z[:, :, 0].T, color="tab:blue", lw=0.5, alpha=0.15)
        ax.plot(loops, np.median(z[:, :, 0], axis=0), color="black", lw=2.5, label="median")
        ax.plot([], [], color="tab:blue", lw=0.8, label="single trace")
        loop_axis(ax)
        ax.legend()
        save(fig)

        fig, ax = new_axes("Distance to the final state: projected divided by original",
                           "loop (log scale)", "ratio (median and interquartile band)")
        for k, r in ratios.items():
            q25, q50, q75 = np.nanpercentile(r, [25, 50, 75], axis=0)
            line, = ax.plot(loops[:-1], q50, label=f"first {k} components")
            ax.fill_between(loops[:-1], q25, q75, color=line.get_color(), alpha=0.2)
        loop_axis(ax)
        ax.set_ylim(0, 1.02)
        ax.legend()
        save(fig)

        fig, ax = new_axes(f"Convergence: distance to the loop-64 state, held-out ({split}) traces",
                           "loop (log scale)", "distance in the original space (log scale)")
        q05, q50, q95 = np.percentile(orig[:, :-1], [5, 50, 95], axis=0)
        ax.plot(loops[:-1], q50, color="tab:blue", label="median")
        ax.fill_between(loops[:-1], q05, q95, color="tab:blue", alpha=0.2, label="5th to 95th percentile")
        ax.set_yscale("log")
        loop_axis(ax)
        ax.legend()
        save(fig)

        fig, ax = new_axes("Agreement of state-change subspaces between seeds (10 directions)",
                           "pair of seeds", "overlap (1 = same subspace)")
        bars = ax.bar(list(seed_pairs), list(seed_pairs.values()), color="tab:blue", label="pair of seeds")
        ax.bar_label(bars, fmt="%.3f")
        ax.axhline(np.mean(rand), color="black", ls="--", label=f"random subspaces, mean {np.mean(rand):.4f}")
        ax.axhline(np.max(rand), color="tab:red", ls=":", label=f"random subspaces, maximum {np.max(rand):.4f}")
        ax.set_ylim(0, 1.1)
        ax.legend()
        save(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--split", choices=("dev", "test"), required=True)
    split = ap.parse_args().split
    start = time.monotonic()
    data.check((split,))
    under_work = "work" in SCRIPT.relative_to(ROOT).parts
    out_dir = ROOT / "work" / "P6" / "geometry" / "out" if under_work else ROOT / "outputs" / "P6"
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = "" if split == "test" else "_dev"
    rows: list[tuple] = []

    def rec(section: str, quantity: str, k, value) -> None:
        rows.append((section, quantity, k, float(value)))

    # ---- 1. PCA ----
    train_keys, train = load_traces("train")
    print("training traces", train.shape, flush=True)
    seeds_train = np.array([k[1] for k in train_keys])
    changes = {s: unit_changes(train[seeds_train == s]) for s in data.SEEDS}
    x = train.reshape(-1, WIDTH)  # a view; centred in place here, so train is not reused raw
    mean = x.mean(axis=0, dtype=np.float64).astype(np.float32)
    x -= mean
    total_train = float(sum(np.square(x[i:i + 4000], dtype=np.float64).sum() for i in range(0, len(x), 4000)))
    pca = PCA(n_components=N_COMPONENTS, svd_solver="randomized", random_state=SEED).fit(x)  # copy=False would overwrite x
    comps = pca.components_.astype(np.float32)
    x -= pca.mean_.astype(np.float32)  # rounding-size remainder of the centring
    z_train = np.concatenate([(x[i:i + 4000] @ comps.T).astype(np.float64) for i in range(0, len(x), 4000)])
    z_train = z_train.reshape(len(train_keys), N_LOOPS, N_COMPONENTS)
    mean = mean + pca.mean_.astype(np.float32)
    del x, train
    orth_error = float(np.abs(comps.astype(np.float64) @ comps.T.astype(np.float64) - np.eye(N_COMPONENTS)).max())
    assert orth_error < 1e-4, orth_error

    coords = {"train": (train_keys, z_train)}
    keys, held = load_traces(split)
    print("held-out traces", held.shape, flush=True)
    z = project(held, mean, comps)
    coords[split] = (keys, z)
    if split != "dev":  # the penalty of the forecast is chosen on dev
        dev_keys, dev_arr = load_traces("dev")
        coords["dev"] = (dev_keys, project(dev_arr, mean, comps))
        del dev_arr

    shares = {"training": variance_shares(z_train, total_train),
              f"held-out ({split})": variance_shares(z, centred_energy(held, mean))}
    sk_share = np.cumsum(pca.explained_variance_ratio_)
    assert np.allclose(shares["training"], sk_share, rtol=1e-2), (shares["training"][-1], sk_share[-1])
    variance = {}
    for name, s in zip(("training", "held-out"), shares.values()):
        variance[name] = {str(k): float(s[k - 1]) for k in VARIANCE_K}
        for k in VARIANCE_K:
            rec("pca", f"share of {name} variance", k, s[k - 1])

    # ---- 2. original-space check ----
    orig = distance_to_final(held)
    proj = {k: np.linalg.norm(z[:, :, :k] - z[:, -1:, :k], axis=2) for k in DISTANCE_K}
    excess = max(float((proj[k] - orig).max()) for k in DISTANCE_K)
    assert excess <= 1e-4 * orig.max(), f"projected distance exceeds the original by {excess}"
    nonzero = orig[:, :-1] > 0
    ratios = {k: np.where(nonzero, proj[k][:, :-1] / np.where(nonzero, orig[:, :-1], 1), np.nan)
              for k in DISTANCE_K}
    ratio_by_loop = {str(k): {str(t): float(np.nanmedian(r[:, t - 1])) for t in RATIO_LOOPS}
                     for k, r in ratios.items()}
    for k, by_loop in ratio_by_loop.items():
        for t, v in by_loop.items():
            rec("distance check", f"median projected/original ratio at loop {t}", int(k), v)
    for t in RATIO_LOOPS:
        rec("distance check", "median original distance to final state", t, np.median(orig[:, t - 1]))
    rho_all = {}
    for k in ALL_POINT_K:
        rho_all[str(k)] = float(spearmanr(orig[:, :-1].ravel(), proj[k][:, :-1].ravel()).statistic)
        rec("distance check", "spearman, distance to final, all trace and loop points", k, rho_all[str(k)])
    sel = np.array([k[1] == BETWEEN_SEED for k in keys])
    between_orig = pdist(held[sel, BETWEEN_LOOP - 1].astype(np.float64))
    rho_between = {}
    for k in DISTANCE_K:
        rho_between[str(k)] = float(spearmanr(between_orig, pdist(z[sel, BETWEEN_LOOP - 1, :k])).statistic)
        rec("distance check", f"spearman, distances between prompts at loop {BETWEEN_LOOP}", k, rho_between[str(k)])

    # ---- 3. SVD of state changes ----
    bases, zero_changes = {}, {}
    for s, (d, nz) in changes.items():
        assert len(d) + nz == int((seeds_train == s).sum()) * (CHANGE_LOOPS[1] - CHANGE_LOOPS[0] + 1)
        _, _, vt = np.linalg.svd(d, full_matrices=False)
        bases[s] = vt[:SUBSPACE_K].T.copy()
        zero_changes[str(s)] = nz
        print(f"seed {s}: change matrix {d.shape}", flush=True)
        assert abs(overlap(bases[s], bases[s]) - 1) < 1e-4
    seeds = data.SEEDS
    seed_pairs = {f"{a} and {b}": overlap(bases[a], bases[b])
                  for i, a in enumerate(seeds) for b in seeds[i + 1:]}
    rng = np.random.default_rng(SEED)
    randoms = [np.linalg.qr(rng.standard_normal((WIDTH, SUBSPACE_K)))[0] for _ in range(N_RANDOM)]
    ref = bases[REFERENCE_SEED]
    rand_overlap = [overlap(ref, r) for r in randoms]
    d_held, zero_held = unit_changes(held)
    captured = energy_share(d_held, ref)
    captured_random = float(np.mean([energy_share(d_held, r) for r in randoms]))
    pca_overlap = overlap(ref, comps[:SUBSPACE_K].T)

    pooled = np.concatenate([changes[s][0] for s in seeds])
    gram = np.zeros((WIDTH, WIDTH))
    for i in range(0, len(pooled), 2000):
        c = pooled[i:i + 2000].astype(np.float64)
        gram += c.T @ c
    ev = np.linalg.eigvalsh(gram)[::-1]
    spectrum = {str(k): float(ev[:k].sum() / np.trace(gram)) for k in SPECTRUM_K}
    print("pooled change matrix", pooled.shape, flush=True)

    for name, v in seed_pairs.items():
        rec("state changes", f"overlap between seeds {name}", SUBSPACE_K, v)
    rec("state changes", "overlap with random subspaces, mean", SUBSPACE_K, np.mean(rand_overlap))
    rec("state changes", "overlap with random subspaces, maximum", SUBSPACE_K, np.max(rand_overlap))
    rec("state changes", "share of held-out change energy, training seed 11 subspace", SUBSPACE_K, captured)
    rec("state changes", "share of held-out change energy, random subspaces (mean)", SUBSPACE_K, captured_random)
    rec("state changes", "overlap with first principal components", SUBSPACE_K, pca_overlap)
    for k, v in spectrum.items():
        rec("state changes", "share of training change energy, pooled seeds", int(k), v)

    # ---- 4. predictive check ----
    pred = forecast(split, coords)
    for name in ("mean absolute error of state", "mean absolute error of state plus pcs",
                 "error reduction from pcs (positive means they help)"):
        rec("forecast", name, N_PC_FEATURES, pred[name])
    rec("forecast", "95 percent interval, lower", N_PC_FEATURES, pred["95 percent interval of the reduction"][0])
    rec("forecast", "95 percent interval, upper", N_PC_FEATURES, pred["95 percent interval of the reduction"][1])

    # ---- 5 and 6. figures and files ----
    figures(out_dir / f"geometry{suffix}.pdf", split, shares, keys, z, orig, ratios, seed_pairs, rand_overlap)
    summary = {
        "held-out split": split,
        "counts": {"training traces": len(train_keys), "training states": len(train_keys) * N_LOOPS,
                   "held-out traces": len(keys), "state width": WIDTH, "loops": N_LOOPS,
                   f"prompts compared at loop {BETWEEN_LOOP}": int(sel.sum()),
                   "training changes per seed": {str(s): len(changes[s][0]) for s in seeds},
                   "held-out changes": len(d_held),
                   "zero-length changes dropped": {"training": zero_changes, "held-out": zero_held},
                   "undefined distance ratios (original distance zero)": int((~nonzero).sum())},
        "settings": {"random seed": SEED, "principal components": N_COMPONENTS, "pca solver": "randomized",
                     "change loops": list(CHANGE_LOOPS), "subspace dimension": SUBSPACE_K,
                     "random subspaces": N_RANDOM, "reference seed": REFERENCE_SEED,
                     "forecast state depth": FORECAST_DEPTH, "pca features": N_PC_FEATURES,
                     "penalty grid": list(ALPHAS), "trajectory figure seed": TRAJECTORY_SEED,
                     "trajectory figure pairs per family": PAIRS_PER_FAMILY},
        "checks": {"largest deviation of components from orthonormal": orth_error,
                   "largest excess of projected over original distance": excess},
        "variance explained by number of components": variance,
        "median projected over original distance to final state, by components then loop": ratio_by_loop,
        "median original distance to final state by loop":
            {str(t): float(np.median(orig[:, t - 1])) for t in RATIO_LOOPS},
        "spearman of original and projected distance to final state": rho_all,
        f"spearman of original and projected distances between prompts at loop {BETWEEN_LOOP}": rho_between,
        "state changes": {
            "overlap between seeds": seed_pairs,
            "overlap of seed 11 subspace with random subspaces":
                {"mean": float(np.mean(rand_overlap)), "maximum": float(np.max(rand_overlap))},
            "share of held-out change energy in the training seed 11 subspace": captured,
            "share of held-out change energy in a random subspace (mean)": captured_random,
            "overlap of seed 11 subspace with the first 10 principal components": pca_overlap,
            "share of training change energy by number of singular directions, pooled seeds": spectrum},
        "predictive check": pred,
    }
    (out_dir / f"geometry_summary{suffix}.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    pd.DataFrame(rows, columns=["section", "quantity", "k_or_loop", "value"]).to_csv(
        out_dir / f"geometry_tables{suffix}.csv", index=False, float_format="%.9g", lineterminator="\n")
    shown = {k: v for k, v in summary.items() if k != "predictive check"}
    print(json.dumps(shown, indent=1))
    print(json.dumps({k: v for k, v in pred.items() if k != "dev mean absolute error by penalty"}, indent=1))
    print("wrote", out_dir)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak_gb = peak / (1e9 if sys.platform == "darwin" else 1e6)  # bytes on macOS, KiB on Linux
    print(f"run time {time.monotonic() - start:.0f} s, peak memory {peak_gb:.1f} GB")


if __name__ == "__main__":
    main()
