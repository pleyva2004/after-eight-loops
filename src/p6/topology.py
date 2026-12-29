"""Persistent homology (H0, H1) of the 64-loop state paths (phase P6, topology).

Question: do the traces contain an H1 feature (a closed curve: a cycle of period >= 3, or
persistent circling) that stands out from Gaussian noise of the same mean and covariance?
No outcome tables are read.

Run from the project root:
    ./run.sh python work/P6/topology/topology.py --split dev
    ./run.sh python src/p6/topology.py --split test      (after the freeze, once moved)

Writes persistence.csv, topology_summary.json and topology.pdf (with --split dev the names
get _dev) to work/P6/topology/out/ while under work/, and to outputs/P6/ otherwise.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from ripser import ripser
from scipy.spatial.distance import pdist, squareform
from sklearn.decomposition import PCA


def find_root(start: Path) -> Path:
    for folder in start.resolve().parents:
        if (folder / "PROJECT_PLAN.md").is_file():
            return folder
    raise SystemExit("PROJECT_PLAN.md not found above the script")


ROOT = find_root(Path(__file__))
sys.path.insert(0, str(ROOT / "src"))
from p5 import data  # noqa: E402

# ---------------------------------------------------------------- frozen settings
N_LOOPS = 64
WIDTH = 5280
SEEDS = (11, 23, 47)
CALIBRATION_SEED = 227
NULL_SEED = 227
LATE_NULL_SEED = 100227
N_NULL = 20
NULL_PERCENTILE = 95               # reported for reference only
# A trace "stands out" if its largest loop exceeds the largest loop of all N_NULL null clouds.
# If the trace were just another draw from the null, that would happen with probability 1 / (N_NULL + 1).
RESOLUTION_FACTOR = 10             # late window: the cloud must be this many times wider than float16 rounding
N_BOOT, BOOT_SEED = 2000, 227      # family bootstrap for the share of traces standing out
STEP_RESOLUTION_FACTOR = 3         # the back-and-forth index is trusted if the last step is this many times the rounding scale
ALTERNATION_FLAG = -0.8            # an index below this counts as alternating between two places
N_TOP = 3
CIRCLE_NOISE = 0.02
PCA_COMPONENTS = 10
PCA_SEED = 227
LATE_RATIO_FLAG = 0.5
# variant -> (loop numbers kept, scale)
VARIANTS: dict[str, tuple[np.ndarray, str]] = {
    "full": (np.arange(1, 65), "diameter"),
    "every2": (np.arange(2, 65, 2), "diameter"),
    "from9": (np.arange(9, 65), "diameter"),
    "median": (np.arange(1, 65), "median"),
    "from33": (np.arange(33, 65), "diameter"),
    "pca10": (np.arange(1, 65), "diameter"),
}
NULL_SEEDS = {"full": NULL_SEED, "from33": LATE_NULL_SEED}
CSV_COLUMNS = ["kind", "variant", "split", "prompt", "seed", "name", "homology_dim",
               "rank", "birth", "death", "persistence", "n_points"]
BLUE, ORANGE, AQUA, VIOLET = "#257de0", "#f47230", "#00b894", "#6a4ce2"
INK, GREY = "#191919", "#8a8a8a"


# ---------------------------------------------------------------- pipeline
def analyse(points: np.ndarray, scale: str = "diameter") -> dict:
    """Rips persistence of one cloud, in units of its diameter or median pairwise distance."""
    d = pdist(np.asarray(points, dtype=np.float64))
    unit = d.max() if scale == "diameter" else np.median(d)
    if not unit > 0:
        raise SystemExit(f"degenerate cloud: {scale} distance is {unit}")
    h0, h1 = ripser(squareform(d / unit), distance_matrix=True, maxdim=1)["dgms"]
    h0 = h0[np.isfinite(h0[:, 1])]
    h0 = h0[np.argsort(-h0[:, 1], kind="stable")]
    pers = h1[:, 1] - h1[:, 0]
    order = np.argsort(-pers, kind="stable")
    return {"h0": h0, "h1": h1[order], "h0_top": h0[:N_TOP], "h1_top": h1[order][:N_TOP],
            "n_h1": int(len(h1)), "max_h1": float(pers.max()) if len(h1) else 0.0}


def null_max_h1(points: np.ndarray, seed: int) -> np.ndarray:
    """max_h1 of Gaussian clouds with the mean and (expected) covariance of `points`."""
    n = len(points)
    mean = points.mean(axis=0)
    centred = points - mean
    rng = np.random.default_rng(seed)
    return np.array([analyse(mean + rng.standard_normal((n, n)) @ centred / np.sqrt(n - 1))["max_h1"]
                     for _ in range(N_NULL)])


# ---------------------------------------------------------------- calibration
def calibration_clouds() -> dict[str, np.ndarray]:
    rng = np.random.default_rng(CALIBRATION_SEED)
    basis = np.linalg.qr(rng.standard_normal((WIDTH, 2)))[0]  # orthonormal columns

    angle = 2 * np.pi * np.arange(N_LOOPS) / N_LOOPS
    circle = np.c_[np.cos(angle), np.sin(angle)] + CIRCLE_NOISE * rng.standard_normal((N_LOOPS, 2))

    def iterate(w: np.ndarray) -> np.ndarray:
        path = [np.array([0.9, 0.9])]
        for _ in range(N_LOOPS - 1):
            path.append(np.tanh(w @ path[-1]))
        return np.array(path)

    t = np.arange(N_LOOPS)
    spiral = (0.9 ** t)[:, None] * np.c_[np.cos(0.5 * t), np.sin(0.5 * t)]
    flat = {"circle": circle,
            "contraction": iterate(np.array([[0.5, 0.0], [0.0, 0.5]])),
            "spiral": spiral,
            "period4": iterate(np.array([[0.0, -1.2], [1.2, 0.0]]))}
    return {name: xy @ basis.T for name, xy in flat.items()}


EXPECTED = {
    "circle": "about 0.8 (0.866 minus the point spacing, less with noise)",
    "contraction": "0 or tiny",
    "spiral": "no fixed value; size of a false loop",
    "period4": "0.29 = (sqrt2 - 1)/sqrt2 for four corner points alone",
}


# ---------------------------------------------------------------- summaries
def spread(values: list[float]) -> dict:
    a = np.asarray(values, dtype=float)
    if not a.size:
        return {"count": 0, "median": None, "p95": None, "max": None}
    return {"count": int(a.size), "median": float(np.median(a)),
            "p95": float(np.percentile(a, 95)), "max": float(a.max())}


def null_summary(traces: list[dict], variant: str) -> dict:
    if not traces:
        return {"count": 0}
    obs = [t["res"][variant]["max_h1"] for t in traces]
    nulls = np.concatenate([t["null"][variant] for t in traces])
    exceed = [t["exceeds"][variant] for t in traces]
    top = traces[int(np.argmax(obs))]
    # 95% interval of the share standing out, from 2,000 resamples of whole families
    fams = sorted({t["family"] for t in traces})
    by_fam = {f: [t["exceeds"][variant] for t in traces if t["family"] == f] for f in fams}
    rng = np.random.default_rng(BOOT_SEED)
    shares = [float(np.mean(np.concatenate([by_fam[fams[i]] for i in rng.integers(0, len(fams), len(fams))])))
              for _ in range(N_BOOT)]
    lo, hi = float(np.percentile(shares, 2.5)), float(np.percentile(shares, 97.5))
    chance = 1 / (N_NULL + 1)
    return {"count": len(traces),
            "share_ci95_over_families": [lo, hi],
            "expectation_no_loop_beyond_null": "contradicted" if lo > chance else "met",
            "n_exceeding_all_null_clouds": int(sum(exceed)),
            "share_exceeding_all_null_clouds": float(np.mean(exceed)),
            "share_expected_by_chance": 1 / (N_NULL + 1),
            "median_max_h1": float(np.median(obs)),
            "p95_max_h1": float(np.percentile(obs, 95)),
            "largest_max_h1": float(max(obs)),
            "largest_trace": {"prompt": top["prompt"], "seed": top["seed"]},
            "median_null_max_h1": float(np.median(nulls)),
            "p95_null_max_h1_all_clouds": float(np.percentile(nulls, 95)),
            "largest_null_max_h1": float(nulls.max())}


def ratio_summary(values: list[float]) -> dict:
    a = np.asarray(values, dtype=float)
    ok = a[np.isfinite(a)]
    if not ok.size:
        return {"count": int(a.size), "n_undefined": int(a.size)}
    return {"count": int(a.size), "n_undefined": int(a.size - ok.size),
            "median": float(np.median(ok)), "p5": float(np.percentile(ok, 5)),
            "p95": float(np.percentile(ok, 95)),
            "n_below_0.5": int((ok < LATE_RATIO_FLAG).sum())}


def groups(traces: list[dict]) -> dict[str, list[dict]]:
    return {"all": traces,
            "settling": [t for t in traces if t["settling"]],
            "non_settling": [t for t in traces if not t["settling"]]}


# ---------------------------------------------------------------- CSV
def row(kind: str, variant: str = "", split: str = "", prompt: str = "", seed: object = "",
        name: str = "", dim: object = "", rank: object = "", birth: object = "",
        death: object = "", pers: object = "", n: object = "") -> dict:
    return dict(zip(CSV_COLUMNS, [kind, variant, split, prompt, seed, name, dim, rank,
                                  birth, death, pers, n]))


def feature_rows(res: dict, **meta: object) -> list[dict]:
    out = []
    for dim, key in ((1, "h1_top"), (0, "h0_top")):
        for rank, (b, d) in enumerate(res[key], start=1):
            out.append(row(dim=dim, rank=rank, birth=float(b), death=float(d),
                           pers=float(d - b), **meta))
    return out


def csv_rows(traces: list[dict], cal: dict, split: str) -> list[dict]:
    rows: list[dict] = []
    for name, (res, n) in cal.items():
        meta = {"kind": "calibration", "variant": "full", "name": name, "n": n}
        rows += feature_rows(res, **meta)
        for key in ("max_h1", "n_h1"):
            rows.append(row("calibration", "full", name=f"{name}:{key}", dim=-1, pers=res[key], n=n))
    for t in traces:
        for variant, (loops, _) in VARIANTS.items():
            res, n = t["res"][variant], len(loops)
            meta = {"variant": variant, "split": split, "prompt": t["prompt"], "seed": t["seed"], "n": n}
            rows += feature_rows(res, kind="trace", **meta)
            summary = [("trace", "max_h1", res["max_h1"]), ("trace", "n_h1", res["n_h1"])]
            if variant in t["null"]:
                summary += [("null", "null_mean_max_h1", float(t["null"][variant].mean())),
                            ("null", "null_p95_max_h1",
                             float(np.percentile(t["null"][variant], NULL_PERCENTILE))),
                            ("null", "null_max_max_h1", float(t["null"][variant].max())),
                            ("trace", "exceeds_null", int(t["exceeds"][variant]))]
            if variant == "full":
                summary += [("trace", "late_ratio_2", t["late_ratio_2"]),
                            ("trace", "late_ratio_4", t["late_ratio_4"]),
                            ("trace", "settling", int(t["settling"])),
                            ("trace", "late_window_resolved", int(t["late_resolved"])),
                            ("trace", "alternation", t["alternation"]),
                            ("trace", "steps_resolved", int(t["steps_resolved"]))]
            for kind, name, value in summary:
                if isinstance(value, float) and not np.isfinite(value):
                    value = ""
                rows.append(row(kind, name=name, dim=-1, pers=value, **meta))
    return rows


# ---------------------------------------------------------------- figures
def diagram(ax: plt.Axes, res: dict, title: str) -> None:
    top = 1.05 * max(1.0, float(res["h0"][:, 1].max(initial=0)),
                     float(res["h1"][:, 1].max(initial=0)))
    ax.plot([0, top], [0, top], color=GREY, lw=1)
    ax.scatter(res["h0"][:, 0], res["h0"][:, 1], s=24, color=BLUE, label="H0 (pieces)")
    ax.scatter(res["h1"][:, 0], res["h1"][:, 1], s=34, color=ORANGE, marker="^",
               label="H1 (loops)", zorder=3)
    ax.set(xlim=(-0.04, top), ylim=(-0.02, top), title=title,
           xlabel="birth (diameters)", ylabel="death (diameters)")
    ax.set_aspect("equal")
    ax.legend(loc="lower right", fontsize=8, frameon=False)


def box_pair(ax: plt.Axes, traces: list[dict]) -> None:
    split_groups = groups(traces)
    for offset, key, colour, label in ((-0.19, "settling", BLUE, "settling"),
                                       (0.19, "non_settling", ORANGE, "non-settling")):
        members = split_groups[key]
        if not members:
            continue
        ax.boxplot([[t["res"][v]["max_h1"] for t in members] for v in VARIANTS],
                   positions=np.arange(len(VARIANTS)) + offset, widths=0.32, patch_artist=True,
                   manage_ticks=False, boxprops={"facecolor": colour, "alpha": 0.55},
                   medianprops={"color": INK}, flierprops={"markersize": 3, "markeredgecolor": colour})
        ax.plot([], [], "s", color=colour, label=f"{label} ({len(members)} traces)")
    ax.set_xticks(np.arange(len(VARIANTS)), list(VARIANTS))
    ax.legend(frameon=False)


def make_figures(path: Path, traces: list[dict], cal: dict, split: str) -> None:
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 10, "figure.facecolor": "white",
                         "axes.facecolor": "white", "axes.grid": True, "grid.alpha": 0.25})
    obs = np.array([t["res"]["full"]["max_h1"] for t in traces])
    with PdfPages(path, metadata={"CreationDate": None}) as pdf:
        def save(fig: plt.Figure) -> None:
            pdf.savefig(fig)
            plt.close(fig)

        titles = {"circle": "Noisy circle", "contraction": "Contracting path",
                  "spiral": "Spiral contraction", "period4": "Period-4 cycle"}
        fig, axes = plt.subplots(2, 2, figsize=(8.5, 9), layout="constrained")
        for ax, (name, (res, _)) in zip(axes.flat, cal.items()):
            diagram(ax, res, f"{titles[name]}: largest loop {res['max_h1']:.3f}")
        fig.suptitle("Persistence diagrams of the four calibration clouds")
        save(fig)

        largest = list(np.argsort(-obs, kind="stable")[:3])
        chosen = [(i, "largest loop") for i in largest] + [(i, "first in order") for i in range(3)]
        fig, axes = plt.subplots(3, 2, figsize=(8.5, 11), layout="constrained")
        for ax, (i, why) in zip(axes.T.flat, chosen):
            t = traces[i]
            diagram(ax, t["res"]["full"],
                    f"{t['prompt']} seed {t['seed']} ({why}): {t['res']['full']['max_h1']:.3f}")
        fig.suptitle(f"Six {split} traces (left: three largest loops; right: first three)")
        save(fig)

        nulls = np.concatenate([t["null"]["full"] for t in traces])
        fig, ax = plt.subplots(figsize=(8.5, 5.5), layout="constrained")
        upper = max(obs.max(), nulls.max(), max(r["max_h1"] for r, _ in cal.values()))
        bins = np.linspace(0, 1.05 * upper, 70)
        for values, colour, label in ((obs, BLUE, f"traces (n = {obs.size})"),
                                      (nulls, ORANGE, f"Gaussian null clouds (n = {nulls.size})")):
            ax.hist(values, bins=bins, color=colour, alpha=0.55, label=label,
                    weights=np.full(values.size, 1 / values.size))
        for (name, (res, _)), style, colour in zip(cal.items(), ("-", "--", ":", "-."),
                                                   (INK, GREY, VIOLET, AQUA)):
            ax.axvline(res["max_h1"], color=colour, ls=style, lw=2,
                       label=f"{titles[name]} ({res['max_h1']:.3f})")
        ax.set(xlabel="largest loop persistence, max_h1 (diameters)", ylabel="share of clouds",
               title=f"Largest loop per cloud, {split} traces against their Gaussian nulls")
        ax.legend(frameon=False)
        save(fig)

        fig, ax = plt.subplots(figsize=(8.5, 5.5), layout="constrained")
        box_pair(ax, traces)
        ax.set(xlabel="variant", ylabel="max_h1 (diameters; 'median' is in median distances)",
               title=f"Largest loop by variant, settling and non-settling {split} traces")
        save(fig)

        fig, axes = plt.subplots(2, 1, figsize=(8.5, 8), layout="constrained")
        for ax, key, colour, back in ((axes[0], "late_ratio_2", BLUE, 2), (axes[1], "late_ratio_4", AQUA, 4)):
            values = np.array([t[key] for t in traces])
            ax.hist(values[np.isfinite(values)], bins=50, color=colour)
            ax.axvline(LATE_RATIO_FLAG, color=INK, ls="--", label=f"r = {LATE_RATIO_FLAG}")
            ax.set(xlabel=f"r = |H64 - H{64 - back}| / |H64 - H63|", ylabel="traces",
                   title=f"Late-loop ratio r, {back} loops apart against 1 loop apart ({split})")
            ax.legend(frameon=False)
        save(fig)

        g = groups(traces)
        series = [([t["res"]["from33"]["max_h1"] for t in g["settling"]], BLUE, "settling traces"),
                  ([t["res"]["from33"]["max_h1"] for t in g["non_settling"]], ORANGE, "non-settling traces"),
                  (list(np.concatenate([t["null"]["from33"] for t in traces])), AQUA, "their null clouds")]
        fig, ax = plt.subplots(figsize=(8.5, 5.5), layout="constrained")
        for pos, (values, colour, _) in enumerate(series):
            if values:
                ax.boxplot([values], positions=[pos], widths=0.55, patch_artist=True, manage_ticks=False,
                           boxprops={"facecolor": colour, "alpha": 0.55}, medianprops={"color": INK},
                           flierprops={"markersize": 3, "markeredgecolor": colour})
        ax.set_xticks(range(3), [f"{label}\n(n = {len(v)})" for v, _, label in series])
        ax.set(ylabel="max_h1 (diameters of the late window)",
               title=f"Loops 33 to 64 only: largest loop, {split} traces and their Gaussian nulls")
        save(fig)


# ---------------------------------------------------------------- main
def fit_pca() -> PCA:
    pr = data.prompts()
    states = data.states(sorted(set(pr[pr.split == "train"].pair)), ("train",))
    x = np.concatenate([states[k] for k in sorted(states)]).astype(np.float32)
    print(f"PCA fit on {len(states)} training traces, {len(x)} states", flush=True)
    return PCA(n_components=PCA_COMPONENTS, svd_solver="randomized", random_state=PCA_SEED).fit(x)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--split", choices=("dev", "test"), required=True)
    split = parser.parse_args().split
    data.check((split,))
    start = time.time()

    under_work = "work" in Path(__file__).resolve().relative_to(ROOT).parts
    out = Path(__file__).resolve().parent / "out" if under_work else ROOT / "outputs" / "P6"
    out.mkdir(parents=True, exist_ok=True)
    suffix = "_dev" if split == "dev" else ""

    cal = {name: (analyse(cloud), len(cloud)) for name, cloud in calibration_clouds().items()}
    print("Calibration (max_h1):")
    for name, (res, _) in cal.items():
        print(f"  {name:12s} obtained {res['max_h1']:.4f} ({res['n_h1']} H1)  expected {EXPECTED[name]}")

    pr = data.prompts()
    states = data.states(sorted(set(pr[pr.split == split].pair)), (split,))
    family = dict(zip(pr.prompt, pr.family))
    steps = data.loops((split,)).pivot_table(index=["prompt", "seed"], columns="t", values="step")
    settle_ratio = (steps[64] / steps[48]).to_dict()          # whole-prefix step at loop 64 over loop 48
    pca = fit_pca()
    traces: list[dict] = []
    for index, (prompt, seed) in enumerate(sorted(states)):
        h = states[(prompt, seed)].astype(np.float64)
        assert h.shape == (N_LOOPS, WIDTH) and np.isfinite(h).all(), (prompt, seed)
        projected = pca.transform(h.astype(np.float32)).astype(np.float64)
        last = np.linalg.norm(h[63] - h[62])
        t: dict = {"prompt": prompt, "seed": seed, "family": family[prompt], "res": {}, "null": {}, "exceeds": {},
                   # the protocol's definition, from the single-precision steps recorded in P4 (not from
                   # the half-precision states, whose late differences are below their rounding)
                   "settling": bool(settle_ratio[(prompt, seed)] < 1),
                   "late_ratio_2": float(np.linalg.norm(h[63] - h[61]) / last) if last > 0 else float("nan"),
                   "late_ratio_4": float(np.linalg.norm(h[63] - h[59]) / last) if last > 0 else float("nan"),
                   # expected size of a one-loop step made by float16 rounding alone, if every
                   # entry's rounding error were independent
                   "rounding_step": float(np.sqrt((np.spacing(np.abs(h[63]).astype(np.float16))
                                                   .astype(np.float64) ** 2).sum() / 6)),
                   "last_step": float(last),
                   "late_diameter": float(pdist(h[32:]).max())}
        t["late_resolved"] = bool(t["late_diameter"] >= RESOLUTION_FACTOR * t["rounding_step"])
        # back-and-forth index: mean cosine between successive steps over the last eight loops
        # (-1 = the state alternates between two places); trusted only if the last step is above rounding
        d = h[56:64] - h[55:63]
        norms = np.linalg.norm(d, axis=1)
        t["alternation"] = float(np.mean([d[i] @ d[i + 1] / (norms[i] * norms[i + 1]) for i in range(len(d) - 1)])) \
            if (norms > 0).all() else float("nan")
        t["steps_resolved"] = bool(last >= STEP_RESOLUTION_FACTOR * t["rounding_step"])
        for variant, (loops, scale) in VARIANTS.items():
            cloud = (projected if variant == "pca10" else h)[loops - 1]
            t["res"][variant] = analyse(cloud, scale)
            if variant in NULL_SEEDS:
                t["null"][variant] = null_max_h1(cloud, NULL_SEEDS[variant] + index)
                t["exceeds"][variant] = bool(t["res"][variant]["max_h1"] > t["null"][variant].max())
        traces.append(t)
        if (index + 1) % 60 == 0:
            print(f"  {index + 1}/{len(states)} traces, {time.time() - start:.0f} s", flush=True)

    g = groups(traces)
    summary = {
        "split": split,
        "settings": {"n_loops": N_LOOPS, "seeds": SEEDS, "calibration_seed": CALIBRATION_SEED,
                     "null_seed": NULL_SEED, "late_null_seed": LATE_NULL_SEED, "n_null": N_NULL,
                     "null_percentile": NULL_PERCENTILE, "circle_noise": CIRCLE_NOISE,
                     "pca_components": PCA_COMPONENTS, "pca_seed": PCA_SEED,
                     "late_ratio_flag": LATE_RATIO_FLAG, "distance": "Euclidean",
                     "variants": {v: {"first_loop": int(x[0]), "n_points": len(x), "scale": s}
                                  for v, (x, s) in VARIANTS.items()},
                     "settling_rule": "step(64) / step(48) < 1, whole-prefix steps recorded in single precision by P4",
                     "exceeds_rule": "largest loop of the trace above the largest loop of all its null clouds",
                     "late_window_resolved_rule": f"late-window diameter at least {RESOLUTION_FACTOR} times the float16 rounding scale"},
        "counts": {"traces": len(traces), "prompts": len({t["prompt"] for t in traces}),
                   "settling": len(g["settling"]), "non_settling": len(g["non_settling"])},
        "calibration": {name: {"expected": EXPECTED[name], "max_h1": res["max_h1"], "n_h1": res["n_h1"],
                               "h1_top": res["h1_top"].tolist(), "h0_top_deaths": res["h0_top"][:, 1].tolist()}
                        for name, (res, _) in cal.items()},
        "main_null": {k: null_summary(v, "full") for k, v in g.items()},
        "by_seed": {str(s): {k: null_summary([t for t in v if t["seed"] == s], "full")
                             for k, v in g.items()} for s in SEEDS},
        "late_window_null": {k: null_summary(v, "from33") for k, v in g.items()},
        "late_window_null_resolved_only": {k: null_summary([t for t in v if t["late_resolved"]], "from33") for k, v in g.items()},
        "late_window_resolved_counts": {k: int(sum(t["late_resolved"] for t in v)) for k, v in g.items()},
        "variants_max_h1": {variant: {k: spread([t["res"][variant]["max_h1"] for t in v])
                                      for k, v in g.items()} for variant in VARIANTS},
        "late_ratio": {key: {k: ratio_summary([t[key] for t in v]) for k, v in g.items()}
                       for key in ("late_ratio_2", "late_ratio_4")},
        "alternation": {k: {"count": len(v), "with_resolved_steps": int(sum(t["steps_resolved"] for t in v)),
                            "median_index_resolved": (float(np.median([t["alternation"] for t in v if t["steps_resolved"]]))
                                                      if any(t["steps_resolved"] for t in v) else None),
                            "n_alternating_resolved": int(sum(t["steps_resolved"] and t["alternation"] < ALTERNATION_FLAG for t in v)),
                            "flag": ALTERNATION_FLAG, "step_resolution_factor": STEP_RESOLUTION_FACTOR}
                        for k, v in g.items()},
        "float16_rounding_check": {
            k: {"median_last_step": float(np.median([t["last_step"] for t in v])),
                "median_rounding_step_scale": float(np.median([t["rounding_step"] for t in v])),
                "median_late_window_diameter": float(np.median([t["late_diameter"] for t in v])),
                "n_late_diameter_below_3x_rounding_scale":
                    int(sum(t["late_diameter"] < 3 * t["rounding_step"] for t in v))}
            for k, v in g.items() if v},
    }

    ns = summary["alternation"]["non_settling"]
    share = ns["n_alternating_resolved"] / ns["with_resolved_steps"] if ns["with_resolved_steps"] else None
    summary["alternation"]["expectation_non_settling_runs_alternate"] = (
        "not testable" if share is None else ("met" if share >= 0.8 else ("contradicted" if share < 0.5 else "undecided")))
    rows = csv_rows(traces, cal, split)
    with (out / f"persistence{suffix}.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    (out / f"topology_summary{suffix}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    make_figures(out / f"topology{suffix}.pdf", traces, cal, split)

    print("counts:", summary["counts"], f"csv rows: {len(rows)}")
    for key in ("main_null", "late_window_null", "late_window_null_resolved_only", "late_window_resolved_counts", "alternation", "variants_max_h1", "late_ratio",
                "float16_rounding_check", "by_seed"):
        print(key, json.dumps(summary[key]))
    print(f"wrote {out} in {time.time() - start:.0f} s")


if __name__ == "__main__":
    main()
