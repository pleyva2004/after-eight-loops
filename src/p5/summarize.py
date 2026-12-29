"""P5: tables and figures for experiments A-D, computed from the saved result files.

Run from the project root:
  ./run.sh python src/p5/summarize.py --split dev     (development files, names ending in _dev)
  ./run.sh python src/p5/summarize.py --split test    (only after src/p5/freeze.py)
Writes outputs/P5/findings_tables[_dev].md, findings_numbers[_dev].json and figures[_dev].pdf.
Every number quoted in findings.md is taken from these files.

The thresholds below turn the expectations written in the protocol (outputs/P4/protocol.md,
section 7.10) into yes/no checks.  They were fixed before any test outcome was seen.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from p5 import data  # noqa: E402
from p5.exp_a_forecast import family_bootstrap  # noqa: E402

OUT = data.ROOT / "outputs" / "P5"
N_BOOT, SEED = 2000, 227
COLORS = {"1e-03": "#1b9e77", "1e-02": "#d95f02", "1e-01": "#7570b3"}
# thresholds of the expectations table
EIGEN_NEAR_ONE = 0.98            # a leading eigenvalue size at or above this counts as "near or above 1"
LINEAR_RATIO = (0.8, 1.25)       # observed / predicted growth inside this range counts as "close to the linear prediction"
FADE_SHARE = 0.10                # a patch "fades" if its effect at depth 32 is below this share of its effect at depth 8
PERSIST_SHARE = 0.50             # and "persists" if it is at least this share
MIN_IMMEDIATE_EFFECT = 0.05      # fading is judged only if the patch has at least this effect right after it is made
D_CONDITIONS = ["self", "random", "random_matched", "target", "target_sustained", "full"]


def ci(df, stat):
    lo, hi = family_bootstrap(df, stat, N_BOOT, SEED)
    return [float(lo), float(hi)]


def item_ci(x):
    rng = np.random.default_rng(SEED)
    m = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(N_BOOT)]
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def part_b(sfx):
    pb = pd.read_csv(OUT / f"perturbations{sfx}.csv")
    sham, real = pb[pb.direction == 0], pb[(pb.direction > 0) & pb.depth.isin([16, 32])]
    out = {"runs": int(real.groupby(["prompt", "seed"]).ngroups), "prompts": int(real.prompt.nunique()),
           "pairs": int(real.pair.nunique()), "families": int(real.family.nunique()),
           "sham_largest_distance": float(sham.distance.max()),
           "sham_largest_logit_change": float(sham.max_abs_logit_change.max()),
           "earlier_positions_largest_difference": float(pb.earlier_positions_max_abs_diff.max()),
           "failed_doses": int((pb[(pb.direction > 0) & (pb.depth == 8)].realized == 0).sum()), "by_size_and_depth": []}
    for (m, d), g in real.groupby(["magnitude", "depth"]):
        g = g.assign(la=np.log10(g.amplification))
        iv = [float(10 ** v) for v in ci(g, lambda x: x.la.mean())]
        out["by_size_and_depth"].append({
            "size": float(m), "depth": int(d), "n": int(len(g)),
            "realized_over_nominal_min": float((g.realized / m).min()), "realized_over_nominal_max": float((g.realized / m).max()),
            "geometric_mean_amplification": float(10 ** g.la.mean()), "ci95": iv,
            "shrinks": bool(iv[1] < 1), "grows": bool(iv[0] > 1),
            "amplification_min": float(g.amplification.min()), "amplification_max": float(g.amplification.max()),
            "share_recovered": float((g.amplification < 1).mean()),
            "flips": int(g.flip.sum()), "top_token_changes": int(g.top_changed.sum()),
            "largest_logit_change": float(g.max_abs_logit_change.max())})
    small = [r for r in out["by_size_and_depth"] if r["size"] == 1e-3 and r["depth"] == 32][0]
    out["expectation_small_perturbations_shrink_by_32"] = "met" if small["shrinks"] else ("contradicted" if small["grows"] else "undecided")
    return out, pb


def part_c(sfx, pb, split):
    jall = pd.read_csv(OUT / f"jacobians{sfx}.csv")
    jc = jall[jall.set == "fixed"]
    out = {"prompts": int(jc.prompt.nunique()), "precision": "float32", "sigma_max": [], "eigenvalue": [], "product": []}
    for (blk, d), g in jc[jc.quantity == "sigma_max"].groupby(["block", "depth_from"]):
        out["sigma_max"].append({"block": blk, "depth": int(d), "median": float(g.value.median()), "min": float(g.value.min()),
                                 "max": float(g.value.max()), "above_one": int((g.value > 1).sum()), "n": int(len(g)),
                                 "converged": int((g.converged.astype(str) == "True").sum()),
                                 "iterations_max": int(g.iterations.max()), "residual_max": float(g.residual.max())})
    ev = jc[(jc.quantity == "eigenvalue") & (jc.direction == "rank1")]
    for (blk, d), g in ev.groupby(["block", "depth_from"]):
        out["eigenvalue"].append({"block": blk, "depth": int(d), "largest_size_median": float(g.value.median()),
                                  "min": float(g.value.min()), "max": float(g.value.max()),
                                  "at_or_above_threshold": int((g.value >= EIGEN_NEAR_ONE).sum()),
                                  "n": int(len(g)), "converged": int((g.converged.astype(str) == "True").sum()),
                                  "residual_max": float(g.residual.astype(float).max())})
    for d, g in jc[jc.quantity == "sigma_max_product"].groupby("depth_to"):
        top = jc[(jc.quantity == "gain_of_top_direction") & (jc.depth_to == d)]
        out["product"].append({"from": 8, "to": int(d), "median": float(g.value.median()), "min": float(g.value.min()),
                               "max": float(g.value.max()), "above_one": int((g.value > 1).sum()), "n": int(len(g)),
                               "converged": int((g.converged.astype(str) == "True").sum()), "residual_max": float(g.residual.max()),
                               "gain_of_first_loop_top_direction_median": float(top.value.median())})
    fd = jc[jc.quantity == "fd_check"]
    out["finite_difference_check"] = {"n": int(len(fd)), "largest_relative_difference": float(fd.value.max()),
                                      "median": float(fd.value.median())}
    # predicted (linear) against observed growth of experiment B's perturbations
    pred = jc[jc.quantity == "predicted_amplification"].assign(direction=lambda x: x.direction.str[-1].astype(int))
    obs = pb[(pb.direction > 0) & (pb.seed == 11) & pb.depth.isin([16, 32])]
    m = obs.merge(pred[["prompt", "direction", "depth_to", "value"]].rename(columns={"depth_to": "depth", "value": "predicted"}),
                  on=["prompt", "direction", "depth"])
    m["ratio"] = m.amplification / m.predicted
    out["predicted_vs_observed"] = []
    for (mag, d), g in m.groupby(["magnitude", "depth"]):
        gm = float(10 ** np.log10(g.ratio).mean())
        out["predicted_vs_observed"].append({
            "size": float(mag), "depth": int(d), "n": int(len(g)),
            "geometric_mean_ratio_observed_over_predicted": gm,
            "inside_linear_range": bool(LINEAR_RATIO[0] <= gm <= LINEAR_RATIO[1]),
            "ratio_min": float(g.ratio.min()), "ratio_max": float(g.ratio.max()),
            "spearman": float(g.amplification.corr(g.predicted, method="spearman")),
            "predicted_median": float(g.predicted.median()), "observed_median": float(g.amplification.median())})
    # late contraction rate (median of the 31 ratios of successive steps in loops 33-64) against the largest eigenvalue of J_32
    lp = data.loops((split,))
    lp = lp[lp.seed == 11]
    wide = {c: lp.pivot_table(index="prompt", columns="t", values=c) for c in ("step", "step_last")}
    rate = []
    for pid in jc.prompt.unique():
        row = {"prompt": pid}
        for col, blk in (("step", "full"), ("step_last", "last")):
            s = wide[col].loc[pid]
            row[f"observed_{blk}"] = float(np.median(s.loc[34:64].to_numpy() / s.loc[33:63].to_numpy()))
            e = ev[(ev.prompt == pid) & (ev.block == blk) & (ev.depth_from == 32)]
            row[f"eigen_{blk}"] = float(e.value.iloc[0]) if len(e) else float("nan")
        row["step_ratio_64_over_48"] = float(wide["step"].loc[pid, 64] / wide["step"].loc[pid, 48])
        rate.append(row)
    rate = pd.DataFrame(rate)
    out["late_rate"] = {"per_prompt": rate.round(5).to_dict("records"),
                        "median_observed_full": float(rate.observed_full.median()), "median_eigen_full": float(rate.eigen_full.median()),
                        "median_observed_last": float(rate.observed_last.median()), "median_eigen_last": float(rate.eigen_last.median()),
                        "largest_abs_difference_full": float((rate.observed_full - rate.eigen_full).abs().max()),
                        "largest_abs_difference_last": float((rate.observed_last - rate.eigen_last).abs().max())}
    # the two ends of settling: does the leading eigenvalue tell them apart?
    ext = []
    for (tag, pid), g in jall[jall.set != "fixed"].groupby(["set", "prompt"]):
        row = {"set": tag, "prompt": pid, "family": g.family.iloc[0],
               "step_ratio_64_over_48": float(g[g.quantity == "step_ratio_64_over_48"].value.iloc[0])}
        for d in (32, 48):
            for blk in ("last", "full"):
                e1 = g[(g.quantity == "eigenvalue") & (g.direction == "rank1") & (g.block == blk) & (g.depth_from == d)]
                s1 = g[(g.quantity == "sigma_max") & (g.block == blk) & (g.depth_from == d)]
                row[f"eigen_{blk}_{d}"] = float(e1.value.iloc[0]) if len(e1) else float("nan")
                row[f"eigen_{blk}_{d}_converged"] = bool(len(e1) and str(e1.converged.iloc[0]) == "True")
                row[f"eigen_{blk}_{d}_note"] = str(e1.note.iloc[0]) if len(e1) else ""
                row[f"eigen_{blk}_{d}_residual"] = float(e1.residual.iloc[0]) if len(e1) else float("nan")
                row[f"sigma_{blk}_{d}"] = float(s1.value.iloc[0]) if len(s1) else float("nan")
        e2 = g[(g.quantity == "eigenvalue_two_loops") & (g.direction == "rank1")]
        for d in (32, 48):
            x = e2[e2.depth_from == d]
            row[f"eigen_two_loops_{d}"] = float(x.value.iloc[0]) if len(x) else float("nan")
        row["non_settling"] = bool(row["step_ratio_64_over_48"] >= 1)
        # the larger of the two leading eigenvalue sizes; a value from a run of the eigenvalue routine that did
        # not converge is used only if it is already at or above the threshold (a larger one cannot lower it)
        vals = [(row[f"eigen_full_{d}"], row[f"eigen_full_{d}_converged"]) for d in (32, 48)]
        if any(np.isfinite(v) and v >= EIGEN_NEAR_ONE for v, _ in vals):
            row["eigen_known"], row["eigen_at_or_above_threshold"] = True, True
        elif all(np.isfinite(v) and c for v, c in vals):
            row["eigen_known"], row["eigen_at_or_above_threshold"] = True, False
        else:
            row["eigen_known"], row["eigen_at_or_above_threshold"] = False, None
        ext.append(row)
    out["extremes"] = sorted(ext, key=lambda r: r["step_ratio_64_over_48"])
    known = [r for r in ext if r["eigen_known"]]
    agree, unknown = int(sum(r["non_settling"] == r["eigen_at_or_above_threshold"] for r in known)), len(ext) - len(known)
    out["extremes_agree"], out["extremes_n"], out["extremes_without_eigenvalue"] = agree, len(ext), unknown
    # met: holds in all but at most one run even if every unknown run failed; contradicted: holds in at most half
    # even if every unknown run held; otherwise undecided
    out["expectation_eigenvalue_tells_settling"] = (
        "not testable" if len(ext) < 2 else
        ("met" if agree >= len(ext) - 1 else ("contradicted" if agree + unknown <= len(ext) // 2 else "undecided")))
    # judged where the distances stay above the single-precision floor: size 1e-2 at both depths, size 1e-3 at depth 16
    judged = [r for r in out["predicted_vs_observed"] if (r["size"] == 1e-2) or (r["size"] == 1e-3 and r["depth"] == 16)]
    out["expectation_small_growth_is_linear"] = ("not testable" if len(judged) < 3 else
                                                 ("met" if all(r["inside_linear_range"] for r in judged) else "contradicted"))
    out["thresholds"] = {"eigen_near_one": EIGEN_NEAR_ONE, "linear_ratio": list(LINEAR_RATIO)}
    return out, jc, m


def part_settling(split):
    lp = data.loops((split,))
    w = lp.pivot_table(index=["family", "prompt", "seed"], columns="t", values=["step", "nll"])
    df = pd.DataFrame({"ratio": w["step"][64] / w["step"][48], "step64": w["step"][64],
                       "drift": (w["nll"][64] - w["nll"][32]).abs(), "y": w["nll"][8] - w["nll"][32]}).reset_index()
    df["non"] = (df.ratio >= 1).astype(int)
    out = {"runs": int(len(df)), "non_settling": int(df.non.sum()), "share_non_settling": float(df.non.mean()),
           "ci95": ci(df, lambda x: x.non.mean()),
           "by_seed": {int(k): int(v) for k, v in df.groupby("seed").non.sum().items()},
           "by_family": {k: int(v) for k, v in df.groupby("family").non.sum().items() if v},
           "step64_quantiles_5_50_95_max": [float(v) for v in df.step64.quantile([0.05, 0.5, 0.95, 1.0])],
           "ratio_quantiles_5_50_95_max": [float(v) for v in df.ratio.quantile([0.05, 0.5, 0.95, 1.0])]}
    groups = [g for _, g in df.groupby("family")]
    draws = np.random.default_rng(SEED).integers(0, len(groups), (N_BOOT, len(groups)))
    for col, name in (("drift", "abs_nll64_minus_nll32"), ("y", "outcome_y"), ("step64", "step64")):
        a, b = df[df.non == 1][col], df[df.non == 0][col]
        entry = {"non_settling_mean": float(a.mean()) if len(a) else None, "settling_mean": float(b.mean()) if len(b) else None}
        if len(a) and len(b):
            def diff(x, c=col):
                u, v = x[x.non == 1][c], x[x.non == 0][c]
                return u.mean() - v.mean() if len(u) and len(v) else np.nan
            # resamples in which one of the two groups is empty are left out
            vals = [v for v in (diff(pd.concat([groups[i] for i in idx])) for idx in draws) if np.isfinite(v)]
            entry.update({"difference": float(diff(df)), "ci95": [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))],
                          "resamples_with_both_groups": len(vals)})
        out[name] = entry
    return out


def part_d(sfx):
    dv = pd.read_csv(OUT / f"interventions{sfx}.csv")
    ct = pd.read_csv(OUT / f"intervention_controls{sfx}.csv")
    eff = lambda x: x["shift"].sum() / x["gap"].sum()                           # noqa: E731
    out = {"subspace": str(dv.subspace.iloc[0]), "pairs": int(dv.pair.nunique()),
           "rows_per_condition": int(len(dv[(dv.condition == "target") & (dv.depth == 32)])),
           "share_of_rows_with_negative_gap": float((dv[dv.condition == "unchanged"].gap < 0).mean()),
           "effects": [], "controls": []}
    for (c, d), g in dv.groupby(["condition", "depth"]):
        ok = g[g.clean_prefers_donor_answer == 0]
        out["effects"].append({"condition": c, "depth": int(d), "effect": float(eff(g)) if c != "unchanged" else 0.0,
                               "ci95": ci(g, eff) if c != "unchanged" else [0.0, 0.0],
                               "prefers_donor_answer": int(ok.prefers_donor_answer.sum()), "of_rows_clean_correct": int(len(ok)),
                               "two_candidate_accuracy": float((g.margin > 0).mean()), "top1_accuracy": float(g.top_is_target.mean()),
                               "top1_is_donor_answer": float(g.top_is_donor_answer.mean()),
                               "mean_nll_target": float(g.nll_target.mean()),
                               "largest_abs_shift": float(g["shift"].abs().max()),
                               "median_state_shift": float(g.state_shift.median())})
    e = {(r["condition"], r["depth"]): r["effect"] for r in out["effects"]}
    out["fade"] = {c: {"effect_depth8": e[(c, 8)], "effect_depth32": e[(c, 32)],
                       "share_remaining": e[(c, 32)] / e[(c, 8)] if e[(c, 8)] else float("nan")}
                   for c in ("target", "full", "target_sustained")}
    share = out["fade"]["target"]["share_remaining"]
    out["expectation_one_time_patch_fades"] = ("not testable" if out["fade"]["target"]["effect_depth8"] < MIN_IMMEDIATE_EFFECT else
                                               ("met" if share < FADE_SHARE else ("contradicted" if share >= PERSIST_SHARE else "undecided")))
    w = dv[dv.depth == 32].pivot_table(index=["family", "prompt", "seed"], columns="condition", values=["shift", "gap"])
    both = pd.DataFrame({"family": w.index.get_level_values("family"), "st": w[("shift", "target")].to_numpy(),
                         "sr": w[("shift", "random")].to_numpy(), "sm": w[("shift", "random_matched")].to_numpy(),
                         "gap": w[("gap", "target")].to_numpy()})
    for name, col in (("target_minus_random_depth32", "sr"), ("target_minus_random_matched_depth32", "sm")):
        diff = lambda x, c=col: (x.st.sum() - x[c].sum()) / x.gap.sum()         # noqa: E731
        lo, hi = ci(both, diff)
        out[name] = {"difference": float(diff(both)), "ci95": [lo, hi],
                     "label": "supported" if lo > 0 else ("unfavorable" if hi < 0 else "uncertain")}
    for (c, d), g in ct[ct.condition != "unchanged"].groupby(["condition", "depth"]):
        x = g.loss_change.to_numpy()
        out["controls"].append({"condition": c, "depth": int(d), "mean_loss_change": float(x.mean()), "ci95": item_ci(x),
                                "largest_abs_change": float(np.abs(x).max()), "items": int(len(x)),
                                "unchanged_mean_loss": float(g.loss_unchanged.mean())})
    out["thresholds"] = {"fade_share": FADE_SHARE, "persist_share": PERSIST_SHARE}
    return out, dv


def figures(sfx, split, by_depth, fc, jc, merged, D):
    with PdfPages(OUT / f"figures{sfx}.pdf") as pdf:
        def page(fig):
            fig.tight_layout()
            pdf.savefig(fig)
            plt.close(fig)

        fig, ax = plt.subplots(1, 2, figsize=(11, 4.6))
        ax[0].hist(fc.y, bins=40, color="#4c72b0")
        ax[0].axvline(0, color="k", lw=0.8)
        ax[0].set(xlabel="Y = NLL at depth 8 minus NLL at depth 32 (nats)", ylabel="rows (prompt x seed)",
                  title=f"A. Benefit of 24 more loops, {split} rows (n = {len(fc)})")
        lim = [min(fc.y.min(), fc.pred_state_fixed.min()), max(fc.y.max(), fc.pred_state_fixed.max())]
        ax[1].scatter(fc.pred_conf, fc.y, s=9, alpha=0.5, label="margin + entropy", color="#dd8452")
        ax[1].scatter(fc.pred_state_fixed, fc.y, s=9, alpha=0.5, label="+ state changes (fixed penalty 100)", color="#55a868")
        ax[1].plot(lim, lim, "k--", lw=0.8)
        ax[1].set(xlabel="predicted Y (nats)", ylabel="observed Y (nats)", title="A. Forecasts against outcomes")
        ax[1].legend(fontsize=8)
        page(fig)

        fig, ax = plt.subplots(1, 2, figsize=(11, 4.6))
        depth_rows = by_depth[by_depth.depth.astype(str).str.isdigit()]
        for name, c in (("two-candidate accuracy", "#4c72b0"), ("full-vocabulary top-1 accuracy", "#c44e52")):
            g = depth_rows[depth_rows.measure == name]
            ax[0].errorbar(g.depth.astype(int), g.value, yerr=[np.maximum(g.value - g.ci_low, 0), np.maximum(g.ci_high - g.value, 0)], marker="o", capsize=3, label=name, color=c)
        ax[0].set(xscale="log", xticks=[4, 8, 16, 32, 64], xticklabels=[4, 8, 16, 32, 64], xlabel="depth (loops)", ylabel="accuracy",
                  title=f"A. Accuracy by depth, {split} rows, 95% intervals")
        ax[0].legend()
        g = depth_rows[depth_rows.measure.str.startswith("mean negative")]
        ax[1].errorbar(g.depth.astype(int), g.value, yerr=[np.maximum(g.value - g.ci_low, 0), np.maximum(g.ci_high - g.value, 0)], marker="o", capsize=3, color="#333333")
        ax[1].set(xscale="log", xticks=[4, 8, 16, 32, 64], xticklabels=[4, 8, 16, 32, 64], xlabel="depth (loops)",
                  ylabel="mean NLL of the correct name (nats)", title="A. Loss by depth")
        for a in ax:
            a.minorticks_off()               # the log axis would add its own labels between the five depths
        page(fig)

        cv = pd.read_csv(OUT / f"perturbation_curves{sfx}.csv")
        fig, ax = plt.subplots(figsize=(9, 5.4))
        for m, g in cv.groupby("magnitude"):
            q = g.groupby("t").amplification.quantile([0.05, 0.5, 0.95]).unstack()
            c = COLORS[f"{m:.0e}"]
            ax.plot(q.index, q[0.5], color=c, label=f"size {m:g} (median)")
            ax.fill_between(q.index, q[0.05], q[0.95], color=c, alpha=0.18)
        ax.axhline(1, color="k", lw=0.8, ls="--")
        ax.set(yscale="log", xlabel="loop", ylabel="amplification (distance / initial size)",
               title=f"B. A perturbation made at loop 8, followed to loop 32 ({split}; bands: 5% to 95% of runs)")
        ax.legend()
        page(fig)

        fig, ax = plt.subplots(1, 2, figsize=(11, 4.6))
        s = jc[jc.quantity == "sigma_max"]
        e = jc[(jc.quantity == "eigenvalue") & (jc.direction == "rank1")]
        rng = np.random.default_rng(0)
        for i, (blk, mk) in enumerate((("last", "o"), ("full", "s"))):
            for d in (8, 16, 32):
                a, b = s[(s.block == blk) & (s.depth_from == d)].value, e[(e.block == blk) & (e.depth_from == d)].value
                x0 = {8: 0, 16: 1, 32: 2}[d] + 0.18 * (2 * i - 1)
                ax[0].scatter(x0 + rng.uniform(-0.05, 0.05, len(a)), a, marker=mk, s=18, color="#c44e52",
                              label=f"largest singular value, {blk}" if d == 8 else None)
                ax[0].scatter(x0 + rng.uniform(-0.05, 0.05, len(b)), b, marker=mk, s=18, color="#4c72b0",
                              label=f"largest eigenvalue size, {blk}" if d == 8 else None)
        ax[0].axhline(1, color="k", lw=0.8, ls="--")
        ax[0].set(yscale="log", xticks=[0, 1, 2], xticklabels=["depth 8", "depth 16", "depth 32"], ylabel="value",
                  title=f"C. One-loop Jacobian, {jc.prompt.nunique()} prompts ({split})")
        ax[0].legend(fontsize=7)
        for mag, g in merged.groupby("magnitude"):
            ax[1].scatter(g.predicted, g.amplification, s=16, color=COLORS[f"{mag:.0e}"], label=f"size {mag:g}", alpha=0.8)
        lim = [merged[["predicted", "amplification"]].min().min(), merged[["predicted", "amplification"]].max().max()]
        ax[1].plot(lim, lim, "k--", lw=0.8)
        ax[1].set(xscale="log", yscale="log", xlabel="predicted amplification (product of Jacobians)",
                  ylabel="observed amplification (experiment B)", title="C. Predicted against observed growth, depths 16 and 32")
        ax[1].legend()
        page(fig)

        fig, ax = plt.subplots(figsize=(10, 5.2))
        ef = pd.DataFrame(D["effects"])
        for i, d in enumerate((8, 16, 32)):
            g = ef[ef.depth == d].set_index("condition").loc[D_CONDITIONS]
            lo, hi = np.array([v[0] for v in g.ci95]), np.array([v[1] for v in g.ci95])
            ax.bar(np.arange(len(D_CONDITIONS)) + 0.26 * (i - 1), g.effect, 0.26,
                   yerr=[np.maximum(g.effect - lo, 0), np.maximum(hi - g.effect, 0)], capsize=2, label=f"depth {d}")
        ax.axhline(0, color="k", lw=0.8)
        ax.axhline(1, color="k", lw=0.8, ls="--")
        ax.set(xticks=range(len(D_CONDITIONS)),
               xticklabels=["self-patch", "random\nsubspace", "random,\nsame length", f"selected\n({D['subspace']})", "selected,\nsustained", "full state"],
               ylabel="effect (0 = no change, 1 = donor's behaviour)",
               title=f"D. Patching the depth-8 state from the matched donor ({split}; 95% intervals)")
        ax.legend()
        page(fig)
        settling_figure(pdf, split)


def settling_figure(pdf, split) -> None:
    """Step size by loop: the settling runs as a band, every non-settling run as its own line."""
    lp = data.loops((split,))
    w = lp.pivot_table(index=["prompt", "seed"], columns="t", values="step")
    non = (w[64] / w[48]) >= 1
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.6))
    q = w[~non].quantile([0.05, 0.5, 0.95])
    ax[0].fill_between(q.columns, q.loc[0.05], q.loc[0.95], color="#4c72b0", alpha=0.25, label="settling runs, 5% to 95%")
    ax[0].plot(q.columns, q.loc[0.5], color="#4c72b0", label=f"settling runs, median (n = {int((~non).sum())})")
    for i, (_, row) in enumerate(w[non].iterrows()):
        ax[0].plot(row.index, row.values, color="#c44e52", lw=0.7, alpha=0.7, label=f"non-settling runs (n = {int(non.sum())})" if i == 0 else None)
    ax[0].set(yscale="log", xlabel="loop", ylabel="relative step of the whole prefix state",
              title=f"Settling. Step size by loop ({split} runs)")
    ax[0].legend(fontsize=8)
    r = (w[64] / w[48]).clip(upper=3)
    ax[1].hist(r[~non], bins=40, color="#4c72b0", label="settling")
    ax[1].hist(r[non], bins=10, color="#c44e52", label="non-settling")
    ax[1].axvline(1, color="k", lw=0.8, ls="--")
    ax[1].set(xlabel="step at loop 64 divided by step at loop 48 (values above 3 shown at 3)", ylabel="runs",
              title="Settling. The ratio that defines the two groups")
    ax[1].legend()
    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=("dev", "test"), required=True)
    args = ap.parse_args()
    data.check((args.split,))
    sfx = "" if args.split == "test" else "_dev"
    A = json.loads((OUT / f"forecast_summary{sfx}.json").read_text(encoding="utf-8"))
    by_depth = pd.read_csv(OUT / f"forecast_by_depth{sfx}.csv")
    fc = pd.read_csv(OUT / f"forecast{sfx}.csv")
    B, pb = part_b(sfx)
    C, jc, merged = part_c(sfx, pb, args.split)
    D, _ = part_d(sfx)
    S = part_settling(args.split)
    numbers = {"split": args.split, "A": A, "B": B, "C": C, "D": D, "settling": S}
    (OUT / f"findings_numbers{sfx}.json").write_text(json.dumps(numbers, indent=2) + "\n", encoding="utf-8")
    figures(sfx, args.split, by_depth, fc, jc, merged, D)

    L = [f"# P5 tables ({args.split} split)", "",
         "Written by `src/p5/summarize.py` from the result files. Intervals are 95%, from 2,000 resamples of whole families unless stated.", ""]
    f3 = lambda v: "n/a" if v is None else f"{v:.3g}"                           # noqa: E731
    iv = lambda v: f"[{v[0]:.3g}, {v[1]:.3g}]"                                  # noqa: E731
    names = {"mean": "training mean", "conf": "margin and entropy", "state": "margin and entropy, then state features (primary)",
             "joint": "all features, one penalty (sensitivity)", "state_fixed": "state features at fixed penalty 100 (sensitivity)"}
    L += ["## A. Forecast", "", f"Penalties chosen on development rows: {A['alphas']}. Smallest effect of interest: {A['smallest_effect_of_interest']} nats.", "",
          "| Predictor | Mean absolute error (nats) |", "|---|---|"]
    L += [f"| {names[k]} | {A['mae'][k]:.5f} |" for k in names]
    if A["state_block_selected_at_largest_penalty"]:
        L += ["", "The development rows chose the largest penalty for the state block: no contribution of the state features was selected on development data. "
                  "The primary comparison below checks on test rows that the two forecasts are then practically the same."]
    L += ["", "| Comparison | Reduction in error (nats) | Interval | Verdict | Families with a reduction | Leave-one-family-out range |", "|---|---|---|---|---|---|"]
    for k, name in (("state_vs_conf", "state features added to margin and entropy (primary)"),
                    ("joint_vs_conf", "all features with one penalty, against margin and entropy (sensitivity)"),
                    ("state_fixed_vs_conf", "state features at fixed penalty 100, against margin and entropy (sensitivity)"),
                    ("conf_vs_mean", "margin and entropy against the training mean"),
                    ("state_vs_mean", "primary state predictor against the training mean")):
        c = A[k]
        L.append(f"| {name} | {c['reduction']:.5f} | [{c['ci95'][0]:.5f}, {c['ci95'][1]:.5f}] | {c['label']} | {c['families_with_positive_reduction']}/{c['families']} | "
                 f"{c['leave_one_family_out_range'][0]:.5f} to {c['leave_one_family_out_range'][1]:.5f} |")
    o = A["outcome"]
    L += ["", f"Outcome `Y`: mean {o['mean']:.4f}, standard deviation {o['sd']:.4f}, median {o['median']:.4f}, share positive {o['share_positive']:.3f}; {A['rows']} rows, {A['families']} families. "
              f"Largest difference between the primary state forecast and the margin-and-entropy forecast on any row: {A['largest_abs_difference_between_state_and_conf_forecasts']:.2e} nats.", "",
          "| Measure | Depth | Value | Interval | n | Events | Upper 95% bound if rows were independent |", "|---|---|---|---|---|---|---|"]
    for r in by_depth.itertuples():
        ev_, ub = ("" if pd.isna(r.events) else f"{int(r.events)}"), ("" if pd.isna(r.upper95_if_independent) else f"{r.upper95_if_independent:.4f}")
        L.append(f"| {r.measure} | {r.depth} | {r.value:.4f} | [{r.ci_low:.4f}, {r.ci_high:.4f}] | {r.n} | {ev_} | {ub} |")
    eh = A["early_horizon"]
    L += ["", f"Secondary, forecast from loop {eh['loop']} of `NLL({eh['loop']}) - NLL(32)` (mean {eh['outcome']['mean']:.4f}, share positive {eh['outcome']['share_positive']:.3f}): "
              f"error of the training mean {eh['mae']['mean']:.4f}, margin and entropy {eh['mae']['conf']:.4f}, with state features {eh['mae']['state']:.4f}. "
              f"Margin and entropy against the mean: {eh['conf_vs_mean']['reduction']:.4f}, interval {iv(eh['conf_vs_mean']['ci95'])}, {eh['conf_vs_mean']['label']}. "
              f"State features added: {eh['state_vs_conf']['reduction']:.4f}, interval {iv(eh['state_vs_conf']['ci95'])}, {eh['state_vs_conf']['label']}."]
    t = A["scalar_tanh"]
    L += ["", f"Scalar tanh update fitted on {t['training_transitions']} training transitions: w = {t['w']:.4f}, b = {t['b']:.4f}. "
              f"Preference at depth 8, quantiles 5/50/95%: " + ", ".join(f"{v:.4f}" for v in t["preference_at_depth8_quantiles_5_50_95"]) + ".", "",
          "| Horizon | Error of tanh update | Error of persistence | Reduction | Interval | Verdict |", "|---|---|---|---|---|---|"]
    for k, name in (("one_step", "one loop"), ("depth8_to_32", "depth 8 to 32")):
        L.append(f"| {name} | {t[k]['mae_tanh']:.5f} | {t[k]['mae_persistence']:.5f} | {t[k]['reduction']:.5f} | {iv(t[k]['ci95'])} | {t[k]['label']} |")

    L += ["", "## B. Perturbations", "",
          f"{B['runs']} runs ({B['prompts']} prompts, {B['pairs']} pairs, {B['families']} families), three directions each. Sham: largest distance {B['sham_largest_distance']:.3g}, largest logit change {B['sham_largest_logit_change']:.3g}. "
          f"Largest difference at earlier positions {B['earlier_positions_largest_difference']:.3g}. Failed doses: {B['failed_doses']}. "
          f"Expectation \"small perturbations shrink by depth 32\": {B['expectation_small_perturbations_shrink_by_32']}.", "",
          "| Size | Depth | n | Realised/nominal | Geometric mean amplification | Interval | Range | Share below 1 | Flips | Top token changed | Largest logit change |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in B["by_size_and_depth"]:
        L.append(f"| {r['size']:g} | {r['depth']} | {r['n']} | {r['realized_over_nominal_min']:.4f} to {r['realized_over_nominal_max']:.4f} | {f3(r['geometric_mean_amplification'])} | {iv(r['ci95'])} | "
                 f"{f3(r['amplification_min'])} to {f3(r['amplification_max'])} | {r['share_recovered']:.3f} | {r['flips']} | {r['top_token_changes']} | {f3(r['largest_logit_change'])} |")

    L += ["", "## C. Local derivative", "", f"{C['prompts']} prompts, seed 11, single precision. \"Near or above 1\" means at least {EIGEN_NEAR_ONE}.", "",
          "| Quantity | Block | Depth | Median | Range | Above 1 (singular) or near 1 (eigen) | Converged | Largest residual |", "|---|---|---|---|---|---|---|---|"]
    for r in C["sigma_max"]:
        L.append(f"| largest singular value | {r['block']} | {r['depth']} | {f3(r['median'])} | {f3(r['min'])} to {f3(r['max'])} | {r['above_one']}/{r['n']} | {r['converged']}/{r['n']} | {f3(r['residual_max'])} |")
    for r in C["eigenvalue"]:
        L.append(f"| largest eigenvalue size | {r['block']} | {r['depth']} | {r['largest_size_median']:.4f} | {r['min']:.4f} to {r['max']:.4f} | {r['at_or_above_threshold']}/{r['n']} | {r['converged']}/{r['n']} | {f3(r['residual_max'])} |")
    for r in C["product"]:
        L.append(f"| largest singular value of the product, loops {r['from']} to {r['to']} | last | | {f3(r['median'])} | {f3(r['min'])} to {f3(r['max'])} | {r['above_one']}/{r['n']} | {r['converged']}/{r['n']} | {f3(r['residual_max'])} |")
    fd, lr = C["finite_difference_check"], C["late_rate"]
    L += ["", f"Finite-difference check: {fd['n']} directional gains, largest relative difference {fd['largest_relative_difference']:.2e}, median {fd['median']:.2e}.", "",
          f"| Size | Depth | n | Observed/predicted (geometric mean) | Inside {LINEAR_RATIO[0]} to {LINEAR_RATIO[1]} | Range | Rank correlation |", "|---|---|---|---|---|---|---|"]
    for r in C["predicted_vs_observed"]:
        L.append(f"| {r['size']:g} | {r['depth']} | {r['n']} | {r['geometric_mean_ratio_observed_over_predicted']:.4f} | {'yes' if r['inside_linear_range'] else 'no'} | {r['ratio_min']:.4f} to {r['ratio_max']:.4f} | {r['spearman']:.3f} |")
    L += ["", f"Late contraction (median ratio of successive steps, loops 33 to 64) against the largest eigenvalue size of `J_32`: whole prefix, observed median {lr['median_observed_full']:.4f}, eigenvalue {lr['median_eigen_full']:.4f} "
              f"(largest difference over prompts {lr['largest_abs_difference_full']:.4f}); last position, observed {lr['median_observed_last']:.4f}, eigenvalue {lr['median_eigen_last']:.4f} "
              f"(largest difference {lr['largest_abs_difference_last']:.4f}).", "",
          "| Prompt | step(64)/step(48) | Observed late ratio, whole prefix | Largest eigenvalue size of J_32, full |", "|---|---|---|---|"]
    L += [f"| {r['prompt']} | {r['step_ratio_64_over_48']:.3f} | {r['observed_full']:.4f} | {r['eigen_full']:.4f} |" for r in lr["per_prompt"]]
    L += ["", f"Expectation \"for small sizes, growth follows the linear prediction\" (judged at size 0.01 at both depths and at size 0.001 at depth 16): {C['expectation_small_growth_is_linear']}.",
          "", f"Runs from the two ends of settling, chosen by rule. The eigenvalue rule (the larger of the leading eigenvalue sizes of `J_32` and `J_48`, full block, is at least {EIGEN_NEAR_ONE} exactly for the non-settling runs) "
              f"holds in {C['extremes_agree']} of {C['extremes_n']} ({C['extremes_without_eigenvalue']} without an eigenvalue): expectation {C['expectation_eigenvalue_tells_settling']}.", "",
          "| Run | Family | step(64)/step(48) | Leading eigenvalue size, J_32 full | its real and imaginary part | J_48 full | its real and imaginary part | Two loops from 32 | Two loops from 48 | J_32 last | Largest singular value, J_48 full |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    L += [f"| {r['prompt']} ({r['set'].replace('extreme_', '')}) | {r['family']} | {r['step_ratio_64_over_48']:.3f} | {r['eigen_full_32']:.4f} | {r['eigen_full_32_note']} | {r['eigen_full_48']:.4f} | {r['eigen_full_48_note']} | "
          f"{r['eigen_two_loops_32']:.4f} | {r['eigen_two_loops_48']:.4f} | {r['eigen_last_32']:.4f} | {f3(r['sigma_full_48'])} |" for r in C["extremes"]]

    L += ["", "## Settling", "",
          f"{S['non_settling']} of {S['runs']} runs are non-settling (share {S['share_non_settling']:.3f}, interval {iv(S['ci95'])}); counts by seed {S['by_seed']}; counts by family {S['by_family']}. "
          f"Step at loop 64, quantiles 5/50/95/max: " + ", ".join(f3(v) for v in S["step64_quantiles_5_50_95_max"]) + ".", "",
          "| Quantity | Non-settling mean | Settling mean | Difference | Interval |", "|---|---|---|---|---|"]
    for k, name in (("abs_nll64_minus_nll32", "abs(NLL(64) - NLL(32)) (nats)"), ("outcome_y", "outcome Y (nats)"), ("step64", "step at loop 64")):
        e = S[k]
        L.append(f"| {name} | {f3(e['non_settling_mean'])} | {f3(e['settling_mean'])} | " + (f"{f3(e['difference'])} | {iv(e['ci95'])} |" if "difference" in e else "n/a | n/a |"))

    L += ["", "## D. Patching", "",
          f"Subspace {D['subspace']}; {D['pairs']} pairs; {D['rows_per_condition']} rows per condition. Share of rows whose gap is negative (the donor prefers the other name): {D['share_of_rows_with_negative_gap']:.3f}. "
          f"Expectation \"a one-time patch fades\" (effect at depth 32 below {FADE_SHARE:.0%} of its effect at depth 8): {D['expectation_one_time_patch_fades']}.", "",
          "| Condition | Depth | Effect | Interval | Prefers donor's answer | Two-candidate accuracy | Top-1 accuracy | Top-1 is donor's answer | Median state shift | Mean NLL of target |", "|---|---|---|---|---|---|---|---|---|---|"]
    for r in D["effects"]:
        L.append(f"| {r['condition']} | {r['depth']} | {r['effect']:.4f} | {iv(r['ci95'])} | {r['prefers_donor_answer']}/{r['of_rows_clean_correct']} | {r['two_candidate_accuracy']:.3f} | {r['top1_accuracy']:.3f} | "
                 f"{r['top1_is_donor_answer']:.3f} | {f3(r['median_state_shift'])} | {r['mean_nll_target']:.3f} |")
    L += [""]
    for k, name in (("target_minus_random_depth32", "Selected minus random subspace at depth 32"),
                    ("target_minus_random_matched_depth32", "Selected minus random displacement of the same length at depth 32")):
        L.append(f"{name}: {D[k]['difference']:.4f}, interval {iv(D[k]['ci95'])}, {D[k]['label']}.")
    L += ["", "| Condition | Depth | Change in control loss (nats per token) | Interval (sentences) | Largest change |", "|---|---|---|---|---|"]
    for r in D["controls"]:
        L.append(f"| {r['condition']} | {r['depth']} | {r['mean_loss_change']:.5f} | {iv(r['ci95'])} | {f3(r['largest_abs_change'])} |")
    (OUT / f"findings_tables{sfx}.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
