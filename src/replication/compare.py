"""Compare the replication runs (other hardware, float32 and float64) with the study's own runs.

Not part of the pre-registered plan.  Reads the study's tables (outputs/P4/loops.csv, outputs/P6/positions*.csv)
and the replication tables under outputs/replication/raw/<run>/ written by src/replication/replicate.py, and writes
    outputs/replication/replication.md              the comparison, in words and tables
    outputs/replication/replication_summary.json    the same numbers
Nothing in outputs/P1 ... outputs/P6 is changed.

Run from the project root, after the freeze:   ./run.sh python src/replication/compare.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from p5 import data  # noqa: E402

ROOT = data.ROOT
OUT = ROOT / "outputs" / "replication"
RAW = OUT / "raw"
DEPTHS = (4, 8, 16, 32, 64)
STEP_FLOOR, ALTERNATION_FLAG, SUSTAIN_RATIO = 1e-5, -0.8, 0.9       # as in src/p6/positions.py
CONF = ["margin8_abs", "entropy8"]
ALPHAS = [10.0 ** k for k in range(-3, 7)]                           # the protocol's grid
N_BOOT, BOOT_SEED = 2000, 227


def ridge(x: np.ndarray, y: np.ndarray, alpha: float):
    mu, sd = x.mean(axis=0), x.std(axis=0)
    sd = np.where(sd == 0, 1.0, sd)
    z = (x - mu) / sd
    beta = np.linalg.solve(z.T @ z + alpha * np.eye(z.shape[1]), z.T @ (y - y.mean()))
    return lambda new: y.mean() + ((new - mu) / sd) @ beta


def feature_table(loops: pd.DataFrame, meta: pd.DataFrame) -> pd.DataFrame:
    """Outcome and loop-8 features from a table of per-loop readouts (the columns of outputs/P4/loops.csv)."""
    w = loops.pivot_table(index=["prompt", "seed"], columns="t", values=["nll", "logit_target", "logit_other", "entropy", "step", "step_last"])
    df = pd.DataFrame({"y": w["nll"][8] - w["nll"][32], "margin8_abs": (w["logit_target"][8] - w["logit_other"][8]).abs(), "entropy8": w["entropy"][8]})
    for t in (5, 6, 7, 8):
        df[f"log_step{t}"] = np.log10(w["step"][t].clip(lower=1e-12))
        df[f"log_step_last{t}"] = np.log10(w["step_last"][t].clip(lower=1e-12))
    df["ratio8"] = w["step"][8] / w["step"][7].clip(lower=1e-12)
    df["ratio_last8"] = w["step_last"][8] / w["step_last"][7].clip(lower=1e-12)
    df["r"] = w["step"][64] / w["step"][48]
    return df.reset_index().merge(meta, on="prompt", how="left")


def primary(df: pd.DataFrame) -> dict:
    """Experiment A from scratch on one table: penalties chosen on development rows by the protocol's rule, then the test comparison."""
    state = [c for c in df.columns if c.startswith("log_step")] + ["ratio8", "ratio_last8"]
    tr, dv, te = (df[df.split == s] for s in ("train", "dev", "test"))
    mae = lambda a, b: float(np.mean(np.abs(a - b)))  # noqa: E731

    def best(errs: dict) -> float:                     # smallest development error, ties to the larger penalty
        low = min(errs.values())
        return max(a for a, e in errs.items() if e == low)

    a_conf = best({a: mae(dv.y, ridge(tr[CONF].to_numpy(), tr.y.to_numpy(), a)(dv[CONF].to_numpy())) for a in ALPHAS})
    conf = ridge(tr[CONF].to_numpy(), tr.y.to_numpy(), a_conf)
    resid = tr.y.to_numpy() - conf(tr[CONF].to_numpy())
    a_state = best({a: mae(dv.y, conf(dv[CONF].to_numpy()) + ridge(tr[state].to_numpy(), resid, a)(dv[state].to_numpy())) for a in ALPHAS})
    block = ridge(tr[state].to_numpy(), resid, a_state)
    te = te.assign(e_mean=(te.y - tr.y.mean()).abs(), e_conf=(te.y - conf(te[CONF].to_numpy())).abs(),
                   e_state=(te.y - conf(te[CONF].to_numpy()) - block(te[state].to_numpy())).abs())
    groups = [g for _, g in te.groupby("family")]
    rng = np.random.default_rng(BOOT_SEED)
    b1, b2 = [], []
    for _ in range(N_BOOT):
        e = np.concatenate([groups[i][["e_mean", "e_conf", "e_state"]].to_numpy() for i in rng.integers(0, len(groups), len(groups))])
        b1.append(e[:, 1].mean() - e[:, 2].mean())
        b2.append(e[:, 0].mean() - e[:, 1].mean())
    return {"rows": int(len(te)), "penalty_conf": a_conf, "penalty_state_block": a_state, "mean_y": float(te.y.mean()), "sd_y": float(te.y.std()),
            "mae_mean": float(te.e_mean.mean()), "mae_conf": float(te.e_conf.mean()), "mae_state": float(te.e_state.mean()),
            "conf_minus_state": float(te.e_conf.mean() - te.e_state.mean()), "conf_minus_state_ci95": [float(np.percentile(b1, 2.5)), float(np.percentile(b1, 97.5))],
            "mean_minus_conf": float(te.e_mean.mean() - te.e_conf.mean()), "mean_minus_conf_ci95": [float(np.percentile(b2, 2.5)), float(np.percentile(b2, 97.5))]}


def sustained_runs(pos: pd.DataFrame) -> dict:
    """{(prompt, seed): first position on a sustained alternation} by the definition of protocol 7.12."""
    hit = pos[(pos.step64 >= STEP_FLOOR) & (pos.alternation < ALTERNATION_FLAG) & (pos.ratio >= SUSTAIN_RATIO)]
    return {k: int(g.position.min()) for k, g in hit.groupby(["prompt", "seed"])}


def compare_run(name: str, mac_loops: pd.DataFrame, meta: pd.DataFrame, mac_pos: pd.DataFrame | None) -> dict:
    folder = RAW / name
    info = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
    loops = pd.read_csv(folder / "loops.csv")
    keys = loops[["prompt", "seed"]].drop_duplicates()
    mac = mac_loops.merge(keys, on=["prompt", "seed"])
    m = loops.merge(mac, on=["prompt", "seed", "t"], suffixes=("", "_mac"), validate="one_to_one")
    assert len(m) == len(loops) == len(mac), (len(m), len(loops), len(mac))
    out = {"meta": info, "runs": int(len(keys)), "rows": int(len(m)), "by_depth": []}
    for d in DEPTHS:
        g = m[m.t == d]
        out["by_depth"].append({"depth": d, "largest_abs_logit_difference": float(max((g.logit_target - g.logit_target_mac).abs().max(), (g.logit_other - g.logit_other_mac).abs().max())),
                                "median_abs_logit_difference": float(np.median(np.r_[(g.logit_target - g.logit_target_mac).abs(), (g.logit_other - g.logit_other_mac).abs()])),
                                "largest_abs_nll_difference": float((g.nll - g.nll_mac).abs().max()), "top_token_agrees": int((g.top_token == g.top_token_mac).sum()), "n": int(len(g)),
                                "preference_agrees": int((np.sign(g.logit_target - g.logit_other) == np.sign(g.logit_target_mac - g.logit_other_mac)).sum()),
                                "mean_nll": float(g.nll.mean()), "mean_nll_mac": float(g.nll_mac.mean()),
                                "largest_relative_step_difference": float(((g.step - g.step_mac).abs() / g.step_mac).max()),
                                "median_relative_step_difference": float(((g.step - g.step_mac).abs() / g.step_mac).median())})
    f_new, f_mac = feature_table(loops, meta), feature_table(mac, meta)
    j = f_new.merge(f_mac, on=["prompt", "seed"], suffixes=("", "_mac"))
    out["benefit_y"] = {"n": int(len(j)), "correlation": float(np.corrcoef(j.y, j.y_mac)[0, 1]), "largest_abs_difference": float((j.y - j.y_mac).abs().max()),
                        "median_abs_difference": float((j.y - j.y_mac).abs().median()), "mean": float(j.y.mean()), "mean_mac": float(j.y_mac.mean())}
    test = j[j.split == "test"]
    non, non_mac = test.r >= 1, test.r_mac >= 1
    out["settling_test"] = {"runs": int(len(test)), "non_settling": int(non.sum()), "non_settling_mac": int(non_mac.sum()), "both": int((non & non_mac).sum()),
                            "only_here": sorted(f"{p}/{s}" for p, s in test[non & ~non_mac][["prompt", "seed"]].itertuples(index=False)),
                            "only_mac": sorted(f"{p}/{s}" for p, s in test[~non & non_mac][["prompt", "seed"]].itertuples(index=False)),
                            "by_family": {k: int(v) for k, v in test[non].groupby("family").size().items()},
                            "by_family_mac": {k: int(v) for k, v in test[non_mac].groupby("family").size().items()}}
    if set(f_new.split) >= {"train", "dev", "test"}:
        out["experiment_a_rerun"] = {"here": primary(f_new), "mac_same_code": primary(f_mac)}
    # ---- per-position late steps
    pos = pd.read_csv(folder / "positions.csv")
    out["positions"] = {"rows": int(len(pos))}
    s_new = sustained_runs(pos)
    out["positions"]["runs_with_sustained_alternation"] = {sp: int(sum(1 for (p, _s) in s_new if meta.set_index("prompt").split[p] == sp)) for sp in sorted(set(pos.split))}
    if mac_pos is not None:
        q = pos.merge(mac_pos, on=["prompt", "seed", "position"], suffixes=("", "_mac"))
        s_mac = sustained_runs(mac_pos[mac_pos.set_index(["prompt", "seed"]).index.isin(set(zip(q.prompt, q.seed)))])
        s_here = {k: v for k, v in s_new.items() if k in set(zip(q.prompt, q.seed))}
        rest = q[q.step64_mac < STEP_FLOOR]                       # positions at rest in the study's run
        moving = q[q.step64_mac >= STEP_FLOOR]
        out["positions"].update({
            "compared_positions": int(len(q)), "compared_runs": int(q[["prompt", "seed"]].drop_duplicates().shape[0]),
            "sustained_runs_here": len(s_here), "sustained_runs_mac": len(s_mac), "sustained_runs_both": len(set(s_here) & set(s_mac)),
            "same_first_position_in_both": int(sum(s_here[k] == s_mac[k] for k in set(s_here) & set(s_mac))),
            "only_here": sorted(f"{p}/{s}" for p, s in set(s_here) - set(s_mac)), "only_mac": sorted(f"{p}/{s}" for p, s in set(s_mac) - set(s_here)),
            "positions_at_rest_in_mac": {"n": int(len(rest)), "step64_mac_median": float(rest.step64_mac.median()), "step64_mac_max": float(rest.step64_mac.max()),
                                         "step64_here_median": float(rest.step64.median()), "step64_here_max": float(rest.step64.max()),
                                         "step64_here_quantiles_5_50_95": [float(x) for x in rest.step64.quantile([0.05, 0.5, 0.95])],
                                         "alternation_here_median": float(rest.alternation.median()), "ratio_here_median": float(rest.ratio.median())},
            "positions_moving_in_mac": {"n": int(len(moving)), "median_relative_difference_of_step64": float(((moving.step64 - moving.step64_mac).abs() / moving.step64_mac).median()),
                                        "largest_abs_difference_of_alternation": float((moving.alternation - moving.alternation_mac).abs().max()),
                                        "median_abs_difference_of_alternation": float((moving.alternation - moving.alternation_mac).abs().median())}})
    runs = pd.read_csv(folder / "runs.csv")
    tr = runs.merge(j[["prompt", "seed", "r", "r_mac", "split"]], on=["prompt", "seed", "split"])
    ns = tr[(tr.split == "test") & (tr.r_mac >= 1)]
    out["non_settling_test_runs_of_the_study"] = {"n": int(len(ns)), "still_non_settling_here": int((ns.r >= 1).sum()),
                                                  "alternation_full_quantiles_5_50_95": [float(x) for x in ns.alternation_full.quantile([0.05, 0.5, 0.95])] if len(ns) else [],
                                                  "return2_full_median": float(ns.return2_full.median()) if len(ns) else None,
                                                  "ratio_r_here_quantiles_5_50_95": [float(x) for x in ns.r.quantile([0.05, 0.5, 0.95])] if len(ns) else []}
    return out


def precision_section() -> dict | None:
    """float64 against float32 on the same rented machine, for the held-out runs: what double precision changes."""
    if not all((RAW / n / "positions.csv").is_file() for n in ("f32", "f64")):
        return None
    p64 = pd.read_csv(RAW / "f64" / "positions.csv")
    p32 = pd.read_csv(RAW / "f32" / "positions.csv")
    m = p64.merge(p32, on=["prompt", "seed", "position"], suffixes=("", "_32"))
    rest, moving = m[m.step64_32 < STEP_FLOOR], m[m.step64_32 >= STEP_FLOOR]
    a, b = sustained_runs(p64), sustained_runs(p32[p32.set_index(["prompt", "seed"]).index.isin(set(zip(p64.prompt, p64.seed)))])
    loops = pd.read_csv(RAW / "f64" / "loops.csv")
    w = loops.pivot_table(index=["prompt", "seed"], columns="t", values="step")
    runs = pd.read_csv(RAW / "f64" / "runs.csv").merge((w[64] / w[48]).rename("r").reset_index(), on=["prompt", "seed"])
    ns = runs[runs.r >= 1].copy()
    # a description of the late motion by the whole-prefix back-and-forth index (thresholds chosen after seeing the data)
    kind = lambda x: "two places (index below -0.999)" if x < -0.999 else ("back and forth with a slow turn (-0.999 to -0.8)" if x < -0.8 else ("turning (-0.8 to 0.8)" if x < 0.8 else "drifting one way (above 0.8)"))  # noqa: E731
    ns["kind"] = ns.alternation_full.map(kind)
    table = {k: {"runs": int(len(g)), "families": sorted(set(g.family)), "median_return2": float(g.return2_full.median()), "median_index": float(g.alternation_full.median())}
             for k, g in ns.groupby("kind")}
    return {"positions": int(len(m)),
            "at_rest_in_float32": {"n": int(len(rest)), "float32_step64_median": float(rest.step64_32.median()), "float64_step64_median": float(rest.step64.median()),
                                   "float64_step64_quantiles_5_95": [float(rest.step64.quantile(0.05)), float(rest.step64.quantile(0.95))],
                                   "float64_below_1e-7": int((rest.step64 < 1e-7).sum()), "float64_ratio_median": float(rest.ratio.median()),
                                   "float64_index_median": float(rest.alternation.median()), "float32_index_median": float(rest.alternation_32.median())},
            "moving_in_float32": {"n": int(len(moving)), "median_relative_difference_of_step64": float(((moving.step64 - moving.step64_32).abs() / moving.step64_32).median()),
                                  "median_abs_difference_of_index": float((moving.alternation - moving.alternation_32).abs().median())},
            "sustained_alternation_runs": {"float64": len(a), "float32": len(b), "both": len(set(a) & set(b)), "same_first_position": int(sum(a[k] == b[k] for k in set(a) & set(b)))},
            "non_settling_runs_float64": {"n": int(len(ns)), "by_kind": table}}


def main() -> None:
    data.check(("test",))
    meta = data.prompts()[["prompt", "pair", "family", "split"]]
    mac_loops = pd.read_csv(ROOT / "outputs" / "P4" / "loops.csv")
    parts = [pd.read_csv(p) for p in (ROOT / "outputs" / "P6" / "positions.csv", ROOT / "outputs" / "P6" / "positions_dev.csv") if p.is_file()]
    mac_pos = pd.concat(parts) if parts else None
    summary = {"note": "Replication on other hardware; not part of the pre-registered plan. 'mac' is the study's own run on the Apple GPU in float32.",
               "study_position_tables_used": [p for p in ("outputs/P6/positions.csv", "outputs/P6/positions_dev.csv") if (ROOT / p).is_file()]}
    for name in ("f32", "f64"):
        if (RAW / name / "meta.json").is_file():
            summary[name] = compare_run(name, mac_loops, meta, mac_pos)
    prec = precision_section()
    if prec:
        summary["float64_against_float32_same_machine"] = prec
    (OUT / "replication_summary.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")

    L = ["# Replication on other hardware and in double precision", "",
         "Not part of the pre-registered plan. Written by `src/replication/compare.py` from `outputs/replication/raw/` (made on a rented GPU by `src/replication/replicate.py`, which uses the same loop helpers, "
         "batch layout and initial states as the study) and the study's own tables. \"Study\" below means the runs on the Apple GPU in single precision that all results of the paper come from.", ""]
    for name in ("f32", "f64"):
        if name not in summary:
            continue
        S, M = summary[name], summary[name]["meta"]
        L += [f"## Run `{name}`: {M['dtype']} on {M.get('gpu', M['device'])}", "",
              f"{M['pairs']} pairs ({S['runs']} runs, split `{M['split']}`), {M['seconds']:.0f} s; torch {M['torch']}, transformers {M.get('transformers', '?')}, CUDA {M.get('cuda', '?')}; "
              f"peak GPU memory {M.get('gpu_peak_allocated_gb', '?')} GB; TF32 products off. "
              + (f"Double precision throughout: a change of 1e-10 and of 2e-10 in one coordinate changed the next state by {M['linearity_check']['d1']:.3e} and {M['linearity_check']['d2']:.3e} (ratio {M['linearity_check']['ratio']:.6f}; 2 for a linear response)."
                 if M["dtype"] == "float64" else f"In single precision the same test gives {M['linearity_check']['d1']:.1e} and {M['linearity_check']['d2']:.1e}: such a change is below the resolution."), "",
              "| Depth | Largest logit difference | Median | Largest NLL difference | Top token agrees | Preference between the two names agrees | Mean NLL here | Mean NLL, study | Median relative difference of the step |", "|---|---|---|---|---|---|---|---|---|"]
        for r in S["by_depth"]:
            L.append(f"| {r['depth']} | {r['largest_abs_logit_difference']:.2e} | {r['median_abs_logit_difference']:.2e} | {r['largest_abs_nll_difference']:.2e} | {r['top_token_agrees']}/{r['n']} | {r['preference_agrees']}/{r['n']} | "
                     f"{r['mean_nll']:.4f} | {r['mean_nll_mac']:.4f} | {r['median_relative_step_difference']:.1e} |")
        b = S["benefit_y"]
        L += ["", f"Benefit `Y = NLL(8) − NLL(32)` over {b['n']} runs: correlation with the study {b['correlation']:.6f}; largest difference {b['largest_abs_difference']:.2e} nats, median {b['median_abs_difference']:.2e}; mean {b['mean']:.5f} here, {b['mean_mac']:.5f} in the study.", ""]
        if "experiment_a_rerun" in S:
            a, c = S["experiment_a_rerun"]["here"], S["experiment_a_rerun"]["mac_same_code"]
            L += ["Experiment A done again from scratch on this run's rows (penalties chosen on its development rows, evaluation on its test rows), next to the same code applied to the study's rows:", "",
                  "| | This run | Study |", "|---|---|---|",
                  f"| Penalties chosen (confidence, state block) | {a['penalty_conf']:g}, {a['penalty_state_block']:g} | {c['penalty_conf']:g}, {c['penalty_state_block']:g} |",
                  f"| Error of the training mean, confidence, confidence + state (nats) | {a['mae_mean']:.5f}, {a['mae_conf']:.5f}, {a['mae_state']:.5f} | {c['mae_mean']:.5f}, {c['mae_conf']:.5f}, {c['mae_state']:.5f} |",
                  f"| PRIMARY: error(confidence) − error(confidence + state) | {a['conf_minus_state']:.6f} [{a['conf_minus_state_ci95'][0]:.6f}, {a['conf_minus_state_ci95'][1]:.6f}] | {c['conf_minus_state']:.6f} [{c['conf_minus_state_ci95'][0]:.6f}, {c['conf_minus_state_ci95'][1]:.6f}] |",
                  f"| error(mean) − error(confidence) | {a['mean_minus_conf']:.5f} [{a['mean_minus_conf_ci95'][0]:.5f}, {a['mean_minus_conf_ci95'][1]:.5f}] | {c['mean_minus_conf']:.5f} [{c['mean_minus_conf_ci95'][0]:.5f}, {c['mean_minus_conf_ci95'][1]:.5f}] |", ""]
        s = S["settling_test"]
        L += [f"Settling on the {s['runs']} test runs (step at loop 64 not smaller than at loop 48): {s['non_settling']} non-settling here, {s['non_settling_mac']} in the study, {s['both']} in both. "
              f"Only here: {', '.join(s['only_here']) or 'none'}. Only in the study: {', '.join(s['only_mac']) or 'none'}. By family here: {s['by_family']}.", ""]
        n = S["non_settling_test_runs_of_the_study"]
        if n["n"]:
            L += [f"The {n['n']} test runs that are non-settling in the study: {n['still_non_settling_here']} are non-settling here too; their whole-prefix back-and-forth index here has quantiles (5%, 50%, 95%) "
                  f"{', '.join(f'{x:.4f}' for x in n['alternation_full_quantiles_5_50_95'])}.", ""]
        p = S["positions"]
        if "compared_positions" in p:
            r, mv = p["positions_at_rest_in_mac"], p["positions_moving_in_mac"]
            L += [f"Per-position late steps, {p['compared_runs']} runs compared with the study: runs with a position on a sustained alternation: {p['sustained_runs_here']} here, {p['sustained_runs_mac']} in the study, {p['sustained_runs_both']} in both, "
                  f"with the same first position in {p['same_first_position_in_both']}. Only here: {', '.join(p['only_here']) or 'none'}. Only in the study: {', '.join(p['only_mac']) or 'none'}.", "",
                  f"Positions at rest in the study (step at loop 64 below 1e-5; {r['n']} positions): their step there has median {r['step64_mac_median']:.2e} and maximum {r['step64_mac_max']:.2e}; "
                  f"here it has median {r['step64_here_median']:.2e} and maximum {r['step64_here_max']:.2e} (5% and 95% quantiles {r['step64_here_quantiles_5_50_95'][0]:.2e} and {r['step64_here_quantiles_5_50_95'][2]:.2e}), "
                  f"with median back-and-forth index {r['alternation_here_median']:.3f} and median ratio of the step at loop 64 to loop 48 of {r['ratio_here_median']:.3g}.", "",
                  f"Positions still moving in the study ({mv['n']}): the step at loop 64 differs by a median of {100 * mv['median_relative_difference_of_step64']:.2g}%; the back-and-forth index differs by a median of "
                  f"{mv['median_abs_difference_of_alternation']:.2e} (largest {mv['largest_abs_difference_of_alternation']:.2e}).", ""]
    if prec:
        r, mv, su, ns = prec["at_rest_in_float32"], prec["moving_in_float32"], prec["sustained_alternation_runs"], prec["non_settling_runs_float64"]
        L += ["## What double precision changes (float64 against float32 on the same rented machine, held-out runs)", "",
              f"- **The floor was rounding.** {r['n']} positions are at rest in float32 (step at loop 64 below 1e-5; median {r['float32_step64_median']:.2e}, back-and-forth index {r['float32_index_median']:.2f}). "
              f"In float64 the same positions have a median step of {r['float64_step64_median']:.2e} (5% to 95%: {r['float64_step64_quantiles_5_95'][0]:.2e} to {r['float64_step64_quantiles_5_95'][1]:.2e}; "
              f"{r['float64_below_1e-7']} below 1e-7), still shrinking (median ratio of loop 64 to loop 48: {r['float64_ratio_median']:.3f}) with index {r['float64_index_median']:.2f}. "
              "So these positions keep contracting, and what single precision showed there was its own rounding.",
              f"- **Positions that still move are unchanged.** For the {mv['n']} positions above the floor, the step at loop 64 differs by a median of {100 * mv['median_relative_difference_of_step64']:.2g}% and the index by {mv['median_abs_difference_of_index']:.1e}.",
              f"- **Sustained alternation** (protocol 7.12): {su['float64']} runs in float64, {su['float32']} in float32, {su['both']} in both, the same first position in {su['same_first_position']}.",
              f"- **The {ns['n']} non-settling runs in float64, by their late motion** (whole-prefix back-and-forth index; a description made after seeing the data):", "",
              "| Late motion | Runs | Families | Median index | Median return after two loops (0 = exact period two) |", "|---|---|---|---|---|"]
        L += [f"| {k} | {v['runs']} | {', '.join(v['families'])} | {v['median_index']:.4f} | {v['median_return2']:.3f} |" for k, v in sorted(ns["by_kind"].items())]
        L.append("")
    (OUT / "replication.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
