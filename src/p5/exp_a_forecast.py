"""Experiment A: does the state's behaviour by loop 8 help predict the benefit of loop 32?

Outcome for one prompt and seed:  Y = nll(depth 8) - nll(depth 32), the fall in the
negative log likelihood of the correct next token.  Positive Y: the extra 24 loops helped.

Predictors of Y, all using information available at loop 8 only and no label:
  mean   the training mean of Y
  conf   ridge regression on the absolute margin between the two candidate names and the
         entropy of the next-token distribution, both at depth 8
  state  conf exactly as fitted, plus a second ridge model of conf's training residuals on
         ten state features: the relative state changes of loops 5-8 (whole prefix and last
         position, as log10) and their trend (the change in loop 8 over the change in loop 7).
         The state block has its own penalty, so a large penalty leaves conf untouched.
The primary comparison is conf against state.

Sensitivity versions of the state predictor:
  joint        one ridge model on all twelve features with a single penalty
  state_fixed  like state, with the penalty of the state block fixed at 100

Features are standardised with training means and deviations.  Each penalty is the grid
value with the smallest mean absolute error on the development families (ties go to the
larger penalty); models are fit on the training families only.

A secondary analysis repeats everything one stage earlier: features from loops 1-4 predict
nll(depth 4) - nll(depth 32), where the answer is still changing.

Run from the project root:
  ./run.sh python src/p5/exp_a_forecast.py --mode select              (training + development; picks the penalties)
  ./run.sh python src/p5/exp_a_forecast.py --mode eval --split dev    (pipeline check, optimistic)
  ./run.sh python src/p5/exp_a_forecast.py --mode eval --split test   (only after src/p5/freeze.py)
Writes outputs/P5/a_selection.json, forecast[_dev].csv, forecast_by_depth[_dev].csv, forecast_summary[_dev].json.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.stats import beta
from sklearn.linear_model import Ridge

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from p5 import data  # noqa: E402

OUT = data.ROOT / "outputs" / "P5"
ALPHAS = (1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1e3, 1e4, 1e5, 1e6)
CONF = ["margin8_abs", "entropy8"]
STATE = ([f"log_step{t}" for t in (5, 6, 7, 8)] + [f"log_step_last{t}" for t in (5, 6, 7, 8)]
         + ["ratio8", "ratio_last8"])
MODELS = {"conf": CONF, "state": CONF + STATE}      # feature sets
FIXED_STATE_ALPHA = 100.0
N_BOOT, BOOT_SEED = 2000, 227
SMALLEST_EFFECT = 0.005              # nats: a change of mean absolute error below this is treated as no practical difference
STEP_FLOOR = 1e-12                   # steps are floored here before logarithms and ratios (a step of exactly 0 would break them)
TANH_WINDOW = (8, 32)                # transitions t -> t + 1 for 8 <= t < 32
EARLY = 4                            # secondary analysis: forecast from loop 4
PREDICTORS = ("mean", "conf", "state", "joint", "state_fixed")


def table(splits) -> pd.DataFrame:
    """One row per prompt and seed: outcome Y and the depth-8 features."""
    rd = data.readouts(splits)
    nll = rd.pivot_table(index=["prompt", "seed"], columns="depth", values="nll")
    ft = data.features(splits).set_index(["prompt", "seed"])
    df = ft.join((nll[8] - nll[32]).rename("y")).reset_index()
    for t in (5, 6, 7, 8):
        df[f"log_step{t}"] = np.log10(df[f"step{t}"].clip(lower=STEP_FLOOR))
        df[f"log_step_last{t}"] = np.log10(df[f"step_last{t}"].clip(lower=STEP_FLOOR))
    df["ratio8"] = df.step8 / df.step7.clip(lower=STEP_FLOOR)
    df["ratio_last8"] = df.step_last8 / df.step_last7.clip(lower=STEP_FLOOR)
    assert np.isfinite(df[CONF + STATE + ["y"]].to_numpy()).all(), "a feature or outcome is not finite"
    return df


def table_early(splits, h: int = EARLY) -> pd.DataFrame:
    """The same table built at loop H from loops.csv: outcome nll(H) - nll(32), the absolute margin
    and entropy at loop H, and the steps of the four loops up to H, under the column names of table()."""
    lp = data.loops(splits)
    w = lp.pivot_table(index=["family", "pair", "prompt", "split", "seed"], columns="t",
                       values=["nll", "logit_target", "logit_other", "entropy", "step", "step_last"])
    df = pd.DataFrame({"y": w["nll"][h] - w["nll"][32],
                       "margin8_abs": (w["logit_target"][h] - w["logit_other"][h]).abs(),
                       "entropy8": w["entropy"][h]})
    for name, t in zip((5, 6, 7, 8), range(h - 3, h + 1)):
        df[f"log_step{name}"] = np.log10(w["step"][t].clip(lower=STEP_FLOOR))
        df[f"log_step_last{name}"] = np.log10(w["step_last"][t].clip(lower=STEP_FLOOR))
    df["ratio8"] = w["step"][h] / w["step"][h - 1].clip(lower=STEP_FLOOR)
    df["ratio_last8"] = w["step_last"][h] / w["step_last"][h - 1].clip(lower=STEP_FLOOR)
    assert np.isfinite(df[CONF + STATE + ["y"]].to_numpy()).all(), "a feature or outcome is not finite"
    return df.reset_index()


def fit(train: pd.DataFrame, cols: list, alpha: float):
    mu, sd = train[cols].mean(), train[cols].std(ddof=0).replace(0, 1.0)
    model = Ridge(alpha=alpha).fit(((train[cols] - mu) / sd).to_numpy(), train.y.to_numpy())
    return lambda d: model.predict(((d[cols] - mu) / sd).to_numpy()), model


def fit_blocks(train: pd.DataFrame, blocks: list, alphas: list):
    """Ridge models fitted one block of features after another, each on the residuals of those before it.
    The first block keeps its own fit whatever the later penalties are."""
    parts, resid = [], train.y.to_numpy().copy()
    for cols, alpha in zip(blocks, alphas):
        f, _ = fit(train.assign(y=resid), cols, alpha)
        parts.append(f)
        resid = resid - f(train)
    return lambda d: sum(f(d) for f in parts)


def best_alpha(score) -> tuple[float, dict]:
    grid = {str(a): float(score(a)) for a in ALPHAS}
    return float(min(ALPHAS, key=lambda a: (grid[str(a)], -a))), grid


def select(train: pd.DataFrame, dev: pd.DataFrame) -> dict:
    mae = lambda f: float(np.abs(f(dev) - dev.y).mean())                        # noqa: E731
    a_conf, g_conf = best_alpha(lambda a: mae(fit(train, CONF, a)[0]))
    a_state, g_state = best_alpha(lambda a: mae(fit_blocks(train, [CONF, STATE], [a_conf, a])))
    a_joint, g_joint = best_alpha(lambda a: mae(fit(train, CONF + STATE, a)[0]))
    return {"alphas": {"conf": a_conf, "state": a_state, "joint": a_joint},
            "dev_mae_by_alpha": {"conf": g_conf, "state": g_state, "joint": g_joint},
            "dev_mae_training_mean": float(np.abs(train.y.mean() - dev.y).mean()),
            "state_block_selected_at_largest_penalty": bool(a_state == max(ALPHAS))}


def predictors(train: pd.DataFrame, alphas: dict) -> dict:
    return {"mean": lambda d: np.full(len(d), train.y.mean()),
            "conf": fit(train, CONF, alphas["conf"])[0],
            "state": fit_blocks(train, [CONF, STATE], [alphas["conf"], alphas["state"]]),
            "joint": fit(train, CONF + STATE, alphas["joint"])[0],
            "state_fixed": fit_blocks(train, [CONF, STATE], [alphas["conf"], FIXED_STATE_ALPHA])}


def family_bootstrap(df: pd.DataFrame, stat, n: int = N_BOOT, seed: int = BOOT_SEED) -> tuple[float, float]:
    """95% percentile interval of STAT(rows) when whole families are resampled with replacement."""
    groups = [g for _, g in df.groupby("family")]
    rng = np.random.default_rng(seed)
    vals = [stat(pd.concat([groups[i] for i in rng.integers(0, len(groups), len(groups))])) for _ in range(n)]
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def label(lo: float, hi: float) -> str:
    """Verdict for a difference where positive means better (no smallest effect of interest)."""
    return "supported" if lo > 0 else ("unfavorable" if hi < 0 else "uncertain")


def label_mae(est: float, lo: float, hi: float, delta: float = SMALLEST_EFFECT) -> str:
    """Verdict for a reduction in mean absolute error, with a smallest effect of interest DELTA (nats)."""
    if -delta < lo and hi < delta:
        return "no practical difference"
    if lo > 0 and est >= delta:
        return "supported"
    if hi < 0 and est <= -delta:
        return "unfavorable"
    return "uncertain"


def compare(ev: pd.DataFrame, a: str, b: str) -> dict:
    """Reduction in mean absolute error from predictor A to predictor B (positive: B is better)."""
    stat = lambda x: x[f"err_{a}"].mean() - x[f"err_{b}"].mean()                # noqa: E731
    d = float(stat(ev))
    lo, hi = family_bootstrap(ev, stat)
    fam = {f: float(stat(g)) for f, g in ev.groupby("family")}
    loo = [float(stat(ev[ev.family != f])) for f in fam]
    return {"reduction": d, "ci95": [lo, hi], "label": label_mae(d, lo, hi), "by_family": fam,
            "families_with_positive_reduction": int(sum(v > 0 for v in fam.values())), "families": int(len(fam)),
            "leave_one_family_out_range": [min(loo), max(loo)]}


def by_depth(splits) -> pd.DataFrame:
    """Accuracy and loss at each readout depth, and how answers change from depth 8 to 32."""
    lp = data.loops(splits)
    pr = data.prompts().set_index("prompt")
    lp["pair_correct"] = (lp.logit_target > lp.logit_other).astype(int)
    lp["top_correct"] = (lp.top_token == lp.prompt.map(pr.target_token_id)).astype(int)
    rows = []
    for d in data.DEPTHS:
        g = lp[lp.t == d]
        for name, col in (("two-candidate accuracy", "pair_correct"), ("full-vocabulary top-1 accuracy", "top_correct"),
                          ("mean negative log likelihood (nats)", "nll")):
            lo, hi = family_bootstrap(g, lambda x, c=col: x[c].mean())
            rows.append({"measure": name, "depth": d, "value": g[col].mean(), "ci_low": lo, "ci_high": hi, "n": len(g),
                         "events": "", "upper95_if_independent": ""})
    a, b = lp[lp.t == 8].set_index(["prompt", "seed"]), lp[lp.t == 32].set_index(["prompt", "seed"])
    for name, col in (("two-candidate", "pair_correct"), ("full-vocabulary top-1", "top_correct")):
        x, y = a[col], b[col].reindex(a.index)
        for kind, mask in (("corrected: wrong at 8 and right at 32", (x == 0) & (y == 1)),
                           ("regressed: right at 8 and wrong at 32", (x == 1) & (y == 0)),
                           ("unchanged right", (x == 1) & (y == 1)), ("unchanged wrong", (x == 0) & (y == 0))):
            fam = a.assign(m=mask.astype(int))
            lo, hi = family_bootstrap(fam, lambda z: z.m.mean())
            k, n = int(mask.sum()), int(len(mask))
            # one-sided 95% Clopper-Pearson bound; rows are clustered in families, so it is too optimistic
            rows.append({"measure": f"{name}: {kind}", "depth": "8 to 32", "value": float(mask.mean()),
                         "ci_low": lo, "ci_high": hi, "n": n, "events": k,
                         "upper95_if_independent": float(beta.ppf(0.95, k + 1, n - k)) if k < n else 1.0})
    return pd.DataFrame(rows)


def tanh_update(train_splits, eval_splits) -> dict:
    """Secondary analysis: fit m_{t+1} = tanh(w m_t + b) to the bounded preference
    m_t = tanh((z_target - z_other) / 2) of adjacent loops on training families, and compare
    with persistence (m_{t+1} = m_t) on other families."""
    def wide(splits):
        lp = data.loops(splits)
        lp["m"] = np.tanh((lp.logit_target - lp.logit_other) / 2)
        return lp.pivot_table(index=["family", "prompt", "seed"], columns="t", values="m")
    tr, ev = wide(train_splits), wide(eval_splits)
    ts = list(range(TANH_WINDOW[0], TANH_WINDOW[1]))
    x = np.concatenate([tr[t].to_numpy() for t in ts])
    y = np.concatenate([tr[t + 1].to_numpy() for t in ts])
    sol = least_squares(lambda p: np.tanh(p[0] * x + p[1]) - y, x0=[1.0, 0.0])
    w, b = map(float, sol.x)
    long = pd.concat([pd.DataFrame({"family": ev.index.get_level_values("family"), "x": ev[t].to_numpy(),
                                    "y": ev[t + 1].to_numpy()}) for t in ts])
    long["e_tanh"] = np.abs(np.tanh(w * long.x + b) - long.y)
    long["e_persist"] = np.abs(long.x - long.y)
    one = float(long.e_persist.mean() - long.e_tanh.mean())
    one_ci = family_bootstrap(long, lambda d: d.e_persist.mean() - d.e_tanh.mean())
    m = ev[TANH_WINDOW[0]].to_numpy().copy()
    for _ in ts:
        m = np.tanh(w * m + b)
    far = pd.DataFrame({"family": ev.index.get_level_values("family"), "e_tanh": np.abs(m - ev[TANH_WINDOW[1]].to_numpy()),
                        "e_persist": np.abs(ev[TANH_WINDOW[0]].to_numpy() - ev[TANH_WINDOW[1]].to_numpy())})
    far_d = float(far.e_persist.mean() - far.e_tanh.mean())
    far_ci = family_bootstrap(far, lambda d: d.e_persist.mean() - d.e_tanh.mean())
    return {"w": w, "b": b, "training_transitions": int(len(x)), "window": list(TANH_WINDOW),
            "preference_at_depth8_quantiles_5_50_95": [float(v) for v in np.quantile(ev[TANH_WINDOW[0]].to_numpy(), [0.05, 0.5, 0.95])],
            "one_step": {"mae_tanh": float(long.e_tanh.mean()), "mae_persistence": float(long.e_persist.mean()),
                         "reduction": one, "ci95": list(one_ci), "label": label(*one_ci), "n": int(len(long))},
            "depth8_to_32": {"mae_tanh": float(far.e_tanh.mean()), "mae_persistence": float(far.e_persist.mean()),
                             "reduction": far_d, "ci95": list(far_ci), "label": label(*far_ci), "n": int(len(far))}}


def evaluate(train: pd.DataFrame, ev: pd.DataFrame, alphas: dict) -> pd.DataFrame:
    ev = ev.copy()
    for name, f in predictors(train, alphas).items():
        ev[f"pred_{name}"] = f(ev)
        ev[f"err_{name}"] = (ev[f"pred_{name}"] - ev.y).abs()
    return ev


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("select", "eval"), required=True)
    ap.add_argument("--split", choices=("dev", "test"), default="dev")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    tv = table(("train", "dev"))
    train, dev = tv[tv.split == "train"], tv[tv.split == "dev"]

    if args.mode == "select":
        blob = select(train, dev)
        te = table_early(("train", "dev"))
        early = select(te[te.split == "train"], te[te.split == "dev"])
        blob.update({"alpha_grid": list(ALPHAS), "fixed_state_alpha": FIXED_STATE_ALPHA,
                     "early_loop": EARLY, "early_alphas": early["alphas"], "early_dev_mae_by_alpha": early["dev_mae_by_alpha"],
                     "early_dev_mae_training_mean": early["dev_mae_training_mean"],
                     "rows": {"train": int(len(train)), "dev": int(len(dev))}, "features": {"conf": CONF, "state_block": STATE},
                     "tie_rule": "smallest development error; ties go to the larger penalty"})
        (OUT / "a_selection.json").write_text(json.dumps(blob, indent=2) + "\n", encoding="utf-8")
        r5 = lambda g: {k: round(v, 5) for k, v in g.items()}                   # noqa: E731
        print("penalties", blob["alphas"], "| development error of the training mean", round(blob["dev_mae_training_mean"], 5))
        for m in ("conf", "state", "joint"):
            print(" ", m, r5(blob["dev_mae_by_alpha"][m]))
        print("from loop", EARLY, "penalties", blob["early_alphas"], "| training mean", round(blob["early_dev_mae_training_mean"], 5))
        for m in ("conf", "state", "joint"):
            print(" ", m, r5(blob["early_dev_mae_by_alpha"][m]))
        return

    data.check((args.split,))
    sel = data.SELECTION if data.SELECTION.is_file() else OUT / "a_selection.json"
    blob = json.loads(sel.read_text(encoding="utf-8"))
    blob = blob.get("experiment_a", blob)
    ev = evaluate(train, table((args.split,)) if args.split == "test" else dev, blob["alphas"])
    suffix = "" if args.split == "test" else "_dev"
    keep = (["family", "pair", "prompt", "split", "seed", "y"] + [f"pred_{m}" for m in PREDICTORS]
            + [f"err_{m}" for m in PREDICTORS])
    ev[keep].to_csv(OUT / f"forecast{suffix}.csv", index=False, float_format="%.9g", lineterminator="\n")

    te = table_early(("train", args.split) if args.split == "test" else ("train", "dev"))
    e4 = evaluate(te[te.split == "train"], te[te.split == args.split], blob["early_alphas"])
    summary = {
        "split": args.split, "rows": int(len(ev)), "families": int(ev.family.nunique()), "alphas": blob["alphas"],
        "state_block_selected_at_largest_penalty": bool(blob["alphas"]["state"] == max(ALPHAS)),
        "smallest_effect_of_interest": SMALLEST_EFFECT,
        "outcome": {"mean": float(ev.y.mean()), "sd": float(ev.y.std(ddof=1)), "median": float(ev.y.median()),
                    "share_positive": float((ev.y > 0).mean()), "training_mean": float(train.y.mean())},
        "mae": {m: float(ev[f"err_{m}"].mean()) for m in PREDICTORS},
        "state_vs_conf": compare(ev, "conf", "state"),              # the primary comparison
        "conf_vs_mean": compare(ev, "mean", "conf"),
        "state_vs_mean": compare(ev, "mean", "state"),
        "joint_vs_conf": compare(ev, "conf", "joint"),              # sensitivity: one penalty for all features
        "state_fixed_vs_conf": compare(ev, "conf", "state_fixed"),  # sensitivity: state block at a fixed, moderate penalty
        "largest_abs_difference_between_state_and_conf_forecasts": float((ev.pred_state - ev.pred_conf).abs().max()),
        "bootstrap": {"resamples": N_BOOT, "unit": "template family", "seed": BOOT_SEED},
        "split_audit": {"train_families": sorted(train.family.unique()), "eval_families": sorted(ev.family.unique()),
                        "overlap": sorted(set(train.family) & set(ev.family))},
        "scalar_tanh": tanh_update(("train",), (args.split,)),
        "early_horizon": {
            "loop": EARLY, "alphas": blob["early_alphas"],
            "outcome": {"mean": float(e4.y.mean()), "sd": float(e4.y.std(ddof=1)), "share_positive": float((e4.y > 0).mean())},
            "mae": {m: float(e4[f"err_{m}"].mean()) for m in PREDICTORS},
            "state_vs_conf": compare(e4, "conf", "state"), "conf_vs_mean": compare(e4, "mean", "conf"),
            "joint_vs_conf": compare(e4, "conf", "joint")},
    }
    (OUT / f"forecast_summary{suffix}.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    by_depth((args.split,)).to_csv(OUT / f"forecast_by_depth{suffix}.csv", index=False, float_format="%.6g", lineterminator="\n")
    short = lambda c: {k: c[k] for k in ("reduction", "ci95", "label", "families_with_positive_reduction")}   # noqa: E731
    print(json.dumps({"split": args.split, "rows": summary["rows"], "mae": summary["mae"],
                      "state_vs_conf": short(summary["state_vs_conf"]), "conf_vs_mean": short(summary["conf_vs_mean"]),
                      "joint_vs_conf": short(summary["joint_vs_conf"]), "state_fixed_vs_conf": short(summary["state_fixed_vs_conf"]),
                      "early": {k: short(summary["early_horizon"][k]) for k in ("state_vs_conf", "conf_vs_mean")}}, indent=1))


if __name__ == "__main__":
    main()
