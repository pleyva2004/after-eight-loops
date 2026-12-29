"""P5F: which runs should receive another 24 loops?  Exploratory replay on the opened test set.

Run from the project root:  ./run.sh python src/extensions/P5F/run.py
Writes policies.csv, decisions.csv, figure.pdf and summary.md to outputs/extensions/P5F/.
"""
from __future__ import annotations

import datetime
import hashlib
import json
import platform
import sys
from pathlib import Path

sys.dont_write_bytecode = True      # keep the hashed source folder free of __pycache__

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import checks
import report
from score import DEPTHS, FORECASTS, PERCENTS, ROOT, Sample, load
from policy import EXTRA_LOOPS, cap_runs

OUT = ROOT / "outputs" / "extensions" / "P5F"
N_BOOT, BOOT_SEED = 2000, 227
ORACLE = "oracle_uses_outcomes"
KIND = {"always_stop": "realized rule", "always_continue": "realized rule", "confidence": "realized rule",
        "confidence_plus_motion": "realized rule", ORACLE: "realized rule, unattainable (sees Y)",
        "oracle_matched_count": "realized rule, unattainable (sees Y)",
        "random_same_spend": "expectation over uniform subsets",
        "fixed_depth_same_spend": "expectation over the depth mixture"}


def point_ids(df: pd.DataFrame, copy: np.ndarray, rows: np.ndarray) -> np.ndarray:
    prompt, seed = df["prompt"].to_numpy(), df["seed"].to_numpy()
    return np.array([f"{prompt[r]}|{seed[r]}|{c:02d}" for r, c in zip(rows, copy)])


def bootstrap(df, nll, correct) -> list[dict]:
    """2,000 resamples of whole families.  Ranks, caps and comparators are recomputed in each."""
    groups = [np.flatnonzero(df.family.to_numpy() == f) for f in sorted(df.family.unique())]
    rng = np.random.default_rng(BOOT_SEED)
    draws = []
    for _ in range(N_BOOT):
        pick = rng.integers(0, len(groups), len(groups))
        rows = np.concatenate([groups[g] for g in pick])
        seen: dict[int, int] = {}
        copy = []
        for g in pick:
            seen[g] = seen.get(g, -1) + 1
            copy += [seen[g]] * len(groups[g])
        sample = Sample(df, nll, correct, rows, point_ids(df, np.array(copy), rows))
        draws.append(sample.evaluate()[0])
    return draws


def interval(values: np.ndarray) -> tuple[float, float]:
    lo, hi = np.percentile(values, [2.5, 97.5])
    return float(lo), float(hi)


def policy_table(res: dict, draws: list[dict], act: dict, n: int) -> pd.DataFrame:
    stop, cont = ("always_stop", None), ("always_continue", None)
    rows = []
    for key, m in res.items():
        name, pct = key
        cap = None if pct is None else cap_runs(pct, n)
        row = {"policy": name, "kind": KIND[name], "uses_outcomes": name.startswith("oracle"),
               "cap_percent": pct, "cap_runs": cap, "budget_extra_loops": None if cap is None else EXTRA_LOOPS * cap,
               "continued": m["continued"], "extra_loops_spent": (m["mean_loops"] - 8) * n,
               "mean_loops": m["mean_loops"], "mean_loss": m["mean_loss"],
               "loss_improvement_over_stop": res[stop]["mean_loss"] - m["mean_loss"],
               "top1_accuracy": m["top1_accuracy"], "corrected_vs_8": m["corrected"], "regressed_vs_8": m["regressed"]}
        others = {"stop": stop, "continue": cont}
        if pct is not None:
            others.update({"random": ("random_same_spend", pct), "fixed_depth": ("fixed_depth_same_spend", pct),
                           "oracle_cap": (ORACLE, pct), "oracle_matched": ("oracle_matched_count", pct)})
            if name == "confidence_plus_motion":
                others["confidence"] = ("confidence", pct)
        for label, other in others.items():
            for measure, short in (("mean_loss", "loss"), ("top1_accuracy", "acc")):
                col = f"{short}_minus_{label}"
                row[col] = m[measure] - res[other][measure]
                row[col + "_lo"], row[col + "_hi"] = interval(np.array([d[key][measure] - d[other][measure] for d in draws]))
        if name in FORECASTS:
            row["actions_differing_between_forecasts"] = int(np.sum(act[("confidence", pct)] != act[("confidence_plus_motion", pct)]))
        rows.append(row)
    table = pd.DataFrame(rows)
    for col in ("cap_percent", "cap_runs", "budget_extra_loops", "actions_differing_between_forecasts"):
        table[col] = table[col].astype("Int64")
    return table


def decision_table(df: pd.DataFrame, sample: Sample, act: dict, res: dict) -> pd.DataFrame:
    base = pd.DataFrame({"family": df.family, "pair": df.pair, "prompt": df["prompt"], "seed": df.seed,
                         "loss_loop8": sample.l8, "loss_loop32": sample.l32, "y": sample.y,
                         "top1_loop8": sample.c8.astype(int), "top1_loop32": sample.c32.astype(int)})
    column = {**FORECASTS, ORACLE: "y", "oracle_matched_count": "y"}
    frames = []

    def add(name, pct, z, prob):
        f = base.copy()
        cap = None if pct is None else cap_runs(pct, sample.n)
        f.insert(0, "policy", name)
        f.insert(1, "uses_outcomes", name.startswith("oracle"))
        f.insert(2, "cap_percent", pct)
        f.insert(3, "cap_runs", cap)
        f.insert(4, "budget_extra_loops", None if cap is None else EXTRA_LOOPS * cap)
        f["score"] = df[column[name]].to_numpy() if name in column else np.nan
        f["z"] = np.nan if z is None else z.astype(int)
        f["inclusion_probability"] = prob
        f["loops"] = 8 + EXTRA_LOOPS * prob
        f["loss_realized_or_expected"] = f.loss_loop8 - prob * f.y
        f["top1_realized_or_expected"] = f.top1_loop8 + prob * (f.top1_loop32 - f.top1_loop8)
        frames.append(f)

    for (name, pct), z in act.items():
        add(name, pct, z, z.astype(float))
    for pct in PERCENTS:
        add("random_same_spend", pct, None, np.full(sample.n, res[("random_same_spend", pct)]["continued"] / sample.n))
    out = pd.concat(frames, ignore_index=True)
    for col in ("cap_percent", "cap_runs", "budget_extra_loops", "z"):
        out[col] = out[col].astype("Int64")
    return out


def figure(table: pd.DataFrame, sample: Sample) -> None:
    def rows(name):
        return table[table.policy == name].sort_values("mean_loops")

    plt.rcParams.update({"font.size": 10, "pdf.fonttype": 42})
    fig, axes = plt.subplots(3, 1, figsize=(7.2, 11), constrained_layout=True)
    conf, motion = rows("confidence"), rows("confidence_plus_motion")
    rand, oracle = rows("random_same_spend"), rows(ORACLE)
    loops = [sample.fixed_depth((d - 8) * sample.n // EXTRA_LOOPS) for d in DEPTHS]
    for ax, col, label in ((axes[0], "mean_loss", "Mean loss (nats per run; lower is better)"),
                           (axes[1], "top1_accuracy", "Top-1 accuracy (fraction; higher is better)")):
        ax.plot(DEPTHS, [m[col] for m in loops], color="0.6", lw=1.2, label="Same fixed depth for every run (mixture)")
        ax.plot(rand.mean_loops, rand[col], "--", color="C2", marker="x", label="Random, same spend (expectation)")
        ax.plot(oracle.mean_loops, oracle[col], ":", color="C3", marker="^", label="Oracle: sees Y (unattainable)")
        ax.plot(conf.mean_loops, conf[col], "-", color="C0", marker="o", ms=8, label="Confidence forecast")
        ax.plot(motion.mean_loops, motion[col], "--", color="C1", marker="D", ms=4, label="Confidence + motion forecast")
        for name, marker, text in (("always_stop", "s", "Always stop (8 loops)"), ("always_continue", "P", "Always continue (32)")):
            r = rows(name)
            ax.plot(r.mean_loops, r[col], marker, color="k", ms=8, ls="none", label=text)
        ax.set_xlabel("Mean loops per run")
        ax.set_ylabel(label)
        ax.grid(alpha=0.3)
    same = "Confidence and motion curves coincide: identical actions at all caps"
    assert conf.mean_loss.to_numpy().tolist() == motion.mean_loss.to_numpy().tolist()
    axes[0].set_title(f"Mean loss against actual loop spend\n{same}")
    axes[0].legend(fontsize=8, loc="center right")
    axes[1].set_title(f"Top-1 accuracy against actual loop spend (same legend)\n{same}")

    ax = axes[2]
    # 100% (no cap) is drawn separately: it spends like 20% on the observed rows, but its intervals differ.
    c = table[(table.policy == "confidence") & table.cap_percent.isin([0, 5, 10, 15, 20, 100])].sort_values("cap_percent")
    pos = np.arange(len(c))
    for offset, col, color, marker, text in ((-0.15, "loss_minus_stop", "k", "s", "minus always stop"),
                                             (0.0, "loss_minus_random", "C2", "x", "minus random, same spend"),
                                             (0.15, "loss_minus_fixed_depth", "0.5", "o", "minus fixed depth, same spend")):
        ax.errorbar(pos + offset, c[col], yerr=[c[col] - c[col + "_lo"], c[col + "_hi"] - c[col]],
                    fmt=marker, color=color, capsize=3, label="Confidence " + text)
    ax.axhline(0, color="0.3", lw=0.8)
    ax.set_xticks(pos, [f"{'no cap (100%)' if p == 100 else f'cap {p}%'}\n{x:.1f} loops"
                        for x, p in zip(c.mean_loops, c.cap_percent)])
    ax.set_xlabel("Cap, with observed mean loops per run\n"
                  "(on the observed rows caps above 20% spend the same; resamples can differ)")
    ax.set_ylabel("Paired loss difference (nats; below 0 is better)")
    ax.set_title("Confidence policy minus three baselines, 95% family-bootstrap intervals")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.suptitle("EXPLORATORY replay on already-opened test data (360 runs, 12 families)\n"
                 "Loop counts only; no claim about time or energy", fontsize=11)
    fig.savefig(OUT / "figure.pdf", metadata={"CreationDate": None})
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    selfchecks = [checks.exhaustive()]
    df, nll, correct = load()
    rows = np.arange(len(df))
    sample = Sample(df, nll, correct, rows, point_ids(df, np.zeros(len(df), int), rows))
    res, act = sample.evaluate()
    selfchecks += checks.on_test(sample, res, act)
    selfchecks.append(f"Join: 360 unique prompt/seed rows, 120 prompts, 12 families, 3 seeds; largest |Y from P4 - y in forecast.csv| = {df.attrs['y_mismatch']:.1e} nats.")
    stop, cont = res[("always_stop", None)], res[("always_continue", None)]
    for got, want in ((sample.y.mean(), -0.11335043), (stop["mean_loss"], 0.7143136), (cont["mean_loss"], 0.8276641),
                      (stop["top1_accuracy"], 0.9138889), (cont["top1_accuracy"], 0.8666667)):
        assert abs(got - want) < 1e-6, (got, want)
    selfchecks.append("Mean Y, mean loss and top-1 accuracy at loops 8 and 32 match the figures supplied by the project lead (within 1e-6).")

    draws = bootstrap(df, nll, correct)
    table = policy_table(res, draws, act, sample.n)
    table.to_csv(OUT / "policies.csv", index=False, float_format="%.10g", lineterminator="\n")
    decisions = decision_table(df, sample, act, res)
    decisions.to_csv(OUT / "decisions.csv", index=False, float_format="%.10g", lineterminator="\n")
    selfchecks.append(checks.recompute(OUT / "decisions.csv", OUT / "policies.csv", "confidence", 10))
    selfchecks.append(checks.recompute(OUT / "decisions.csv", OUT / "policies.csv", "confidence_plus_motion", 20))
    selfchecks.append(checks.recompute(OUT / "decisions.csv", OUT / "policies.csv", "oracle_matched_count", 25))
    figure(table, sample)

    selection = json.loads((ROOT / "outputs" / "P5" / "selection.json").read_text(encoding="utf-8"))
    inputs = ["outputs/P5/selection.json", "outputs/P5/forecast.csv", "outputs/P4/loops.csv", "outputs/P4/prompts.jsonl"]
    env = {"run_id": "P5F-" + datetime.datetime.now().strftime("%Y%m%dT%H%M%S"),
           "python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
           "matplotlib": matplotlib.__version__, "platform": platform.platform(),
           "inputs": {p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest()[:16] for p in inputs}}
    (OUT / "summary.md").write_text(report.summary(df, sample, table, act, selection["experiment_a"], env, selfchecks),
                                    encoding="utf-8")
    print("\n".join(selfchecks))
    print(env["run_id"])


if __name__ == "__main__":
    main()
