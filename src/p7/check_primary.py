"""Small rerunnable example: recompute the primary result from the raw rows (phase P7).

Needs no model and no GPU, takes a few seconds, and writes nothing.  It rebuilds the outcome
Y = NLL(8) - NLL(32) and the three forecasts of experiment A from outputs/P4/readouts.csv and
features.csv with its own closed-form ridge regression (numpy only, not the code of src/p5), using
the two penalties recorded before the test rows were opened, and prints its numbers beside the
stored ones.

Run from the project root:   ./run.sh python src/p7/check_primary.py            (held-out families)
                             ./run.sh python src/p7/check_primary.py --split dev
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from p5 import data  # noqa: E402

CONF = ["margin8_abs", "entropy8"]
STEP_FLOOR = 1e-12
N_BOOT, BOOT_SEED = 2000, 227


def ridge(x: np.ndarray, y: np.ndarray, alpha: float):
    """Least squares with penalty ALPHA on the slopes and none on the intercept.  X is standardised
    with its own mean and standard deviation; the returned function applies the same scaling."""
    mu, sd = x.mean(axis=0), x.std(axis=0)
    sd = np.where(sd == 0, 1.0, sd)
    z = (x - mu) / sd
    beta = np.linalg.solve(z.T @ z + alpha * np.eye(z.shape[1]), z.T @ (y - y.mean()))
    return lambda new: y.mean() + ((new - mu) / sd) @ beta


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--split", choices=("dev", "test"), default="test")
    split = ap.parse_args().split
    splits = ("train", split)
    rd, ft = data.readouts(splits), data.features(splits)
    wide = rd.pivot_table(index=["family", "prompt", "split", "seed"], columns="depth", values="nll")
    y = (wide[8] - wide[32]).rename("y").reset_index()
    df = y.merge(ft, on=["family", "prompt", "split", "seed"], validate="one_to_one")
    state = []
    for t in (5, 6, 7, 8):
        for kind in ("step", "step_last"):
            df[f"log_{kind}{t}"] = np.log10(df[f"{kind}{t}"].clip(lower=STEP_FLOOR))
            state.append(f"log_{kind}{t}")
    df["ratio8"] = df.step8 / df.step7.clip(lower=STEP_FLOOR)
    df["ratio_last8"] = df.step_last8 / df.step_last7.clip(lower=STEP_FLOOR)
    state += ["ratio8", "ratio_last8"]
    assert len(state) == 10

    sel = json.loads((data.ROOT / "outputs" / "P5" / "a_selection.json").read_text(encoding="utf-8"))["alphas"]
    tr, ev = df[df.split == "train"], df[df.split == split].copy()
    conf = ridge(tr[CONF].to_numpy(), tr.y.to_numpy(), sel["conf"])
    resid = tr.y.to_numpy() - conf(tr[CONF].to_numpy())
    block = ridge(tr[state].to_numpy(), resid, sel["state"])
    ev["e_mean"] = (ev.y - tr.y.mean()).abs()
    ev["e_conf"] = (ev.y - conf(ev[CONF].to_numpy())).abs()
    ev["e_state"] = (ev.y - conf(ev[CONF].to_numpy()) - block(ev[state].to_numpy())).abs()

    groups = [g for _, g in ev.groupby("family")]                      # families in sorted order
    rng = np.random.default_rng(BOOT_SEED)
    boot = []
    for _ in range(N_BOOT):
        pick = rng.integers(0, len(groups), len(groups))
        e = np.concatenate([groups[i][["e_conf", "e_state"]].to_numpy() for i in pick])
        boot.append(e[:, 0].mean() - e[:, 1].mean())
    mine = {"rows": len(ev), "families": len(groups), "mean of Y": ev.y.mean(), "MAE, training mean": ev.e_mean.mean(), "MAE, confidence": ev.e_conf.mean(),
            "MAE, confidence then state": ev.e_state.mean(), "PRIMARY: MAE(conf) - MAE(state)": ev.e_conf.mean() - ev.e_state.mean(),
            "interval, lower end": float(np.percentile(boot, 2.5)), "interval, upper end": float(np.percentile(boot, 97.5))}

    stored_file = data.ROOT / "outputs" / "P5" / f"forecast_summary{'' if split == 'test' else '_dev'}.json"
    stored = {}
    if stored_file.is_file():
        s = json.loads(stored_file.read_text(encoding="utf-8"))
        stored = {"rows": s["rows"], "families": s["families"], "mean of Y": s["outcome"]["mean"], "MAE, training mean": s["mae"]["mean"], "MAE, confidence": s["mae"]["conf"],
                  "MAE, confidence then state": s["mae"]["state"], "PRIMARY: MAE(conf) - MAE(state)": s["state_vs_conf"]["reduction"],
                  "interval, lower end": s["state_vs_conf"]["ci95"][0], "interval, upper end": s["state_vs_conf"]["ci95"][1]}
    print(f"Primary result recomputed from raw rows ({split} split; penalties conf = {sel['conf']:g}, state block = {sel['state']:g})")
    print(f"{'quantity':38s} {'recomputed':>14s} {'stored':>14s} {'difference':>12s}")
    worst = 0.0
    for k, v in mine.items():
        if k in stored:
            worst = max(worst, abs(v - stored[k]))
            print(f"{k:38s} {v:14.8f} {stored[k]:14.8f} {v - stored[k]:12.2e}")
        else:
            print(f"{k:38s} {v:14.8f} {'(no file)':>14s}")
    if stored:
        print(f"largest difference: {worst:.2e}  ->  {'AGREE' if worst < 1e-6 else 'DIFFERENT'} (tolerance 1e-6)")


if __name__ == "__main__":
    main()
