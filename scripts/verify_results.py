#!/usr/bin/env python3
"""Recompute held-out point estimates from saved rows using only Python 3.

Run from the repository root: python3 scripts/verify_results.py
This checks scores and matched comparisons. It does not rerun model inference,
fit the forecasting models or reconstruct the family bootstrap intervals.
"""

import csv
import hashlib
import json
import sys
from collections import Counter
from math import isclose
from pathlib import Path
from statistics import mean


def read(name):
    with (Path("outputs") / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def index(rows, id_field="prompt"):
    """Match by prompt or sentence and seed, never by row order."""
    result = {}
    for row in rows:
        key = (row[id_field], row["seed"])
        require(key not in result, f"duplicate key {key}")
        result[key] = row
    return result


def check(label, actual, expected, digits=0):
    # Compare at the precision reported in the paper or results tables.
    require(round(actual, digits) == expected,
            f"{label}: got {actual}, expected {expected}")
    print(f"  {label}: {actual:.{digits}f}")


def main():
    frozen = json.loads(Path("outputs/P5/selection.json").read_text(encoding="utf-8"))["hashes"]
    controls = {"outputs/P4/controls.jsonl", "outputs/P4/controls_dev.jsonl"}
    missing = {name for name in frozen if not Path(name).is_file()}
    require(len(frozen) == 31 and missing <= controls, f"unexpected freeze manifest or missing files: {missing}")
    for name in frozen.keys() - missing:
        require(hashlib.sha256(Path(name).read_bytes()).hexdigest() == frozen[name],
                f"changed since selection: {name}")
    print(f"Freeze check: {len(frozen) - len(missing)} hashes match, "
          f"{len(missing)} optional WikiText-2 files absent.")

    raw = read("P4/readouts.csv")
    test = [r for r in raw if r["split"] == "test"]
    families = {r["family"] for r in test}
    require(families.isdisjoint(r["family"] for r in raw if r["split"] != "test"),
            "test family also appears in training or development")
    early, late = [index(r for r in test if r["depth"] == d) for d in ("8", "32")]
    require(early.keys() == late.keys(), "unpaired depth-8 and depth-32 readouts")
    require(Counter(r["family"] for r in early.values()) == dict.fromkeys(families, 30),
            "expected 30 runs per held-out family")
    require({s for _, s in early} == {"11", "23", "47"}, "unexpected test seeds")
    print("Held-out sample")
    check("Template families", len(families), 12)
    check("Distinct prompts", len({p for p, _ in early}), 120)
    check("Prompt-seed runs", len(early), 360)

    print("Forecast of loss reduction from loop 8 to 32 (nats)")
    gain = {k: float(early[k]["nll"]) - float(late[k]["nll"]) for k in early}
    check("Runs with lower loss at 32", sum(g > 0 for g in gain.values()), 210)
    check("Mean NLL(8) minus NLL(32)", mean(gain.values()), -0.1134, 4)
    forecast = index(read("P5/forecast.csv"))
    require(forecast.keys() == gain.keys(), "forecast sample differs from readouts")
    for k, r in forecast.items():
        require(r["split"] == "test" and r["family"] == early[k]["family"]
                and isclose(float(r["y"]), gain[k], abs_tol=1e-7),
                f"forecast target or family differs for {k}")
    mae = {m: mean(abs(float(r["pred_" + m]) - gain[k]) for k, r in forecast.items())
           for m in ("mean", "conf", "state")}
    check("Training-mean MAE", mae["mean"], 0.3028, 4)
    check("Confidence MAE", mae["conf"], 0.2857, 4)
    check("Confidence plus motion MAE", mae["state"], 0.2857, 4)
    check("MAE reduction from adding motion", mae["conf"] - mae["state"], 0.00001, 5)

    print("Activation patches at loop 32 (two-name preference)")
    patches = read("P5/interventions.csv")
    eligible = {k for k, r in late.items() if float(r["logit_target"]) > float(r["logit_other"])}
    check("Initially correct among the two names", len(eligible), 357)
    for condition, expected in (("target", 0), ("target_sustained", 333)):
        rows = index(r for r in patches if r["depth"] == "32" and r["condition"] == condition)
        require(rows.keys() == late.keys(), f"wrong sample for {condition}")
        require({k for k, r in rows.items() if float(r["margin_clean"]) > 0} == eligible,
                f"clean preferences differ for {condition}")
        flips = sum(float(rows[k]["margin"]) < 0 for k in eligible)
        check(f"{condition} flips out of {len(eligible)}", flips, expected)

    print("Weight edits (full-vocabulary top-1)")
    edits = read("P6/edits.csv")

    def select(condition, kind="ioi", depth="32"):
        return index((r for r in edits if r["condition"] == condition
                      and r["kind"] == kind and r["depth"] == depth), "item")

    correct = {}
    for d, reference, expected in (("8", early, 329), ("32", late, 312)):
        base = select("unedited", depth=d)
        require(base.keys() == reference.keys() and all(
            isclose(float(r["nll"]), float(reference[k]["nll"]), abs_tol=1e-7)
            for k, r in base.items()), f"unedited losses differ at loop {d}")
        correct[d] = {k for k, r in base.items() if int(r["top_correct"])}
        check(f"Unedited correct at loop {d} out of 360", len(correct[d]), expected)
    check("Wrong to correct", len(correct["32"] - correct["8"]), 11)
    check("Correct to wrong", len(correct["8"] - correct["32"]), 28)
    check("Correct at both depths", len(correct["8"] & correct["32"]), 301)
    check("Wrong at both depths", len(late.keys() - (correct["8"] | correct["32"])), 20)
    for condition, expected in (("targeted", 336), ("random_subspace_gradient", 333),
                                ("random", 312)):
        edited = select(condition)
        require(edited.keys() == late.keys(), f"wrong edit sample for {condition}")
        check(f"{condition} correct at loop 32 out of 360",
              sum(int(r["top_correct"]) for r in edited.values()), expected)
        if condition == "targeted":
            delta = mean(float(r["nll"]) - float(late[k]["nll"]) for k, r in edited.items())
            check("Targeted minus unedited task NLL (nats)", delta, -0.2162, 4)
    before, after = [select(c, "control") for c in ("unedited", "targeted")]
    require(before.keys() == after.keys() and len(before) == 100, "unpaired control sentences")
    delta = mean(float(after[k]["nll"]) - float(before[k]["nll"]) for k in before)
    check("Mean change on 100 control sentences (nats/token)", delta, 0.0015, 4)
    print("All point-estimate checks passed.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, KeyError, ValueError, csv.Error) as error:
        sys.exit(f"Verification failed: {error}")
