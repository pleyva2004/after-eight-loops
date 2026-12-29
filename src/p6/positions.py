"""Where the late motion sits: the step of every token position at loops 48 and 64 (phase P6).

Attention in this model is causal, so after one loop the state of a position depends only
on that position and on earlier ones.  The one-loop Jacobian is therefore block triangular
in position, and its eigenvalues are those of the per-position blocks.  A position that
does not settle keeps driving every later position, while earlier positions cannot feel it.
For every run of the split this script records which positions still move at loop 64, and
for the non-settling runs (protocol 7.9) the first position that does not settle.

Descriptive.  Nothing is judged, apart from two checks of the rerun itself: the whole-prefix
steps must reproduce those of P4, and the two prompts of a pair must agree at every position
before their first different token.  No outcome is read or computed (no logits at all).

Run from the project root:
    ./run.sh python src/p6/positions.py --split dev
    ./run.sh python src/p6/positions.py --split test      (after the freeze)
Writes outputs/P6/positions[_dev].csv, positions_summary[_dev].json and positions[_dev].md.
With --limit N only the first N pairs are run and the names get _smoke.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import lm_common as lm  # noqa: E402
from p5 import data  # noqa: E402

OUT = data.ROOT / "outputs" / "P6"
SEEDS = (11, 23, 47)
MAX_DEPTH = 64
EARLY, LATE = 48, 64               # the two loops of the settling ratio (protocol 7.9)
WINDOW = 8                         # loops whose steps enter the back-and-forth index (protocol 7.7)
# Rounding leaves a position that has come to rest with a step of up to about 4e-6 (development
# runs: successive steps then have cosine near -0.5, as differences of independent noise do).
STEP_FLOOR = 1e-5                  # a position whose relative step at loop 64 is below this counts as at rest
ALTERNATION_FLAG = -0.8            # as in topology.py
SUSTAIN_RATIO = 0.9                # an alternating position is "sustained" if its step shrank by less than 10% in 16 loops
RERUN_TOLERANCE = 1e-3             # largest relative difference allowed between these steps and those of P4
DEVICE = "mps"
FIELDS = ["split", "family", "pair", "prompt", "seed", "position", "n_positions", "token", "shared_prefix",
          "step48", "step64", "ratio", "alternation", "share_of_step64"]


@torch.inference_mode()
def run_pair(model, tok, a: dict, b: dict) -> tuple[list[dict], dict]:
    """One batch = one pair x three seeds, laid out exactly as in src/p4/collect.py."""
    ids_a, ids_b = lm.encode(tok, a["text"]), lm.encode(tok, b["text"])
    assert len(ids_a) == len(ids_b), a["pair"]
    n = len(ids_a)
    first_diff = next(i for i in range(n) if ids_a[i] != ids_b[i])
    members = [a] * len(SEEDS) + [b] * len(SEEDS)
    seeds = list(SEEDS) * 2
    ids = torch.tensor([ids_a] * len(SEEDS) + [ids_b] * len(SEEDS), device=DEVICE)
    x0 = torch.cat([lm.init_state(model, s, n) for s in seeds])
    e = lm.embed(model, ids)
    x = x0.to(device=e.device, dtype=e.dtype)
    whole, rel, cosines, prev, energy = {}, {}, [], None, None
    for t in range(1, MAX_DEPTH + 1):
        new = lm.loop_step(model, e, x, t - 1)
        if t in (EARLY, LATE):
            whole[t] = lm.rel_change(new, x).cpu().double().numpy()                    # as P4 recorded it
            size = (new - x).norm(dim=-1)                                              # (6, n)
            rel[t] = (size / x.norm(dim=-1).clamp_min(1e-12)).cpu().double().numpy()
            if t == LATE:
                energy = size.cpu().double().numpy() ** 2
        if t > MAX_DEPTH - WINDOW:
            d = new - x
            if prev is not None:
                cosines.append(torch.nn.functional.cosine_similarity(d, prev, dim=-1).cpu().double().numpy())
            prev = d
        x = new
    alternation = np.mean(cosines, axis=0)                                             # (6, n), 7 cosines each
    tokens_a, tokens_b = ([tok.decode([i]) for i in seq] for seq in (ids_a, ids_b))
    rows = []
    for i, (m, seed) in enumerate(zip(members, seeds)):
        tokens = tokens_a if i < len(SEEDS) else tokens_b
        for p in range(n):
            rows.append({"split": m["split"], "family": m["family"], "pair": m["pair"], "prompt": m["prompt"],
                         "seed": seed, "position": p, "n_positions": n, "token": tokens[p],
                         "shared_prefix": bool(p < first_diff), "step48": rel[EARLY][i, p], "step64": rel[LATE][i, p],
                         "ratio": rel[LATE][i, p] / rel[EARLY][i, p] if rel[EARLY][i, p] > 0 else float("nan"),
                         "alternation": alternation[i, p], "share_of_step64": energy[i, p] / energy[i].sum()})
    # the two prompts of the pair, same seed: positions before the first different token must agree
    k = len(SEEDS)
    gap = 0.0
    if first_diff > 0:
        u, v = rel[LATE][:k, :first_diff], rel[LATE][k:, :first_diff]
        gap = float(np.max(np.abs(u - v) / np.maximum(np.maximum(u, v), 1e-30)))
    check = {"whole": {(m["prompt"], s): (float(whole[EARLY][i]), float(whole[LATE][i]))
                       for i, (m, s) in enumerate(zip(members, seeds))},
             "pair_gap": gap, "first_diff": first_diff}
    return rows, check


def origin_of(g: pd.DataFrame) -> dict | None:
    """First position of a run whose step is above the floor and not shrinking (ratio >= 1)."""
    g = g.sort_values("position")
    open_ = g[(g.step64 >= STEP_FLOOR) & (g.ratio >= 1)]
    if open_.empty:
        return None
    o = open_.iloc[0]
    after, before = g[g.position >= o.position], g[g.position < o.position]
    return {"position": int(o.position), "n_positions": int(o.n_positions), "token": str(o.token),
            "in_shared_prefix": bool(o.shared_prefix), "step64": float(o.step64), "ratio": float(o.ratio),
            "alternation": float(o.alternation),
            "later_positions": int(len(after) - 1),
            "later_positions_not_settling": int(((after.step64 >= STEP_FLOOR) & (after.ratio >= 1)).sum() - 1),
            "later_positions_alternating": int((after.alternation < ALTERNATION_FLAG).sum() - (o.alternation < ALTERNATION_FLAG)),
            "share_of_step64_from_origin_on": float(after.share_of_step64.sum()),
            "largest_step64_before": float(before.step64.max()) if len(before) else 0.0}


def sustained(g: pd.DataFrame) -> pd.DataFrame:
    """Positions on a sustained alternation: back and forth, above the floor, and hardly shrinking."""
    return g[(g.step64 >= STEP_FLOOR) & (g.alternation < ALTERNATION_FLAG) & (g.ratio >= SUSTAIN_RATIO)].sort_values("position")


def quantiles(v) -> dict:
    v = np.asarray(list(v), dtype=float)
    return {"n": int(v.size), **({q: float(np.quantile(v, x)) for q, x in
                                 (("min", 0), ("q25", 0.25), ("median", 0.5), ("q75", 0.75), ("max", 1))} if v.size else {})}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--split", choices=("dev", "test"), required=True)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    data.check((args.split,))
    sfx = ("" if args.split == "test" else "_dev") + ("_smoke" if args.limit else "")
    start = time.time()

    pr = data.prompts()
    pr = pr[pr.split == args.split].sort_values("prompt")
    pairs = [(g.iloc[0].to_dict(), g.iloc[1].to_dict()) for _, g in pr.groupby("pair", sort=True)]
    assert all(len(g) == 2 for _, g in pr.groupby("pair"))
    if args.limit:
        pairs = pairs[: args.limit]
    steps = data.loops((args.split,)).pivot_table(index=["prompt", "seed"], columns="t", values="step")

    model, tok = lm.load(DEVICE)
    rows, whole, pair_gap = [], {}, 0.0
    for i, (a, b) in enumerate(pairs, 1):
        r, c = run_pair(model, tok, a, b)
        rows += r
        whole.update(c["whole"])
        pair_gap = max(pair_gap, c["pair_gap"])
        if i % 10 == 0 or i == len(pairs):
            print(f"  pair {i}/{len(pairs)}, {time.time() - start:.0f} s", flush=True)
    df = pd.DataFrame(rows)[FIELDS]
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / f"positions{sfx}.csv", index=False, float_format="%.9g")

    # ---- the rerun against P4 (whole-prefix steps at loops 48 and 64)
    rerun = max(abs(v[j] - steps.loc[k, t]) / steps.loc[k, t] for k, v in whole.items() for j, t in enumerate((EARLY, LATE)))
    assert rerun <= RERUN_TOLERANCE, f"steps differ from P4 by {rerun:.3g} (relative)"
    ratio = {k: steps.loc[k, LATE] / steps.loc[k, EARLY] for k in whole}               # P4's values: the protocol's label

    # ---- per run
    runs = []
    for (prompt, seed), g in df.groupby(["prompt", "seed"], sort=True):
        top, sus = g.loc[g.step64.idxmax()], sustained(g)
        runs.append({"prompt": prompt, "seed": int(seed), "family": g.family.iloc[0], "pair": g.pair.iloc[0],
                     "r": float(ratio[(prompt, seed)]), "non_settling": bool(ratio[(prompt, seed)] >= 1),
                     "origin": origin_of(g), "n_positions": int(g.n_positions.iloc[0]),
                     "position_of_largest_step64": int(top.position), "largest_step64": float(top.step64),
                     "alternation_at_largest_step64": float(top.alternation), "ratio_at_largest_step64": float(top.ratio),
                     "sustained_alternation": None if sus.empty else {
                         "first_position": int(sus.position.iloc[0]), "token": str(sus.token.iloc[0]),
                         "in_shared_prefix": bool(sus.shared_prefix.iloc[0]), "step64": float(sus.step64.iloc[0]),
                         "ratio": float(sus.ratio.iloc[0]), "positions": int(len(sus))},
                     "share_of_step64_at_last_position": float(g.sort_values("position").share_of_step64.iloc[-1]),
                     "positions_at_rest": int((g.step64 < STEP_FLOOR).sum())})
    ns = [r for r in runs if r["non_settling"]]
    st = [r for r in runs if not r["non_settling"]]
    with_origin = [r for r in ns if r["origin"]]
    by_family: dict = {}
    for r in with_origin:
        o = r["origin"]
        by_family.setdefault(r["family"], {}).setdefault(f"position {o['position']} ({o['token']!r})", 0)
        by_family[r["family"]][f"position {o['position']} ({o['token']!r})"] += 1
    sus_runs = [r for r in runs if r["sustained_alternation"]]
    sus_family: dict = {}
    for r in sus_runs:
        o = r["sustained_alternation"]
        key = f"position {o['first_position']} ({o['token']!r})"
        sus_family.setdefault(r["family"], {}).setdefault(key, 0)
        sus_family[r["family"]][key] += 1
    same_place = {}                      # does the place depend on the seed?  per prompt: the set of first positions over seeds
    for r in sus_runs:
        same_place.setdefault(r["prompt"], []).append(r["sustained_alternation"]["first_position"])
    summary = {
        "split": args.split, "pairs": len(pairs), "runs": len(runs), "seconds": round(time.time() - start),
        "settings": {"step_floor": STEP_FLOOR, "loops": [EARLY, LATE], "window": WINDOW, "alternation_flag": ALTERNATION_FLAG,
                     "sustain_ratio": SUSTAIN_RATIO},
        "checks": {"largest relative difference of whole-prefix steps from P4": float(rerun),
                   "largest relative difference between the prompts of a pair before their first different token": float(pair_gap)},
        "non_settling": {
            "runs": len(ns), "with_a_first_unsettled_position": len(with_origin),
            "first_unsettled_position_in_shared_prefix": int(sum(r["origin"]["in_shared_prefix"] for r in with_origin)),
            "first_unsettled_position_is_last_position": int(sum(r["origin"]["position"] == r["n_positions"] - 1 for r in with_origin)),
            "first_unsettled_position_alternates": int(sum(r["origin"]["alternation"] < ALTERNATION_FLAG for r in with_origin)),
            "every_later_position_also_unsettled": int(sum(r["origin"]["later_positions_not_settling"] == r["origin"]["later_positions"] for r in with_origin)),
            "share_of_step64_from_first_unsettled_position_on": quantiles(r["origin"]["share_of_step64_from_origin_on"] for r in with_origin),
            "largest_step64_before_it": quantiles(r["origin"]["largest_step64_before"] for r in with_origin),
            "relative_place_of_first_unsettled_position": quantiles(r["origin"]["position"] / (r["n_positions"] - 1) for r in with_origin),
            "by_family": by_family},
        "settling": {
            "runs": len(st), "with_an_unsettled_position": int(sum(r["origin"] is not None for r in st)),
            "largest_step64_of_any_position": quantiles(r["largest_step64"] for r in st)},
        "sustained_alternation": {
            "runs_with_such_a_position": len(sus_runs),
            "of_them_non_settling": int(sum(r["non_settling"] for r in sus_runs)),
            "non_settling_runs_without_one": int(sum(r["sustained_alternation"] is None for r in ns)),
            "first_such_position_in_shared_prefix": int(sum(r["sustained_alternation"]["in_shared_prefix"] for r in sus_runs)),
            "prompts": len(same_place),
            "prompts_with_all_three_seeds": int(sum(len(v) == len(SEEDS) for v in same_place.values())),
            "prompts_with_the_same_first_position_in_every_such_seed": int(sum(len(set(v)) == 1 for v in same_place.values())),
            "step64_at_first_such_position": quantiles(r["sustained_alternation"]["step64"] for r in sus_runs),
            "by_family": sus_family},
        "all_runs": {"share_of_step64_at_last_position": quantiles(r["share_of_step64_at_last_position"] for r in runs),
                     "positions_at_rest": quantiles(r["positions_at_rest"] for r in runs)},
        "runs_detail": runs,
    }
    (OUT / f"positions_summary{sfx}.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")

    # ---- table
    n_, s_, a_ = summary["non_settling"], summary["settling"], summary["sustained_alternation"]
    L = [f"# Where the late motion sits ({args.split} split)", "",
         "Written by `src/p6/positions.py`. Steps are relative changes of one position's state in one loop, single precision. "
         f"A position counts as unsettled if its step at loop 64 is at least {STEP_FLOOR:g} and not smaller than at loop 48.", "",
         f"Checks of the rerun: whole-prefix steps differ from those of P4 by at most {rerun:.2e} (relative); "
         f"the two prompts of a pair differ by at most {pair_gap:.2e} (relative) before their first different token.", "",
         f"Non-settling runs: {n_['runs']} of {len(runs)}. A first unsettled position exists in {n_['with_a_first_unsettled_position']}; "
         f"it lies before the pair's first different token in {n_['first_unsettled_position_in_shared_prefix']}, is the last position in "
         f"{n_['first_unsettled_position_is_last_position']}, and alternates (index below {ALTERNATION_FLAG}) in {n_['first_unsettled_position_alternates']}. "
         f"Every later position is unsettled too in {n_['every_later_position_also_unsettled']}.", "",
         f"Settling runs: {s_['runs']}; {s_['with_an_unsettled_position']} of them have at least one unsettled position.", "",
         f"Sustained alternation (a position above the floor whose back-and-forth index is below {ALTERNATION_FLAG} and whose step at loop 64 is at least "
         f"{SUSTAIN_RATIO:g} of its step at loop 48): {a_['runs_with_such_a_position']} of {len(runs)} runs have such a position, {a_['of_them_non_settling']} of them non-settling; "
         f"{a_['non_settling_runs_without_one']} non-settling runs have none. These runs come from {a_['prompts']} prompts; in {a_['prompts_with_all_three_seeds']} of them all three seeds show it, "
         f"and in {a_['prompts_with_the_same_first_position_in_every_such_seed']} the first such position is the same in every seed that shows it. "
         f"By family: {a_['by_family']}.", ""]
    if with_origin:
        L += ["| Run | Seed | Family | step(64)/step(48) | First unsettled position | Token there | Before the first different token | Its step at loop 64 | Its back-and-forth index | Largest step before it | Share of the step from it on | Later positions unsettled |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in sorted(with_origin, key=lambda r: (r["family"], r["prompt"], r["seed"])):
            o = r["origin"]
            L.append(f"| {r['prompt']} | {r['seed']} | {r['family']} | {r['r']:.3f} | {o['position']} of 0 to {o['n_positions'] - 1} | `{o['token']}` | "
                     f"{'yes' if o['in_shared_prefix'] else 'no'} | {o['step64']:.3g} | {o['alternation']:.3f} | {o['largest_step64_before']:.2e} | "
                     f"{o['share_of_step64_from_origin_on']:.4f} | {o['later_positions_not_settling']}/{o['later_positions']} |")
        L.append("")
    (OUT / f"positions{sfx}.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    print(f"wrote {len(df)} rows for {len(runs)} runs in {time.time() - start:.0f} s -> outputs/P6/positions{sfx}.csv")


if __name__ == "__main__":
    main()
