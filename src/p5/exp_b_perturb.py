"""Experiment B: do small perturbations of the depth-8 state persist?

For each selected prompt and seed the loop is run to depth 8.  The last-position state is
then displaced along a random unit direction by a chosen fraction of its own length, and
the loop continues to depth 32.  One batch holds the unperturbed run twice (reference and
sham) and nine perturbed runs (three directions x three sizes), so every comparison is
made inside one batch layout.

Run from the project root:
  ./run.sh python src/p5/exp_b_perturb.py --split dev        (development; no restriction)
  ./run.sh python src/p5/exp_b_perturb.py --split test       (only after src/p5/freeze.py)
Writes outputs/P5/perturbations[_dev].csv and perturbation_curves[_dev].csv.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import lm_common as lm  # noqa: E402
import lm_extra as lx  # noqa: E402
from p5 import data  # noqa: E402

OUT = lm.ROOT / "outputs" / "P5"
DEVICE = "mps"
T_PERTURB, T_END = 8, 32
READ = (8, 16, 32)
MAGNITUDES = (1e-3, 1e-2, 1e-1)
DIRECTIONS = (1, 2, 3)
PAIRS_PER_FAMILY = 2


def subset(split: str) -> pd.DataFrame:
    """The two lowest-numbered pairs of every family in the split, both prompts of each."""
    pr = data.prompts()
    pr = pr[pr.split == split]
    keep = pr.groupby("family").pair.apply(lambda s: sorted(set(s))[:PAIRS_PER_FAMILY]).explode()
    return pr[pr.pair.isin(set(keep))].sort_values("prompt").reset_index(drop=True)


def direction_seed(k: int, prompt: str, seed: int) -> int:
    return 1_000_000 * k + 100 * int(prompt[1:]) + seed


def run_one(model, tok, row, seed: int, magnitudes=MAGNITUDES) -> tuple[list, list]:
    ids = lx.ids_tensor(lm.encode(tok, row.text), DEVICE)
    x0 = lm.init_state(model, seed, ids.shape[1])
    e, x8 = lx.run_to(model, ids, x0, T_PERTURB)
    h = x8[0, -1]
    conds = [(0, 0.0), (0, 0.0)] + [(k, m) for k in DIRECTIONS for m in magnitudes]
    xb = x8.expand(len(conds), -1, -1).clone()
    for r, (k, m) in enumerate(conds):
        if k:
            u = lx.unit_direction(direction_seed(k, row.prompt, seed), h.numel()).to(device=h.device, dtype=h.dtype)
            xb[r, -1] = h + (m * h.norm()) * u
    # the Apple GPU has no double precision, so norms are taken on the CPU
    realized = ((xb[:, -1] - h).cpu().double().norm(dim=1) / h.cpu().double().norm()).numpy()   # after casting

    def measure(t, x):
        last = x[:, -1].cpu().double()
        dist = ((last - last[0]).norm(dim=1) / last[0].norm()).numpy()
        earlier = float((x[:, :-1] - x[:1, :-1]).abs().max()) if x.shape[1] > 1 else 0.0
        return t, dist, earlier

    lg8 = lm.decode(model, xb)[:, -1].float().cpu()
    res = lx.continue_loop(model, e.expand(len(conds), -1, -1), xb, T_PERTURB, T_END, READ, each_loop=measure)
    res["logits"][T_PERTURB] = lg8
    per_loop = {T_PERTURB: (realized, 0.0), **{t: (d, ear) for t, d, ear in res["each"]}}

    key = {"split": row.split, "family": row.family, "pair": row.pair, "prompt": row.prompt, "seed": seed}
    rows, curves = [], []
    for d in READ:
        outs = [lm.readout(res["logits"][d][r], row.target_token_id, row.other_token_id) for r in range(len(conds))]
        ref = outs[0]
        m_ref = ref["logit_target"] - ref["logit_other"]
        for r, (k, m) in enumerate(conds):
            if r == 0:
                continue                      # row 0 is the reference itself
            o = outs[r]
            margin = o["logit_target"] - o["logit_other"]
            dist = float(per_loop[d][0][r])
            rows.append({**key, "direction": k, "magnitude": m, "realized": float(realized[r]), "depth": d,
                         "distance": dist, "amplification": dist / realized[r] if realized[r] > 0 else np.nan,
                         "margin_ref": m_ref, "margin": margin, "flip": int((margin > 0) != (m_ref > 0)),
                         "nll_ref": ref["nll"], "nll": o["nll"], "top_changed": int(o["top_token"] != ref["top_token"]),
                         "max_abs_logit_change": float((res["logits"][d][r] - res["logits"][d][0]).abs().max()),
                         "earlier_positions_max_abs_diff": float(per_loop[d][1])})
    for t in range(T_PERTURB, T_END + 1):
        for r, (k, m) in enumerate(conds):
            if k:
                curves.append({"prompt": row.prompt, "seed": seed, "direction": k, "magnitude": m, "t": t,
                               "distance": float(per_loop[t][0][r]),
                               "amplification": float(per_loop[t][0][r] / realized[r])})
    return rows, curves


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=("dev", "test"), required=True)
    ap.add_argument("--limit", type=int, default=0, help="only the first N prompts (smoke test)")
    args = ap.parse_args()
    data.check((args.split,))
    sub = subset(args.split)
    if args.limit:
        sub = sub.head(args.limit)
    model, tok = lm.load(DEVICE)
    rows, curves, t0 = [], [], time.time()
    for n, row in enumerate(sub.itertuples(), 1):
        for seed in data.SEEDS:
            r, c = run_one(model, tok, row, seed)
            rows += r
            curves += c
        if n % 8 == 0 or n == len(sub):
            print(f"  {n}/{len(sub)} prompts, {time.time() - t0:.0f} s", flush=True)
    suffix = "" if args.split == "test" and not args.limit else f"_{args.split}" + ("_smoke" if args.limit else "")
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT / f"perturbations{suffix}.csv", index=False, float_format="%.9g", lineterminator="\n")
    pd.DataFrame(curves).to_csv(OUT / f"perturbation_curves{suffix}.csv", index=False, float_format="%.9g", lineterminator="\n")
    print(f"wrote {len(rows)} rows for {len(sub)} prompts ({sub.pair.nunique()} pairs, {sub.family.nunique()} families) "
          f"x {len(data.SEEDS)} seeds in {time.time() - t0:.0f} s -> outputs/P5/perturbations{suffix}.csv")


if __name__ == "__main__":
    main()
