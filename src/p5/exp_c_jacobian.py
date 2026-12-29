"""Experiment C: what does the local derivative of one loop predict?

For each selected prompt (seed 11) the clean trajectory H_0 ... H_32 is computed and kept.
J_t denotes the Jacobian of loop t + 1 at H_t with the input held fixed, so a small change
d of H_t becomes J_t d in H_{t+1}.  Two blocks are used:
  last  the 5280 x 5280 block for the last position (earlier positions never depend on it,
        so this block alone governs changes made at the last position, as in experiment B)
  full  the Jacobian with respect to the whole prefix state
Products J v and J^T u come from reverse-mode differentiation (linops.autograd_ops).

Measured:
  sigma_max      largest singular value of J_8, J_16, J_32 (power iteration)
  fd_check       |J v| against a central finite difference, for the top singular direction
                 and for the three random directions of experiment B
  product        largest singular value of J_15...J_8 and J_31...J_8 (last block)
  predicted      |J_{t-1}...J_8 v| for the three directions of experiment B, at every loop,
                 in the same relative units as B's amplification
  eigenvalue     the three eigenvalues of largest modulus of J_8, J_16, J_32 (Arnoldi)

A second set of runs tests whether the local eigenvalues tell settling from non-settling
runs.  Among the runs of the split with seed 11, the script takes the four with the largest
and the four with the smallest ratio step(64) / step(48) (whole-prefix steps from P4) and
computes sigma_max and the leading eigenvalues of J_32 and J_48 for them.  The choice is
made by this rule inside the script; nobody picks the runs by hand.

Run from the project root:
  ./run.sh python src/p5/exp_c_jacobian.py --split dev
  ./run.sh python src/p5/exp_c_jacobian.py --split test      (only after src/p5/freeze.py)
Writes outputs/P5/jacobians[_dev].csv and jacobian_curves[_dev].csv.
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
from p5 import data, linops  # noqa: E402
from p5.exp_b_perturb import DIRECTIONS, direction_seed  # noqa: E402

OUT = lm.ROOT / "outputs" / "P5"
DEVICE = "mps"
SEED = 11
T0, T_END = 8, 32
ONE_LOOP_DEPTHS = (8, 16, 32)
PRODUCT_ENDS = (16, 32)
FD_EPS = 1e-3
POWER = {"tol": 1e-4, "max_iter": 60}
POWER_PRODUCT = {"tol": 1e-3, "max_iter": 25}
ARNOLDI = {"k": 3, "tol": 1e-3, "ncv": 24, "maxiter": 300}
EXTREME_N = 4                        # runs taken from each end of the settling ratio
EXTREME_DEPTHS = (32, 48)


def subset(split: str) -> pd.DataFrame:
    """The lowest-numbered prompt of the lowest-numbered pair of every family in the split."""
    pr = data.prompts()
    pr = pr[pr.split == split].sort_values("prompt")
    return pr.groupby("family").head(1).reset_index(drop=True)


def extremes(split: str, n: int = EXTREME_N) -> list:
    """[(prompt row, tag, ratio)]: the N runs (seed 11) with the largest and the N with the smallest
    step(64) / step(48), whole prefix."""
    lp = data.loops((split,))
    w = lp[lp.seed == SEED].pivot_table(index="prompt", columns="t", values="step")
    ratio = (w[64] / w[48]).sort_values()
    pr = data.prompts().set_index("prompt", drop=False)
    picks = [(q, "extreme_low") for q in ratio.index[:n]] + [(q, "extreme_high") for q in ratio.index[-n:]]
    return [(pr.loc[q], tag, float(ratio[q])) for q, tag in picks]


def one_loop(model, e, traj, t, add, prompt_number: int, width: int):
    """sigma_max and leading eigenvalues of J_t, last block and full state.  Returns the last-block result."""
    jvp, vjp = linops.autograd_ops(last_fn(model, e, traj[t], t), traj[t][0, -1])
    g = torch.Generator(device="cpu").manual_seed(1000 + prompt_number)
    res = linops.power_sigma(jvp, vjp, torch.randn(width, generator=g).to(DEVICE), **POWER)
    add("sigma_max", res["sigma"], depth_from=t, depth_to=t + 1, iterations=res["iterations"],
        residual=res["residual"], converged=res["converged"])
    jf, vf = linops.autograd_ops(full_fn(model, e, t), traj[t])
    gf = torch.Generator(device="cpu").manual_seed(2000 + prompt_number)
    resf = linops.power_sigma(jf, vf, torch.randn(traj[t].shape, generator=gf).to(DEVICE), **POWER)
    add("sigma_max", resf["sigma"], block="full", depth_from=t, depth_to=t + 1, iterations=resf["iterations"],
        residual=resf["residual"], converged=resf["converged"])
    for block, (jv, shape) in {"last": (jvp, (width,)), "full": (jf, tuple(traj[t].shape))}.items():
        def mv(x, jv=jv, shape=shape):
            return jv(torch.tensor(x, dtype=torch.float32, device=DEVICE).view(shape)).cpu().double().numpy().ravel()
        for i, ev in enumerate(linops.leading_eigs(mv, int(np.prod(shape)), **ARNOLDI), 1):
            add("eigenvalue", ev["modulus"], block=block, depth_from=t, depth_to=t + 1, direction=f"rank{i}",
                iterations=ev["matvecs"], residual=ev["residual"], converged=ev["converged"],
                note=f"real {ev['real']:.6g} imag {ev['imag']:.6g}")
    return res


def run_extreme(model, tok, row, tag: str, ratio: float) -> list:
    ids = lx.ids_tensor(lm.encode(tok, row.text), DEVICE)
    e, _, traj = lx.run_to(model, ids, lm.init_state(model, SEED, ids.shape[1]), max(EXTREME_DEPTHS) + 1, keep=True)
    key = {"set": tag, "split": row.split, "family": row.family, "pair": row.pair, "prompt": row.prompt, "seed": SEED}
    rows = []

    def add(quantity, value, **kw):
        rows.append({**key, "quantity": quantity, "block": kw.pop("block", "last"), "depth_from": kw.pop("depth_from"),
                     "depth_to": kw.pop("depth_to"), "direction": kw.pop("direction", ""), "value": value,
                     "iterations": kw.pop("iterations", ""), "residual": kw.pop("residual", ""),
                     "converged": kw.pop("converged", ""), "note": kw.pop("note", "")})

    add("step_ratio_64_over_48", ratio, block="full", depth_from=48, depth_to=64)
    for t in EXTREME_DEPTHS:
        one_loop(model, e, traj, t, add, int(row.prompt[1:]), traj[0].shape[-1])
        # two loops together, J_{t+1} J_t: the right object if the state alternates between two places
        shape = tuple(traj[t].shape)
        j1, _ = linops.autograd_ops(full_fn(model, e, t), traj[t])
        j2, _ = linops.autograd_ops(full_fn(model, e, t + 1), traj[t + 1])

        def mv(x):
            v = torch.tensor(x, dtype=torch.float32, device=DEVICE).view(shape)
            return j2(j1(v)).cpu().double().numpy().ravel()
        for i, ev in enumerate(linops.leading_eigs(mv, int(np.prod(shape)), **ARNOLDI), 1):
            add("eigenvalue_two_loops", ev["modulus"], block="full", depth_from=t, depth_to=t + 2, direction=f"rank{i}",
                iterations=ev["matvecs"], residual=ev["residual"], converged=ev["converged"],
                note=f"real {ev['real']:.6g} imag {ev['imag']:.6g}")
    return rows


def last_fn(model, e, x_full, t):
    """h -> last-position output of loop t + 1 when the last position of H_t is h."""
    base = x_full[:, :-1].detach()

    def fn(h):
        return lm.loop_step(model, e, torch.cat([base, h.view(1, 1, -1)], dim=1), t)[0, -1]
    return fn


def full_fn(model, e, t):
    return lambda x: lm.loop_step(model, e, x, t)


def run_one(model, tok, row) -> tuple[list, list]:
    ids = lx.ids_tensor(lm.encode(tok, row.text), DEVICE)
    x0 = lm.init_state(model, SEED, ids.shape[1])
    e, _, traj = lx.run_to(model, ids, x0, T_END + 1, keep=True)      # traj[t] = H_t, t = 0 ... 33
    width = traj[0].shape[-1]
    key = {"set": "fixed", "split": row.split, "family": row.family, "pair": row.pair, "prompt": row.prompt, "seed": SEED}
    rows, curves = [], []

    def add(quantity, value, **kw):
        rows.append({**key, "quantity": quantity, "block": kw.pop("block", "last"), "depth_from": kw.pop("depth_from"),
                     "depth_to": kw.pop("depth_to"), "direction": kw.pop("direction", ""), "value": value,
                     "iterations": kw.pop("iterations", ""), "residual": kw.pop("residual", ""),
                     "converged": kw.pop("converged", ""), "note": kw.pop("note", "")})

    ops_last = {t: linops.autograd_ops(last_fn(model, e, traj[t], t), traj[t][0, -1]) for t in range(T0, T_END)}
    g = torch.Generator(device="cpu").manual_seed(1000 + int(row.prompt[1:]))
    start = torch.randn(width, generator=g).to(DEVICE)
    tops = {}

    clock = time.time()

    def stage(name):
        nonlocal clock
        print(f"      {row.prompt} {name}: {time.time() - clock:.0f} s", flush=True)
        clock = time.time()

    # one-loop Jacobians: largest singular value and leading eigenvalues, last block and full state
    for t in ONE_LOOP_DEPTHS:
        tops[t] = one_loop(model, e, traj, t, add, int(row.prompt[1:]), width)
        stage(f"one-loop Jacobian at depth {t}")

    # directional gains against central finite differences (single precision), at depths 8 and 16
    dirs = {f"random{k}": lx.unit_direction(direction_seed(k, row.prompt, SEED), width).to(device=DEVICE, dtype=torch.float32)
            for k in DIRECTIONS}
    for t in (8, 16):
        fn, h = last_fn(model, e, traj[t], t), traj[t][0, -1]
        for name, v in {"top": tops[t]["v"], **dirs}.items():
            with torch.no_grad():
                step = FD_EPS * h.norm()
                fd = float(((fn(h + step * v) - fn(h - step * v)) / (2 * step)).norm())
            ad = float(ops_last[t][0](v).norm())
            add("fd_check", abs(ad - fd) / ad, depth_from=t, depth_to=t + 1, direction=name,
                note=f"autodiff {ad:.6g} finite difference {fd:.6g} eps {FD_EPS:g} of the state length")

    stage("finite-difference checks")
    # products along the trajectory from depth 8 (last block)
    for t_end in PRODUCT_ENDS:
        jvp, vjp = linops.chain([ops_last[t] for t in range(T0, t_end)])
        res = linops.power_sigma(jvp, vjp, start, **POWER_PRODUCT)
        add("sigma_max_product", res["sigma"], depth_from=T0, depth_to=t_end, iterations=res["iterations"],
            residual=res["residual"], converged=res["converged"])
        # what the product does to the direction most stretched by the first loop
        add("gain_of_top_direction", float(jvp(tops[T0]["v"]).norm()), depth_from=T0, depth_to=t_end, direction="top of J_8")

    stage("products along the path")
    # predicted growth of experiment B's perturbations, loop by loop (relative units, as in B)
    n8 = float(traj[T0][0, -1].cpu().double().norm())
    for name, v in dirs.items():
        d = v.clone()
        for t in range(T0, T_END):
            d = ops_last[t][0](d)
            rel = float(d.cpu().double().norm()) * n8 / float(traj[t + 1][0, -1].cpu().double().norm())
            curves.append({"prompt": row.prompt, "seed": SEED, "direction": int(name[-1]), "t": t + 1,
                           "predicted_amplification": rel})
            if t + 1 in PRODUCT_ENDS:
                add("predicted_amplification", rel, depth_from=T0, depth_to=t + 1, direction=name)
    return rows, curves


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=("train", "dev", "test"), required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--extremes-only", action="store_true", help="development: only the runs from the two ends of settling")
    args = ap.parse_args()
    data.check((args.split,))
    sub = subset(args.split)
    if args.limit:
        sub = sub.head(args.limit)
    if args.extremes_only:
        sub = sub.head(0)
    model, tok = lm.load(DEVICE)
    rows, curves, t0 = [], [], time.time()
    for n, row in enumerate(sub.itertuples(), 1):
        r, c = run_one(model, tok, row)
        rows += r
        curves += c
        print(f"  {n}/{len(sub)} prompts, {time.time() - t0:.0f} s", flush=True)
    ext = extremes(args.split, args.limit or EXTREME_N)
    for n, (row, tag, ratio) in enumerate(ext, 1):
        rows += run_extreme(model, tok, row, tag, ratio)
        print(f"  extreme {n}/{len(ext)} ({tag}), {time.time() - t0:.0f} s", flush=True)
    suffix = "" if args.split == "test" and not args.limit else f"_{args.split}" + ("_smoke" if args.limit else "")
    suffix += "_extremes" if args.extremes_only else ""
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT / f"jacobians{suffix}.csv", index=False, float_format="%.9g", lineterminator="\n")
    pd.DataFrame(curves).to_csv(OUT / f"jacobian_curves{suffix}.csv", index=False, float_format="%.9g", lineterminator="\n")
    print(f"wrote {len(rows)} rows for {len(sub)} prompts in {time.time() - t0:.0f} s -> outputs/P5/jacobians{suffix}.csv; "
          f"precision float32 on {DEVICE}")


if __name__ == "__main__":
    main()
