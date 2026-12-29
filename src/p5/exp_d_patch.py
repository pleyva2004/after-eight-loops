"""Experiment D: can a targeted intervention on the state change the answer?

The two prompts of a matched pair differ in one word and have opposite answers, so each
is the other's counterfactual DONOR.  At depth 8 the last-position state of the original
prompt is patched inside a chosen subspace U (orthonormal columns): its coordinates along
U are removed and the donor's coordinates are put in their place,

    h  ->  h - U U^T h + U U^T h_donor ,

and the loop then continues to depth 32 with the original prompt as input.

Conditions, all in one batch with the same initial state:
  unchanged          no intervention (the reference)
  self               the patch with the prompt as its own donor (a sham through the same code)
  target             the patch with the selected subspace, applied once at depth 8
  random             the same with a random subspace of the same dimension
  random_matched     a displacement along that random subspace, enlarged to the same length as
                     the displacement made by the selected-subspace patch
  full               the whole last-position state replaced by the donor's, once at depth 8
  target_sustained   the selected-subspace patch repeated after every loop 8 ... 32, each
                     time with the donor's state at that loop

Candidate subspaces come from TRAINING pairs only (states saved by P4, depth 8, last
position): "dm1" is the mean difference between the two members of a pair, and "pcaK" is
spanned by the first K principal directions of those differences.

Run from the project root:
  ./run.sh python src/p5/exp_d_patch.py --mode select             (development pairs; picks the subspace)
  ./run.sh python src/p5/exp_d_patch.py --mode eval --split dev
  ./run.sh python src/p5/exp_d_patch.py --mode eval --split test  (only after src/p5/freeze.py)
Writes outputs/P5/d_selection.csv, interventions[_dev].csv and intervention_controls[_dev].csv.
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
import lm_extra as lx  # noqa: E402
from p5 import data  # noqa: E402
from p5.exp_a_forecast import family_bootstrap  # noqa: E402

OUT = lm.ROOT / "outputs" / "P5"
DEVICE = "mps"
T_PATCH, T_END = 8, 32
READ = (8, 16, 32)
CANDIDATES = ("dm1", "pca1", "pca2", "pca4", "pca8", "pca16", "pca32", "pca64")
SELECT_SEED = 11                    # initial-state seed used while selecting
RANDOM_SUBSPACE_SEED = 4242
MIN_EFFECT = 0.05                   # an effect below this counts as "no effect" in the selection rule


def train_subspaces() -> dict:
    """Candidate subspaces from training pairs: {name: (width, k) float32 array, orthonormal columns}."""
    pr = data.prompts()
    tr = pr[pr.split == "train"]
    st = data.states(sorted(set(tr.pair)), ("train",))
    diffs = []
    for _, g in tr.groupby("pair"):
        first = g[g.repeated_position == "first"].prompt.iloc[0]
        second = g[g.repeated_position == "second"].prompt.iloc[0]
        for s in data.SEEDS:
            diffs.append(st[(second, s)][T_PATCH - 1].astype(np.float64) - st[(first, s)][T_PATCH - 1].astype(np.float64))
    d = np.stack(diffs)                                   # (300, width)
    mean = d.mean(axis=0)
    _, sv, vt = np.linalg.svd(d, full_matrices=False)
    out = {"dm1": (mean / np.linalg.norm(mean))[:, None].astype(np.float32)}
    for name in CANDIDATES:
        if name.startswith("pca"):
            out[name] = np.ascontiguousarray(vt[: int(name[3:])].T).astype(np.float32)
    out["_info"] = {"pairs": int(tr.pair.nunique()), "differences": int(len(d)),
                    "energy_share": {f"pca{k}": float((sv[:k] ** 2).sum() / (sv ** 2).sum()) for k in (1, 2, 4, 8, 16, 32, 64)},
                    "cos_dm1_pca1": float(abs(out["dm1"][:, 0] @ vt[0]))}
    return out


def patch(h, donor, U):
    """Replace the coordinates of H along the columns of U by those of DONOR (U None: everything).
    U may be a pair (R, U): then H moves along the columns of R by the distance the U-patch would move it."""
    if U is None:
        return donor.clone()
    if isinstance(U, tuple):
        R, T = U
        step, ref = R @ (R.T @ (donor - h)), T @ (T.T @ (donor - h))
        return h + step * (ref.norm() / step.norm().clamp_min(1e-30))
    return h - U @ (U.T @ h) + U @ (U.T @ donor)


def run_pair(model, tok, a, b, seed: int, conds: list) -> list:
    """All CONDS for both prompts of a pair.  CONDS: [(name, kind, U)], kind in none|self|once|sustained."""
    ids = torch.tensor([lm.encode(tok, a.text), lm.encode(tok, b.text)], device=DEVICE)
    x0 = lm.init_state(model, seed, ids.shape[1], batch=2)
    e2, x8 = lx.run_to(model, ids, x0, T_PATCH)
    n = len(conds)
    rows_of = {0: list(range(0, n)), 1: list(range(n, 2 * n))}          # batch rows of original A, original B
    e = torch.cat([e2[:1].expand(n, -1, -1), e2[1:].expand(n, -1, -1)]).contiguous()
    x = torch.cat([x8[:1].expand(n, -1, -1), x8[1:].expand(n, -1, -1)]).clone()
    clean_row = {0: rows_of[0][0], 1: rows_of[1][0]}
    assert conds[0][1] == "none"

    def apply(t, x, first: bool):
        new = x.clone()
        for orig in (0, 1):
            own, don = x[clean_row[orig], -1], x[clean_row[1 - orig], -1]
            for r, (_, kind, U) in zip(rows_of[orig], conds):
                if kind == "self" and first:
                    new[r, -1] = patch(x[r, -1], own, U)
                elif kind == "once" and first:
                    new[r, -1] = patch(x[r, -1], don, U)
                elif kind == "sustained":
                    new[r, -1] = patch(x[r, -1], don, U)
        return new

    x = apply(T_PATCH, x, True)
    lg8 = lm.decode(model, x)[:, -1].float().cpu()
    res = lx.continue_loop(model, e, x, T_PATCH, T_END, READ, hook=lambda t, s: apply(t, s, False),
                           each_loop=lambda t, s: s[:, -1].float().cpu() if t in READ else None)
    res["logits"][T_PATCH] = lg8
    last = {T_PATCH: x[:, -1].float().cpu(), **{t: s for t, s in zip(range(T_PATCH + 1, T_END + 1), res["each"]) if s is not None}}

    out = []
    for orig, (row, other) in enumerate(((a, b), (b, a))):
        for d in READ:
            lg = res["logits"][d]
            clean = lm.readout(lg[clean_row[orig]], row.target_token_id, row.other_token_id)
            donor = lm.readout(lg[clean_row[1 - orig]], row.target_token_id, row.other_token_id)
            m_clean = clean["logit_target"] - clean["logit_other"]
            m_donor = donor["logit_target"] - donor["logit_other"]
            h_clean, h_donor = last[d][clean_row[orig]].double(), last[d][clean_row[1 - orig]].double()
            gap = float((h_donor - h_clean).norm())
            for r, (name, kind, _) in zip(rows_of[orig], conds):
                o = lm.readout(lg[r], row.target_token_id, row.other_token_id)
                m = o["logit_target"] - o["logit_other"]
                h = last[d][r].double()
                out.append({"split": row.split, "family": row.family, "pair": row.pair, "prompt": row.prompt,
                            "donor": other.prompt, "seed": seed, "condition": name, "depth": d,
                            "margin": m, "margin_clean": m_clean, "margin_donor": m_donor,
                            "shift": m - m_clean, "gap": m_donor - m_clean,
                            "effect": (m - m_clean) / (m_donor - m_clean) if m_donor != m_clean else np.nan,
                            "prefers_donor_answer": int(m < 0), "clean_prefers_donor_answer": int(m_clean < 0),
                            "nll_target": o["nll"], "nll_target_clean": clean["nll"],
                            "top_token": o["top_token"], "top_is_target": int(o["top_token"] == row.target_token_id),
                            "top_is_donor_answer": int(o["top_token"] == row.other_token_id),
                            "state_shift": float((h - h_clean).norm()) / gap if gap > 0 else np.nan})
    return out


def controls_run(model, tok, items: list, donors: list, conds: list) -> list:
    """The same interventions on general-text items, with the depth-8 state of an IOI prompt as donor.
    The patch is made at the last prefix position; the loss is the mean negative log likelihood of
    the 8 continuation tokens."""
    out = []
    for i, it in enumerate(items):
        ids = lx.ids_tensor(it["token_ids"], DEVICE)
        p = it["n_prefix"]
        x0 = lm.init_state(model, SELECT_SEED, ids.shape[1])
        e1, x8 = lx.run_to(model, ids, x0, T_PATCH)
        traj = donors[i % len(donors)].to(DEVICE)             # the donor's last-position states, loops 8 ... 32
        don = traj[0]
        n = len(conds)
        x = x8.expand(n, -1, -1).clone()
        for r, (_, kind, U) in enumerate(conds):
            if kind == "self":
                x[r, p] = patch(x8[0, p], x8[0, p], U)
            elif kind in ("once", "sustained"):
                x[r, p] = patch(x8[0, p], don, U)

        def hook(t, s):
            new = s.clone()
            for r, (_, kind, U) in enumerate(conds):
                if kind == "sustained":
                    new[r, p] = patch(s[r, p], traj[t - T_PATCH], U)
            return new

        res = lx.continue_loop(model, e1.expand(n, -1, -1), x, T_PATCH, T_END, (16, 32), hook=hook, all_positions=True)
        for d in (16, 32):
            nll = lx.continuation_nll(res["logits"][d], it["token_ids"], p, it["n_continuation"]).numpy()
            for r, (name, _, _) in enumerate(conds):
                out.append({"item": it["id"], "condition": name, "depth": d, "loss": float(nll[r]),
                            "loss_unchanged": float(nll[0]), "loss_change": float(nll[r] - nll[0])})
    return out


def donor_states(model, tok, prompts: pd.DataFrame) -> list:
    """Clean last-position states after loops 8 ... 32 (seed SELECT_SEED) of the given prompts: (25, width) each.
    They are the patch donors for the control sentences."""
    out = []
    for row in prompts.itertuples():
        ids = lx.ids_tensor(lm.encode(tok, row.text), DEVICE)
        e, x8 = lx.run_to(model, ids, lm.init_state(model, SELECT_SEED, ids.shape[1]), T_PATCH)
        res = lx.continue_loop(model, e, x8, T_PATCH, T_END, each_loop=lambda t, s: s[0, -1].float().cpu())
        out.append(torch.stack([x8[0, -1].float().cpu()] + res["each"]))
    return out


def pairs_of(split: str):
    pr = data.prompts()
    pr = pr[pr.split == split].sort_values("prompt")
    return [(g.iloc[0], g.iloc[1]) for _, g in pr.groupby("pair")], pr


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("select", "eval"), required=True)
    ap.add_argument("--split", choices=("dev", "test"), default="dev")
    ap.add_argument("--candidate", default="", help="eval only: use this candidate instead of the frozen one (development)")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    subs = train_subspaces()
    info = subs.pop("_info")
    dev = lambda a: torch.tensor(a, device=DEVICE)                           # noqa: E731
    model, tok = lm.load(DEVICE)
    t0 = time.time()

    if args.mode == "select":
        pairs, _ = pairs_of("dev")
        pairs = pairs[: args.limit] if args.limit else pairs
        conds = [("unchanged", "none", None)] + [(c, "once", dev(subs[c])) for c in CANDIDATES] + [("full", "once", None)]
        rows = []
        for n, (a, b) in enumerate(pairs, 1):
            rows += run_pair(model, tok, a, b, SELECT_SEED, conds)
            if n % 10 == 0 or n == len(pairs):
                print(f"  {n}/{len(pairs)} pairs, {time.time() - t0:.0f} s", flush=True)
        df = pd.DataFrame(rows)
        # effect of a condition at a depth: total shift of the margin toward the donor's, as a share of the
        # total gap between the donor's margin and the original's (1 = the donor's behaviour, 0 = no change)
        g = df[df.condition != "unchanged"].groupby(["condition", "depth"])
        tab = (g["shift"].sum() / g["gap"].sum()).unstack("depth")
        tab.columns = [f"effect_depth{c}" for c in tab.columns]
        tab["flip_rate_depth32"] = df[(df.depth == 32) & (df.condition != "unchanged")].groupby("condition").apply(
            lambda g: float(((g.prefers_donor_answer == 1) & (g.clean_prefers_donor_answer == 0)).sum()
                            / max((g.clean_prefers_donor_answer == 0).sum(), 1)))
        tab["dimension"] = [1 if c == "dm1" else (0 if c == "full" else int(c[3:])) for c in tab.index]
        cand = tab.loc[list(CANDIDATES)]
        # frozen rule: largest effect at depth 32; if none reaches MIN_EFFECT, at depth 16; then at depth 8.
        # Ties (within 0.01) go to the smaller dimension.
        for col in ("effect_depth32", "effect_depth16", "effect_depth8"):
            if cand[col].max() >= MIN_EFFECT or col == "effect_depth8":
                tied = cand[cand[col] >= cand[col].max() - 0.01]
                # smaller dimension first; between equal dimensions the order of CANDIDATES (dm1 before pca1)
                best = min(tied.index, key=lambda c: (int(tied.loc[c, "dimension"]), CANDIDATES.index(c)))
                rule = col
                break
        chosen_rows = df[(df.condition == best) & (df.depth == int(rule.replace("effect_depth", "")))]
        lo, hi = family_bootstrap(chosen_rows, lambda x: x["shift"].sum() / x["gap"].sum())
        tab["selected"] = [int(c == best) for c in tab.index]
        smoke = "_smoke" if args.limit else ""             # a limited run never writes the real selection record
        tab.reset_index().to_csv(OUT / f"d_selection{smoke}.csv", index=False, float_format="%.6g", lineterminator="\n")
        (OUT / f"d_selection{smoke}.json").write_text(json.dumps(
            {"candidate": best, "decided_by": rule, "effect_at_deciding_depth": float(cand.loc[best, rule]),
             "ci95_over_development_families": [lo, hi], "site_found": bool(lo > 0),
             "persists_to_depth32": bool(rule == "effect_depth32"),
             "share_of_rows_with_negative_gap": float((df[df.condition == "full"].gap < 0).mean()),
             "pairs": len(pairs), "seed": SELECT_SEED, "split": "dev", "subspace_info": info}, indent=2) + "\n", encoding="utf-8")
        print(tab.round(4).to_string())
        print(f"selected {best} by {rule}; effect {cand.loc[best, rule]:.4f}, interval [{lo:.4f}, {hi:.4f}] over development families; "
              f"training differences: {info}")
        return

    data.check((args.split,))
    if args.split == "test" and args.candidate:
        raise SystemExit("--candidate is for development runs only; the test split uses the frozen selection.")
    chosen = args.candidate
    if not chosen:
        sel = data.SELECTION if data.SELECTION.is_file() else OUT / "d_selection.json"
        blob = json.loads(sel.read_text(encoding="utf-8"))
        chosen = blob.get("experiment_d", blob).get("candidate")
    U = dev(subs[chosen])
    R = lx.random_subspace(RANDOM_SUBSPACE_SEED, U.shape[0], U.shape[1]).to(device=DEVICE, dtype=torch.float32)
    conds = [("unchanged", "none", None), ("self", "self", U), ("target", "once", U), ("random", "once", R),
             ("random_matched", "once", (R, U)), ("full", "once", None), ("target_sustained", "sustained", U)]
    pairs, pr = pairs_of(args.split)
    pairs = pairs[: args.limit] if args.limit else pairs
    rows = []
    for n, (a, b) in enumerate(pairs, 1):
        for seed in data.SEEDS:
            rows += run_pair(model, tok, a, b, seed, conds)
        if n % 10 == 0 or n == len(pairs):
            print(f"  {n}/{len(pairs)} pairs, {time.time() - t0:.0f} s", flush=True)
    items = data.controls(dev=(args.split == "dev"))
    items = items[: 2 * args.limit] if args.limit else items
    ctrl = controls_run(model, tok, items, donor_states(model, tok, pr.head(len(items))), conds)
    suffix = "" if args.split == "test" and not args.limit else f"_{args.split}" + ("_smoke" if args.limit else "")
    df = pd.DataFrame(rows)
    df.insert(6, "subspace", chosen)
    df.to_csv(OUT / f"interventions{suffix}.csv", index=False, float_format="%.9g", lineterminator="\n")
    pd.DataFrame(ctrl).to_csv(OUT / f"intervention_controls{suffix}.csv", index=False, float_format="%.9g", lineterminator="\n")
    print(f"subspace {chosen} (dimension {U.shape[1]}); wrote {len(df)} rows for {len(pairs)} pairs x {len(data.SEEDS)} seeds "
          f"and {len(ctrl)} control rows for {len(items)} items in {time.time() - t0:.0f} s -> outputs/P5/interventions{suffix}.csv")


if __name__ == "__main__":
    main()
