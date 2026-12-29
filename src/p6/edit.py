"""P6: one localized, reversible weight edit, with controls, rollback and replication.

The edit adds a low-rank matrix to the ADAPTER, the linear map (5280 x 10560) that mixes
the state with the embedded input at the start of every loop:  W <- W + dW.  The stored
checkpoint is never changed; the edit lives in memory and is undone by restoring W.

  unedited                  the original weights
  sham                      dW = 0 through the same code path
  random                    a random matrix of the same rank and Frobenius norm as the targeted edit
  random_subspace_gradient  like the targeted edit, with a random subspace in place of U
  targeted                  dW = -c U U^T G.  G is the gradient, with respect to W, of the mean
                            negative log likelihood of the correct name at depth 32 over the
                            TRAINING prompts; U is the subspace selected in experiment D.  It is
                            one projected gradient step: it changes only what the adapter writes
                            into the selected subspace.
  c is set so that |dW|_F = rho |W|_F.  rho is chosen on DEVELOPMENT data (mode select).
  The step is therefore rescaled to a chosen size; "localized" means one matrix of low rank
  whose output stays inside U.  It still acts on every input at every loop.  Each random
  control is a single seeded draw.

Run from the project root, in this order:
  ./run.sh python src/p6/edit.py --mode gradient               (training prompts)
  ./run.sh python src/p6/edit.py --mode select                 (development prompts and development controls)
  ./run.sh python src/p6/edit.py --mode eval --split test      (only after src/p5/freeze.py; --split dev for a dry run)
  ./run.sh python src/p6/edit.py --mode rollback               (fresh process: original weights reproduce the baseline)
  ./run.sh python src/p6/edit.py --mode replicate              (fresh initial-state seed)
"""
from __future__ import annotations

import argparse
import hashlib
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
from p5.exp_b_perturb import run_one as perturb_one, subset as perturb_subset  # noqa: E402
from p5.exp_d_patch import train_subspaces  # noqa: E402

OUT = lm.ROOT / "outputs" / "P6"
CACHE = lm.CACHE / "P6"
DEVICE = "mps"
GRAD_SEED = 11                         # initial-state seed for the gradient and for selection
RHOS = (2e-5, 5e-5, 1e-4, 2e-4, 5e-4, 1e-3, 2e-3)
DEV_CONTROL_LIMIT = 0.005              # nats per token: half of the frozen preservation margin
MARGIN = 0.01                          # frozen preservation margin, nats per token
READ = (8, 16, 32)
REPLICATION_SEED = 71
RANDOM_SEED = 9090
PERTURB_SIZE = 1e-2
N_BOOT, BOOT_SEED = 2000, 227
LIMIT = 0                              # dry runs only: use the first LIMIT pairs, 2 x LIMIT control items


def smoke() -> str:
    """Suffix of every file written or read by a limited dry run, so that it never touches a real record."""
    return "_smoke" if LIMIT else ""


def adapter(model) -> torch.Tensor:
    return model.transformer.adapter.weight


def tensor_sha(t: torch.Tensor) -> str:
    return hashlib.sha256(t.detach().cpu().numpy().tobytes()).hexdigest()


def selected_subspace() -> tuple[str, np.ndarray]:
    sel = data.SELECTION if data.SELECTION.is_file() else lm.ROOT / "outputs" / "P5" / f"d_selection{smoke()}.json"
    if LIMIT and not sel.is_file():
        sel = lm.ROOT / "outputs" / "P5" / "d_selection.json"
    blob = json.loads(sel.read_text(encoding="utf-8"))
    name = blob.get("experiment_d", blob)["candidate"]
    return name, train_subspaces()[name]


def pairs_of(split: str):
    pr = data.prompts()
    pr = pr[pr.split == split].sort_values("prompt")
    out = [(g.iloc[0], g.iloc[1]) for _, g in pr.groupby("pair")]
    return out[:LIMIT] if LIMIT else out


def gradient(model, tok) -> None:
    """G = d(mean loss)/dW over the training prompts; saves U^T G for the selected and a random subspace."""
    name, U = selected_subspace()
    W = adapter(model)
    W.requires_grad_(True)
    G = torch.zeros_like(W)
    pairs, total, n, t0 = pairs_of("train"), 0.0, 0, time.time()
    for i, (a, b) in enumerate(pairs, 1):
        ids = torch.tensor([lm.encode(tok, a.text), lm.encode(tok, b.text)], device=DEVICE)
        with torch.no_grad():
            e = lm.embed(model, ids)
        x = lm.init_state(model, GRAD_SEED, ids.shape[1], batch=2).to(DEVICE)
        for t in range(1, 33):
            x = lm.loop_step(model, e, x, t - 1)
        logits = lm.decode(model, x)[:, -1].float()
        loss = torch.nn.functional.cross_entropy(logits, torch.tensor([a.target_token_id, b.target_token_id], device=DEVICE),
                                                 reduction="sum")
        (g,) = torch.autograd.grad(loss, W)
        G += g
        total += float(loss)
        n += 2
        if i % 20 == 0 or i == len(pairs):
            print(f"  gradient {i}/{len(pairs)} pairs, {time.time() - t0:.0f} s", flush=True)
    W.requires_grad_(False)
    G /= n
    Ut = torch.tensor(U, device=DEVICE)
    R = lx.random_subspace(RANDOM_SEED, U.shape[0], U.shape[1]).to(device=DEVICE, dtype=torch.float32)
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez(CACHE / f"edit_gradient{smoke()}.npz", subspace=name, B=(Ut.T @ G).cpu().numpy(), B_random=(R.T @ G).cpu().numpy(),
             R=R.cpu().numpy())
    gn = float(G.norm())
    info = {"saved_sha256": lm.sha256(CACHE / f"edit_gradient{smoke()}.npz"), "subspace": name, "dimension": int(U.shape[1]), "training_prompts": n, "seed": GRAD_SEED,
            "training_loss_depth32": total / n, "gradient_norm": gn, "adapter_norm": float(W.norm()),
            "share_of_gradient_norm_in_subspace": float((Ut.T @ G).norm()) / gn,
            "share_in_random_subspace": float((R.T @ G).norm()) / gn,
            "adapter_sha256": tensor_sha(W), "saved": f"~/{(CACHE / f'edit_gradient{smoke()}.npz').relative_to(Path.home())}",
            "seconds": time.time() - t0}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"edit_gradient{smoke()}.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(info, indent=1))


def deltas(model, rho: float) -> dict:
    """The weight changes of every condition, each with Frobenius norm rho |W| (except unedited and sham)."""
    recorded = json.loads((OUT / f"edit_gradient{smoke()}.json").read_text(encoding="utf-8"))["saved_sha256"]
    assert lm.sha256(CACHE / f"edit_gradient{smoke()}.npz") == recorded, "the saved gradient does not match its record in outputs/P6"
    z = np.load(CACHE / f"edit_gradient{smoke()}.npz")
    name, U = selected_subspace()
    assert str(z["subspace"]) == name, "the saved gradient belongs to a different subspace"
    W = adapter(model)
    size = rho * float(W.norm())
    Ut, B = torch.tensor(U, device=DEVICE), torch.tensor(z["B"], device=DEVICE)
    R, Br = torch.tensor(z["R"], device=DEVICE), torch.tensor(z["B_random"], device=DEVICE)
    g = torch.Generator(device="cpu").manual_seed(RANDOM_SEED + 1)
    Q = lx.random_subspace(RANDOM_SEED + 2, U.shape[0], U.shape[1]).to(device=DEVICE, dtype=torch.float32)
    Z = torch.randn(U.shape[1], W.shape[1], generator=g).to(DEVICE)
    unit = lambda m: m / m.norm()                                             # noqa: E731
    return {"unedited": None, "sham": torch.zeros_like(W),
            "random": size * unit(Q @ Z),
            "random_subspace_gradient": -size * unit(R @ Br),
            "targeted": -size * unit(Ut @ B)}


class Edited:
    """Context manager: W <- W + dW inside, the exact original W afterwards."""

    def __init__(self, model, dW):
        self.W, self.dW = adapter(model), dW

    def __enter__(self):
        self.orig = self.W.detach().clone()
        if self.dW is not None:
            self.W.copy_(self.orig + self.dW)
        return self

    def __exit__(self, *exc):
        self.W.copy_(self.orig)
        assert torch.equal(self.W, self.orig)


def eval_ioi(model, tok, split: str, seeds) -> list:
    rows = []
    for a, b in pairs_of(split):
        ia, ib = lm.encode(tok, a.text), lm.encode(tok, b.text)
        members, sds = [a] * len(seeds) + [b] * len(seeds), list(seeds) * 2
        ids = torch.tensor([ia] * len(seeds) + [ib] * len(seeds), device=DEVICE)
        x0 = torch.cat([lm.init_state(model, s, len(ia)) for s in sds])
        tr = lm.trace(model, ids, x0, 32, READ)
        for i, (row, s) in enumerate(zip(members, sds)):
            for d in READ:
                r = lm.readout(tr["logits"][d][i], row.target_token_id, row.other_token_id)
                rows.append({"kind": "ioi", "family": row.family, "pair": row.pair, "item": row.prompt, "seed": s, "depth": d,
                             "margin": r["logit_target"] - r["logit_other"], "nll": r["nll"],
                             "pair_correct": int(r["logit_target"] > r["logit_other"]),
                             "top_correct": int(r["top_token"] == row.target_token_id)})
    return rows


def eval_controls(model, items: list, seed: int = GRAD_SEED) -> list:
    rows = []
    items = items[: 2 * LIMIT] if LIMIT else items
    for k in range(0, len(items), 10):
        chunk = items[k:k + 10]
        ids = torch.tensor([it["token_ids"] for it in chunk], device=DEVICE)
        x0 = lm.init_state(model, seed, ids.shape[1], batch=len(chunk))
        tr = lm.trace(model, ids, x0, 32, (16, 32), all_positions=True)
        for d in (16, 32):
            for i, it in enumerate(chunk):
                nll = lx.continuation_nll(tr["logits"][d][i:i + 1], it["token_ids"], it["n_prefix"], it["n_continuation"])
                rows.append({"kind": "control", "family": "", "pair": "", "item": it["id"], "seed": seed, "depth": d,
                             "nll": float(nll[0])})
    return rows


def eval_perturb(model, tok, split: str) -> list:
    rows = []
    sub = perturb_subset(split)
    for row in (sub.head(LIMIT) if LIMIT else sub).itertuples():
        r, _ = perturb_one(model, tok, row, GRAD_SEED, magnitudes=(PERTURB_SIZE,))
        for x in r:
            if x["direction"] and x["depth"] in (16, 32):
                rows.append({"kind": "perturbation", "family": row.family, "pair": row.pair, "item": row.prompt,
                             "seed": GRAD_SEED, "depth": x["depth"], "direction": x["direction"],
                             "amplification": x["amplification"]})
    return rows


def item_bootstrap(x: np.ndarray, n: int = N_BOOT, seed: int = BOOT_SEED) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    m = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(n)]
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def compare(df: pd.DataFrame, cond: str, base: str = "unedited") -> dict:
    """Paired differences CONDITION minus BASE with 95% bootstrap intervals."""
    out = {}
    keys = ["kind", "family", "pair", "item", "seed", "depth"]
    ioi = df[df.kind == "ioi"]
    m = ioi[ioi.condition == cond].merge(ioi[ioi.condition == base], on=keys, suffixes=("", "_base"))
    for d in READ:
        g = m[m.depth == d]
        for col in ("pair_correct", "top_correct", "nll"):
            diff = float((g[col] - g[col + "_base"]).mean())
            lo, hi = family_bootstrap(g, lambda x, c=col: (x[c] - x[c + "_base"]).mean(), N_BOOT, BOOT_SEED)
            out[f"ioi_{col}_depth{d}"] = {"base": float(g[col + "_base"].mean()), "edited": float(g[col].mean()),
                                         "difference": diff, "ci95": [lo, hi], "n": int(len(g))}
    ct = df[df.kind == "control"]
    c = ct[ct.condition == cond].merge(ct[ct.condition == base], on=["item", "depth"], suffixes=("", "_base"))
    for d in (16, 32):
        x = (c[c.depth == d].nll - c[c.depth == d].nll_base).to_numpy()
        lo, hi = item_bootstrap(x)
        out[f"control_loss_change_depth{d}"] = {"difference": float(x.mean()), "ci95": [lo, hi], "n": int(len(x)),
                                               "largest_absolute_change": float(np.abs(x).max())}
    pt = df[df.kind == "perturbation"]
    if len(pt):
        pk = ["family", "item", "depth", "direction"]
        q = pt[pt.condition == cond].merge(pt[pt.condition == base], on=pk, suffixes=("", "_base"))
        for d in (16, 32):
            g = q[q.depth == d].assign(dl=lambda x: np.log10(x.amplification) - np.log10(x.amplification_base))
            lo, hi = family_bootstrap(g, lambda x: x.dl.mean(), N_BOOT, BOOT_SEED)
            out[f"log10_amplification_change_depth{d}"] = {"base_mean_log10": float(np.log10(g.amplification_base).mean()),
                                                           "difference": float(g.dl.mean()), "ci95": [lo, hi], "n": int(len(g))}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("gradient", "select", "eval", "rollback", "replicate"), required=True)
    ap.add_argument("--split", choices=("dev", "test"), default="test")
    ap.add_argument("--limit", type=int, default=0, help="dry run on the first N pairs; files get the suffix _smoke")
    args = ap.parse_args()
    global LIMIT
    LIMIT = args.limit
    OUT.mkdir(parents=True, exist_ok=True)
    model, tok = lm.load(DEVICE)
    t0 = time.time()
    torch.set_grad_enabled(args.mode == "gradient")

    if args.mode == "gradient":
        gradient(model, tok)
        return

    if args.mode == "select":
        items = data.controls(dev=True)
        base_ioi = pd.DataFrame(eval_ioi(model, tok, "dev", data.SEEDS))
        base_ctl = pd.DataFrame(eval_controls(model, items))
        rows = []
        for rho in RHOS:
            with Edited(model, deltas(model, rho)["targeted"]):
                ioi, ctl = pd.DataFrame(eval_ioi(model, tok, "dev", data.SEEDS)), pd.DataFrame(eval_controls(model, items))
            g, b = ioi[ioi.depth == 32], base_ioi[base_ioi.depth == 32]
            rows.append({"rho": rho, "dev_pair_accuracy_32": g.pair_correct.mean(), "dev_top_accuracy_32": g.top_correct.mean(),
                         "dev_nll_32": g.nll.mean(), "dev_pair_accuracy_8": ioi[ioi.depth == 8].pair_correct.mean(),
                         "dev_control_loss_change_32": float(ctl[ctl.depth == 32].nll.mean() - base_ctl[base_ctl.depth == 32].nll.mean()),
                         "unedited_pair_accuracy_32": b.pair_correct.mean(), "unedited_top_accuracy_32": b.top_correct.mean(),
                         "unedited_nll_32": b.nll.mean()})
            print(rows[-1], flush=True)
        tab = pd.DataFrame(rows)
        ok = tab[tab.dev_control_loss_change_32 <= DEV_CONTROL_LIMIT]
        if len(ok):
            best = ok.sort_values(["dev_top_accuracy_32", "dev_nll_32"], ascending=[False, True]).iloc[0]
            path = "largest development top-1 accuracy at depth 32 among sizes within the development control limit; ties by lower loss"
        else:
            best = tab.sort_values("rho").iloc[0]
            path = "no size met the development control limit; the smallest size is evaluated as the prespecified fallback"
        tab["selected"] = (tab.rho == best.rho).astype(int)
        tab.to_csv(OUT / f"edit_selection{smoke()}.csv", index=False, float_format="%.6g", lineterminator="\n")
        name, U = selected_subspace()
        (OUT / f"edit_selection{smoke()}.json").write_text(json.dumps(
            {"rho": float(best.rho), "decided_by": path, "subspace": name, "dimension": int(U.shape[1]), "seed": GRAD_SEED,
             "dev_rows": int((base_ioi.depth == 32).sum()), "dev_control_items": int((base_ctl.depth == 32).sum()),
             "gradient_sha256": json.loads((OUT / f"edit_gradient{smoke()}.json").read_text(encoding="utf-8"))["saved_sha256"],
             "rho_grid": list(RHOS), "dev_control_limit": DEV_CONTROL_LIMIT,
             "improves_dev_accuracy": bool(best.dev_top_accuracy_32 > best.unedited_top_accuracy_32),
             "improves_dev_loss": bool(best.dev_nll_32 < best.unedited_nll_32)}, indent=2) + "\n",
            encoding="utf-8")
        print(tab.round(5).to_string(), f"\nselected rho = {best.rho} ({path}); {time.time() - t0:.0f} s")
        return

    sel = data.SELECTION if data.SELECTION.is_file() and not LIMIT else OUT / f"edit_selection{smoke()}.json"
    blob = json.loads(sel.read_text(encoding="utf-8"))
    rho = blob.get("edit", blob)["rho"]
    dev_run = args.split == "dev"                    # rollback and replicate can be rehearsed on development data
    tag = ("_dev" if dev_run else "") + smoke()
    W = adapter(model)
    sha_before = tensor_sha(W)

    if args.mode == "rollback":
        # a fresh process with the original weights must reproduce the stored unedited rows exactly
        data.check((args.split,))
        old = pd.read_csv(OUT / f"edits{tag}.csv", float_precision="round_trip")      # exact parse of the stored values
        old = old[(old.condition == "unedited") & (old.kind == "ioi")]
        new = pd.DataFrame(eval_ioi(model, tok, args.split, data.SEEDS))
        m = old.merge(new, on=["item", "seed", "depth"], suffixes=("_stored", "_fresh"))
        res = {"rows_compared": int(len(m)), "expected_rows": int(len(old)),
               "largest_margin_difference": float((m.margin_stored - m.margin_fresh).abs().max()),
               "largest_nll_difference": float((m.nll_stored - m.nll_fresh).abs().max()),
               "adapter_sha256_fresh_process": sha_before,
               "adapter_sha256_recorded_before_edit": json.loads((OUT / f"edit_summary{tag}.json").read_text())["rollback"]["adapter_sha256_before"]}
        res["identical"] = bool(res["largest_margin_difference"] == 0 and res["largest_nll_difference"] == 0
                                and res["adapter_sha256_fresh_process"] == res["adapter_sha256_recorded_before_edit"]
                                and res["rows_compared"] == res["expected_rows"])
        (OUT / f"edit_rollback{tag}.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(res, indent=1))
        return

    data.check((args.split,))
    dW = deltas(model, rho)
    if args.mode == "replicate":
        frames = []
        for cond in ("unedited", "random", "targeted"):
            with Edited(model, dW[cond]):
                frames.append(pd.DataFrame(eval_ioi(model, tok, args.split, (REPLICATION_SEED,))
                                           + eval_controls(model, data.controls(dev=dev_run), REPLICATION_SEED)).assign(condition=cond))
            print(f"  {cond} done, {time.time() - t0:.0f} s", flush=True)
        df = pd.concat(frames, ignore_index=True)
        df.to_csv(OUT / f"edits_replication{tag}.csv", index=False, float_format="%.9g", lineterminator="\n")
        tg = compare(df, "targeted")
        main_run = json.loads((OUT / f"edit_summary{tag}.json").read_text(encoding="utf-8"))["frozen_criteria"]
        verdicts = {"target_met": bool(tg["ioi_top_correct_depth32"]["ci95"][0] > 0),
                    "preservation_met": bool(tg["control_loss_change_depth32"]["ci95"][1] <= MARGIN)}
        summ = {"seed": REPLICATION_SEED, "rho": rho,
                "note": "prompts and control sentences both start from the new initial-state seed",
                "targeted": tg, "random": compare(df, "random"), "targeted_vs_random": compare(df, "targeted", "random"),
                "verdicts": verdicts, "main_run_verdicts": {k: main_run[k] for k in verdicts},
                "replicated": bool(all(verdicts[k] == main_run[k] for k in verdicts)),
                "definition": "replicated = both frozen criteria come out the same way as in the main run"}
        (OUT / f"edit_replication{tag}.json").write_text(json.dumps(summ, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({"targeted": {k: tg[k] for k in ("ioi_top_correct_depth32", "ioi_nll_depth32", "control_loss_change_depth32")},
                          "verdicts": verdicts, "replicated": summ["replicated"]}, indent=1))
        return

    items = data.controls(dev=(args.split == "dev"))
    frames, norms = [], {}
    for cond, d in dW.items():
        norms[cond] = 0.0 if d is None else float(d.norm())
        with Edited(model, d):
            sha_in = tensor_sha(W)
            rows = eval_ioi(model, tok, args.split, data.SEEDS) + eval_controls(model, items) + eval_perturb(model, tok, args.split)
        frames.append(pd.DataFrame(rows).assign(condition=cond, adapter_sha256=sha_in[:16]))
        print(f"  {cond}: |dW| = {norms[cond]:.4f}, {time.time() - t0:.0f} s", flush=True)
    df = pd.concat(frames, ignore_index=True)
    sha_after = tensor_sha(W)
    again = pd.DataFrame(eval_ioi(model, tok, args.split, data.SEEDS))
    first = df[(df.condition == "unedited") & (df.kind == "ioi")]
    both = first.merge(again, on=["item", "seed", "depth"], suffixes=("", "_again"), validate="one_to_one")
    assert len(both) == len(first) == len(again)
    suffix = tag
    df.to_csv(OUT / f"edits{suffix}.csv", index=False, float_format="%.17g", lineterminator="\n")
    summary = {"split": args.split, "rho": rho, "subspace": blob.get("edit", blob).get("subspace"),
               "adapter_norm": float(W.norm()), "edit_norms": norms,
               "conditions": {c: compare(df, c) for c in ("sham", "random", "random_subspace_gradient", "targeted")},
               "targeted_vs_random": compare(df, "targeted", "random"),
               "targeted_vs_random_subspace_gradient": compare(df, "targeted", "random_subspace_gradient"),
               "rollback": {"adapter_sha256_before": sha_before, "adapter_sha256_after_all_edits": sha_after,
                            "weights_restored_bit_for_bit": sha_before == sha_after,
                            "baseline_rows_recomputed": int(len(again)),
                            "largest_margin_difference_after_rollback": float((both.margin_again - both.margin).abs().max()),
                            "largest_nll_difference_after_rollback": float((both.nll_again - both.nll).abs().max())}}
    t = summary["conditions"]["targeted"]
    acc, loss = t["ioi_top_correct_depth32"], t["control_loss_change_depth32"]
    summary["frozen_criteria"] = {
        "target": "full-vocabulary top-1 accuracy at depth 32 improves: lower end of the 95% family-bootstrap interval above 0",
        "target_met": bool(acc["ci95"][0] > 0),
        "preservation": f"loss on the control sentences rises by at most {MARGIN} nats per token: upper end of the paired 95% interval",
        "preservation_met": bool(loss["ci95"][1] <= MARGIN),
        "both_criteria_met": bool(acc["ci95"][0] > 0 and loss["ci95"][1] <= MARGIN),
        "beats_random": bool(summary["targeted_vs_random"]["ioi_top_correct_depth32"]["ci95"][0] > 0),
        "beats_random_subspace_gradient": bool(summary["targeted_vs_random_subspace_gradient"]["ioi_top_correct_depth32"]["ci95"][0] > 0),
        "claim_rule": "selective improvement = both criteria met and targeted minus random above 0 (lower end of the interval); "
                      "it is attributed to the selected subspace only if targeted minus random_subspace_gradient is also above 0"}
    fc = summary["frozen_criteria"]
    fc["selective_improvement"] = bool(fc["both_criteria_met"] and fc["beats_random"])
    fc["attributed_to_selected_subspace"] = bool(fc["selective_improvement"] and fc["beats_random_subspace_gradient"])
    (OUT / f"edit_summary{suffix}.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"accuracy": acc, "control_loss": loss, "criteria": summary["frozen_criteria"],
                      "rollback": summary["rollback"]}, indent=1))


if __name__ == "__main__":
    main()
