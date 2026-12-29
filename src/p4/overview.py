"""Phase P4: a first look at TRAINING and DEVELOPMENT rows only, used to write the analysis lock.

The loader (src/p5/data.py) refuses test rows, so nothing here can show held-out outcomes.
Run from the project root:  ./run.sh python src/p4/overview.py
Writes outputs/P4/train_dev_overview.md.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from p5 import data  # noqa: E402


def main() -> None:
    lp = data.loops(("train", "dev"))
    pr = data.prompts().set_index("prompt")
    lp["margin"] = lp.logit_target - lp.logit_other
    lp["pair_correct"] = (lp.margin > 0).astype(int)
    lp["top_correct"] = (lp.top_token == lp.prompt.map(pr.target_token_id)).astype(int)
    lp["top_is_other"] = (lp.top_token == lp.prompt.map(pr.other_token_id)).astype(int)
    L = ["# Training and development rows: first look", "",
         "Written by `src/p4/overview.py`. Test rows are not loaded.", ""]
    for split in ("train", "dev"):
        g = lp[lp.split == split]
        L += [f"## {split}: {g.prompt.nunique()} prompts x {g.seed.nunique()} seeds", "",
              "| Loop | Two-candidate accuracy | Top-1 is the target | Top-1 is the other name | Mean NLL of target | Median NLL | Mean entropy | Median step (whole prefix) | Median step (last position) |",
              "|---|---|---|---|---|---|---|---|---|"]
        for t in (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64):
            h = g[g.t == t]
            L.append(f"| {t} | {h.pair_correct.mean():.3f} | {h.top_correct.mean():.3f} | {h.top_is_other.mean():.3f} | {h.nll.mean():.3f} | "
                     f"{h.nll.median():.3f} | {h.entropy.mean():.3f} | {h.step.median():.3e} | {h.step_last.median():.3e} |")
        w = g.pivot_table(index=["prompt", "seed"], columns="t", values="nll")
        y = w[8] - w[32]
        q = y.quantile([0.05, 0.25, 0.5, 0.75, 0.95])
        L += ["", f"Outcome `Y = nll(8) - nll(32)`: mean {y.mean():.4f}, sd {y.std():.4f}, quantiles 5/25/50/75/95%: "
                  + ", ".join(f"{v:.4f}" for v in q) + f"; share positive {(y > 0).mean():.3f}; mean absolute deviation from the mean {np.abs(y - y.mean()).mean():.4f}.",
              f"For comparison `nll(8) - nll(16)`: mean {(w[8] - w[16]).mean():.4f}; `nll(32) - nll(64)`: mean {(w[32] - w[64]).mean():.4f}, sd {(w[32] - w[64]).std():.4f}."]
        pc = g.pivot_table(index=["prompt", "seed"], columns="t", values="pair_correct")
        tc = g.pivot_table(index=["prompt", "seed"], columns="t", values="top_correct")
        for name, c in (("two-candidate", pc), ("top-1", tc)):
            a, b = c[8], c[32]
            L.append(f"Answers from loop 8 to 32, {name}: corrected {int(((a == 0) & (b == 1)).sum())}, regressed {int(((a == 1) & (b == 0)).sum())}, "
                     f"unchanged right {int(((a == 1) & (b == 1)).sum())}, unchanged wrong {int(((a == 0) & (b == 0)).sum())} of {len(a)}.")
        sl = g.pivot_table(index=["prompt", "seed"], columns="t", values="step_last")
        sf = g.pivot_table(index=["prompt", "seed"], columns="t", values="step")
        L += ["", "Ratio of successive steps (median over sequences): "
              + "; ".join(f"loops {a}-{b}: whole prefix {np.median((sf[b] / sf[a]) ** (1 / (b - a))):.4f}, last position {np.median((sl[b] / sl[a]) ** (1 / (b - a))):.4f}"
                          for a, b in ((4, 8), (8, 16), (16, 32), (32, 48), (48, 64))) + ".",
              f"Sequences whose last-position step grows from loop 48 to 64: {int((sl[64] > sl[48]).sum())} of {len(sl)}.", ""]
        if split == "train":
            ft = data.features(("train",)).set_index(["prompt", "seed"]).join(y.rename("y"))
            cols = ["margin8_abs", "entropy8", "step8", "step_last8", "n_tokens"]
            L += ["Spearman correlation of `Y` with depth-8 features (training rows): "
                  + ", ".join(f"{c} {ft[c].corr(ft.y, method='spearman'):.3f}" for c in cols) + ".",
                  f"Between-family share of the variance of `Y` (training): "
                  f"{ft.groupby('family').y.mean().var(ddof=0) / ft.y.var(ddof=0):.3f}.", ""]
            by_seed = g[g.t == 32].groupby("seed").pair_correct.mean()
            L += ["Two-candidate accuracy at loop 32 by seed: " + ", ".join(f"{s}: {v:.3f}" for s, v in by_seed.items()) + ".",
                  "By which name is repeated (loop 32): " + ", ".join(
                      f"{k}: {v:.3f}" for k, v in g[g.t == 32].assign(rp=g.prompt.map(pr.repeated_position)).groupby("rp").pair_correct.mean().items()) + ".", ""]
    (data.P4 / "train_dev_overview.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
