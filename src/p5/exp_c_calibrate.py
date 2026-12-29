"""Experiment C, calibration: the matrix-free tools of linops.py on maps with known answers.

 1. The three 2-D maps of P2, h -> tanh(W h): the largest singular value of the Jacobian
    by power iteration (with products from automatic differentiation) against the exact
    value from the closed-form Jacobian diag(1 - tanh(W h)^2) W.
 2. The same products against central finite differences, in double and in single
    precision, to learn what agreement to expect from the model (single precision).
 3. A 300-dimensional nonnormal matrix: leading eigenvalues by Arnoldi iteration against
    a dense eigenvalue routine, and the largest singular value against a dense SVD.

Run from the project root:  ./run.sh python src/p5/exp_c_calibrate.py
Writes outputs/P5/jacobian_calibration.csv and prints the same numbers.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from p5 import linops  # noqa: E402

OUT = Path(__file__).resolve().parents[2] / "outputs" / "P5"
MATRICES = {"contraction": [[0.5, 0.0], [0.0, 0.5]],
            "nonnormal": [[0.7, 2.0], [0.0, 0.7]],
            "quarter_turn": [[0.0, -1.2], [1.2, 0.0]]}
POINTS = [(0.0, 0.0), (0.3, -0.2), (-0.6, 0.5)]


def main() -> None:
    rows = []
    for name, w in MATRICES.items():
        for pt in POINTS:
            for dtype, eps in ((torch.float64, 1e-6), (torch.float32, 1e-3)):
                W = torch.tensor(w, dtype=dtype)
                h = torch.tensor(pt, dtype=dtype)
                fn = lambda x: torch.tanh(W @ x)                                  # noqa: E731
                J = (torch.diag(1 - torch.tanh(W @ h) ** 2) @ W).double()
                exact = float(torch.linalg.svdvals(J)[0])
                jvp, vjp = linops.autograd_ops(fn, h)
                res = linops.power_sigma(jvp, vjp, torch.tensor([0.6, 0.8], dtype=dtype), tol=1e-6, max_iter=200)
                v = torch.tensor([0.6, 0.8], dtype=dtype)
                fd = (fn(h + eps * v) - fn(h - eps * v)) / (2 * eps)
                gain_ad, gain_fd = float(jvp(v).norm()), float(fd.norm())
                rows.append({"case": name, "point": f"({pt[0]}, {pt[1]})", "precision": str(dtype).split(".")[-1],
                             "sigma_exact": exact, "sigma_power": res["sigma"],
                             "sigma_rel_error": abs(res["sigma"] - exact) / exact,
                             "iterations": res["iterations"], "residual": res["residual"],
                             "converged": res["converged"], "fd_eps": eps,
                             "gain_autodiff": gain_ad, "gain_finite_difference": gain_fd,
                             "gain_rel_difference": abs(gain_ad - gain_fd) / gain_ad})
    df = pd.DataFrame(rows)

    # a larger nonnormal matrix for the Arnoldi and power routines
    rng = np.random.default_rng(227)
    n = 300
    A = 0.9 * rng.standard_normal((n, n)) / np.sqrt(n) + np.triu(rng.standard_normal((n, n)), 1) * 0.05
    dense = np.linalg.eigvals(A)
    dense = dense[np.argsort(-np.abs(dense))]
    eig = linops.leading_eigs(lambda x: A @ x, n, k=3, tol=1e-8)
    At = torch.tensor(A)
    res = linops.power_sigma(lambda v: At @ v, lambda u: At.T @ u, torch.tensor(rng.standard_normal(n)), tol=1e-8, max_iter=2000)
    big = {"case": "random 300 x 300 nonnormal", "point": "", "precision": "float64",
           "sigma_exact": float(np.linalg.svd(A, compute_uv=False)[0]), "sigma_power": res["sigma"],
           "iterations": res["iterations"], "residual": res["residual"], "converged": res["converged"]}
    big["sigma_rel_error"] = abs(big["sigma_power"] - big["sigma_exact"]) / big["sigma_exact"]
    for i, e in enumerate(eig):
        big[f"eig{i + 1}_modulus_arnoldi"] = e["modulus"]
        big[f"eig{i + 1}_modulus_dense"] = float(abs(dense[i]))
        big[f"eig{i + 1}_residual"] = e["residual"]
    big["spectral_radius"] = float(abs(dense[0]))
    df = pd.concat([df, pd.DataFrame([big])], ignore_index=True)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "jacobian_calibration.csv", index=False, float_format="%.9g", lineterminator="\n")

    two = df[df.case.isin(MATRICES)]
    for prec, g in two.groupby("precision"):
        print(f"2-D maps, {prec}: {len(g)} cases; largest relative error of sigma_max {g.sigma_rel_error.max():.2e}; "
              f"all converged: {bool(g.converged.all())}; iterations {int(g.iterations.min())} to {int(g.iterations.max())}; "
              f"autodiff vs finite differences (eps {g.fd_eps.iloc[0]:g}): largest relative difference {g.gain_rel_difference.max():.2e}")
    r = two[(two.case == "nonnormal") & (two.point == "(0.0, 0.0)") & (two.precision == "float64")].iloc[0]
    print(f"nonnormal map at the origin: sigma_max exact {r.sigma_exact:.11f}, power iteration {r.sigma_power:.11f}")
    print(f"300 x 300 matrix: sigma_max dense {big['sigma_exact']:.8f}, power {big['sigma_power']:.8f} "
          f"({big['iterations']} iterations, residual {big['residual']:.1e}); spectral radius {big['spectral_radius']:.6f}")
    print("   leading eigenvalue moduli, Arnoldi vs dense: "
          + ", ".join(f"{big[f'eig{i}_modulus_arnoldi']:.8f} vs {big[f'eig{i}_modulus_dense']:.8f} (residual {big[f'eig{i}_residual']:.1e})"
                      for i in (1, 2, 3)))


if __name__ == "__main__":
    main()
