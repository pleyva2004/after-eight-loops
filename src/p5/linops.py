"""Matrix-free tools for experiment C: largest singular value by power iteration and
leading eigenvalues by Arnoldi iteration, for a linear map known only through the products
v -> J v and u -> J^T u.  Used on the 2-D maps of P2 (calibration) and on the model."""
from __future__ import annotations

import numpy as np
import torch


def power_sigma(jvp, vjp, v0: torch.Tensor, tol: float = 1e-4, max_iter: int = 60) -> dict:
    """Largest singular value of J by power iteration on J^T J.

    Stops when sigma changes by less than TOL (relative) in two successive iterations.
    residual = |J^T u - sigma v| / sigma for the returned pair (u = J v / sigma); it is zero
    for an exact singular pair."""
    v = v0 / v0.norm()
    sigma_prev, calm, history = 0.0, 0, []
    for it in range(1, max_iter + 1):
        used = v                         # the vector that sigma, u and the residual of this iteration belong to
        w = jvp(v)
        sigma = float(w.norm())
        u = w / sigma
        z = vjp(u)
        residual = float((z - sigma * v).norm() / sigma)
        history.append(sigma)
        calm = calm + 1 if abs(sigma - sigma_prev) <= tol * sigma else 0
        if calm >= 2:
            break
        sigma_prev = sigma
        v = z / z.norm()
    return {"sigma": sigma, "v": used, "u": u, "iterations": it, "residual": residual,
            "converged": calm >= 2, "history": history}


def leading_eigs(jvp_numpy, n: int, k: int = 3, tol: float = 1e-4, ncv: int = 24, maxiter: int = 400,
                 seed: int = 0) -> list[dict]:
    """The K eigenvalues of largest modulus by implicitly restarted Arnoldi (ARPACK), with the
    residual |J v - lambda v| / |lambda| of each (v of unit length).  JVP_NUMPY maps a float64
    numpy vector to J v.  Returns [] if ARPACK finds none."""
    from scipy.sparse.linalg import ArpackNoConvergence, LinearOperator, eigs

    count = [0]

    def mv(x):
        count[0] += 1
        return jvp_numpy(np.asarray(x, dtype=np.float64).ravel())

    op = LinearOperator((n, n), matvec=mv, dtype=np.float64)
    v0 = np.random.default_rng(seed).standard_normal(n)
    try:
        vals, vecs = eigs(op, k=k, which="LM", tol=tol, ncv=ncv, maxiter=maxiter, v0=v0)
        done = True
    except ArpackNoConvergence as err:
        vals, vecs, done = err.eigenvalues, err.eigenvectors, False
    out = []
    for i in np.argsort(-np.abs(vals)):
        lam, v = vals[i], vecs[:, i]
        v = v / np.linalg.norm(v)
        jv = jvp_numpy(v.real) + 1j * jvp_numpy(v.imag)
        out.append({"real": float(lam.real), "imag": float(lam.imag), "modulus": float(abs(lam)),
                    "residual": float(np.linalg.norm(jv - lam * v) / abs(lam)),
                    "converged": done, "matvecs": count[0]})
    return out


def autograd_ops(fn, x0: torch.Tensor):
    """(jvp, vjp) for the Jacobian of FN at X0, by reverse-mode differentiation only.
    The product J v is obtained by differentiating the map u -> J^T u (which is linear in u)."""

    def vjp(u):
        x = x0.detach().clone().requires_grad_(True)
        (g,) = torch.autograd.grad(fn(x), x, grad_outputs=u.to(x0.dtype))
        return g.detach()

    def jvp(v):
        x = x0.detach().clone().requires_grad_(True)
        y = fn(x)
        u = torch.zeros_like(y, requires_grad=True)
        (g,) = torch.autograd.grad(y, x, grad_outputs=u, create_graph=True)
        (jv,) = torch.autograd.grad(g, u, grad_outputs=v.to(x0.dtype))
        return jv.detach()

    return jvp, vjp


def chain(ops: list):
    """(jvp, vjp) of the product J_n ... J_1 for OPS = [(jvp_1, vjp_1), ..., (jvp_n, vjp_n)]."""

    def jvp(v):
        for j, _ in ops:
            v = j(v)
        return v

    def vjp(u):
        for _, t in reversed(ops):
            u = t(u)
        return u

    return jvp, vjp
