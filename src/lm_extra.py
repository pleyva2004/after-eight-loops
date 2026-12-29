"""Helpers for the experiments of P5 and P6, built on lm_common (which stays frozen after P3).

Loop numbering follows lm_common: H_t is the state after t loops, and loop t is
lm.loop_step(model, e, H_{t-1}, t - 1).
"""
from __future__ import annotations

import torch

import lm_common as lm


def ids_tensor(token_ids, device, batch: int = 1) -> torch.Tensor:
    return torch.tensor([list(token_ids)] * batch, device=device)


@torch.no_grad()
def run_to(model, ids: torch.Tensor, x0: torch.Tensor, depth: int, keep: bool = False):
    """E and the full state after DEPTH loops.  With KEEP, also the list [H_0, ..., H_depth].
    Uses no_grad (not inference mode) so the returned tensors can enter autograd later."""
    e = lm.embed(model, ids)
    x = x0.to(device=e.device, dtype=e.dtype)
    traj = [x] if keep else None
    for t in range(1, depth + 1):
        x = lm.loop_step(model, e, x, t - 1)
        if keep:
            traj.append(x)
    return (e, x, traj) if keep else (e, x)


@torch.no_grad()
def continue_loop(model, e: torch.Tensor, x: torch.Tensor, t_from: int, t_to: int,
                  read_depths=(), hook=None, all_positions: bool = False, each_loop=None) -> dict:
    """Apply loops t_from + 1 ... t_to to X (the state after loop t_from).

    HOOK(t, x) may return a replacement for the state after loop t.
    EACH_LOOP(t, x), if given, is called after every loop (after the hook); its return
    values are collected in out["each"].
    Logits are returned at READ_DEPTHS (last position unless ALL_POSITIONS)."""
    out = {"logits": {}, "each": []}
    for t in range(t_from + 1, t_to + 1):
        x = lm.loop_step(model, e, x, t - 1)
        if hook is not None:
            r = hook(t, x)
            if r is not None:
                x = r
        if each_loop is not None:
            out["each"].append(each_loop(t, x))
        if t in read_depths:
            lg = lm.decode(model, x)
            out["logits"][t] = (lg if all_positions else lg[:, -1]).float().cpu()
    out["final"] = x
    return out


def unit_direction(seed: int, width: int) -> torch.Tensor:
    """A reproducible random unit vector (float64, CPU)."""
    g = torch.Generator(device="cpu").manual_seed(int(seed))
    v = torch.randn(width, generator=g, dtype=torch.float64)
    return v / v.norm()


def random_subspace(seed: int, width: int, k: int) -> torch.Tensor:
    """A reproducible random k-dimensional subspace: (width, k) with orthonormal columns."""
    g = torch.Generator(device="cpu").manual_seed(int(seed))
    q, _ = torch.linalg.qr(torch.randn(width, k, generator=g, dtype=torch.float64))
    return q


def continuation_nll(logits: torch.Tensor, token_ids, n_prefix: int, n_cont: int) -> torch.Tensor:
    """Mean negative log likelihood (nats per token) of the N_CONT tokens that follow the first
    N_PREFIX tokens, for each sequence of a batch that read the same token ids.
    LOGITS: (batch, positions, vocabulary) for the sequence [begin-of-text, tokens...]."""
    ids = torch.as_tensor(list(token_ids))
    logp = torch.log_softmax(logits.double(), dim=-1)
    pos = torch.arange(n_prefix, n_prefix + n_cont)          # position p predicts token p + 1
    return -logp[:, pos, ids[pos + 1]].mean(dim=1)
