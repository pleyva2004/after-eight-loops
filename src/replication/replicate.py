"""Replication on other hardware and in double precision (not part of the pre-registered plan).

Recollects, for the prompts of the chosen split, what src/p4/collect.py and src/p6/positions.py
recorded on the Apple GPU: the readouts after every loop, the whole-prefix and last-position steps,
and the per-position late steps.  It uses the same helpers (src/lm_common.py), the same batch layout
(one pair x three seeds) and the same initial states, on any device, in float32 or float64.
It writes its own files and never touches outputs/P4 or any other result of the study.

float64: the published model code casts to float32 inside its normalisation layers and inside the
rotary position embedding, so setting the dtype alone would not give double-precision arithmetic.
make_double() replaces those two functions by the same arithmetic in the dtype of their input (the
weights and the stored cos/sin table keep their float32 values, held exactly in float64, so the function
computed is the published one).  check_linearity() then tests the result: the response of one
loop to a change of 1e-10 in one coordinate must double when the change is doubled.

Run (on the machine with the GPU, from the project copy):
    python src/replication/replicate.py --device cuda --dtype float32 --split all  --out repl/f32
    python src/replication/replicate.py --device cuda --dtype float64 --split test --out repl/f64
Add --limit 2 for a short trial.  The run resumes if interrupted (finished pairs are kept in OUT/chunks).
Writes OUT/loops.csv, positions.csv, runs.csv and meta.json.
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import lm_common as lm  # noqa: E402

SEEDS = (11, 23, 47)
MAX_DEPTH = 64
EARLY, LATE = 48, 64               # as in src/p6/positions.py
WINDOW = 8
LOOP_FIELDS = ["prompt", "seed", "t", "logit_target", "logit_other", "nll", "entropy", "top_token", "step", "step_last"]
POS_FIELDS = ["split", "family", "pair", "prompt", "seed", "position", "n_positions", "token", "shared_prefix",
              "step48", "step64", "ratio", "alternation", "share_of_step64"]
RUN_FIELDS = ["split", "family", "pair", "prompt", "seed", "n_positions", "return2_full", "return4_full", "return2_last", "return4_last",
              "alternation_full", "alternation_last"]


def make_double(model) -> None:
    """Replace the two float32 casts of the published code by the same arithmetic in the input's dtype."""
    mod = sys.modules[type(model).__module__]

    def norm_forward(self, x):                              # RMSNorm.forward without x.float()
        return self._norm(x) * self.weight

    mod.RMSNorm.forward = norm_forward

    def rotary(q, k, freqs_cis):                            # apply_rotary_emb_complex_like without .float()
        qk = torch.cat([q, k], dim=2).unflatten(dim=-1, sizes=(-1, 2))
        rot = torch.stack([qk[..., 0] * freqs_cis[..., 0] - qk[..., 1] * freqs_cis[..., 1],
                           qk[..., 1] * freqs_cis[..., 0] + qk[..., 0] * freqs_cis[..., 1]], -1).flatten(3)
        return torch.split(rot, q.shape[2], dim=2)

    mod.apply_rotary_emb_complex_like = rotary
    # The cos/sin table of the rotary embedding is a stored buffer of the checkpoint and stays in float32 when the
    # model is loaded in float64.  Its values are kept and only held in float64 (an exact conversion), so that the
    # function computed is the published one.
    model.freqs_cis = model.freqs_cis.double()
    assert model.freqs_cis.dtype == torch.float64 and next(model.parameters()).dtype == torch.float64


@torch.inference_mode()
def check_linearity(model, tok, device: str) -> dict:
    """Response of one loop to a tiny change of one coordinate, for two sizes.  In true double precision the
    response doubles with the size; in single precision a change of 1e-10 is lost or turns into rounding noise."""
    ids = torch.tensor([lm.encode(tok, "The capital of France is")], device=device)
    e = lm.embed(model, ids)
    x = lm.init_state(model, 11, ids.shape[1]).to(device=e.device, dtype=e.dtype)
    for t in range(4):                                      # a few loops, to be away from the random start
        x = lm.loop_step(model, e, x, t)
    base = lm.loop_step(model, e, x, 4)
    out = {"state_dtype": str(base.dtype), "embedding_dtype": str(e.dtype)}
    for name, eps in (("d1", 1e-10), ("d2", 2e-10)):
        y = x.clone()
        y[0, -1, 7] += eps
        out[name] = float((lm.loop_step(model, e, y, 4) - base).abs().max())
    out["ratio"] = out["d2"] / out["d1"] if out["d1"] > 0 else float("nan")
    out["repeat_difference"] = float((lm.loop_step(model, e, x, 4) - base).abs().max())
    return out


@torch.inference_mode()
def run_pair(model, tok, a: dict, b: dict, device: str) -> tuple[list, list, list]:
    """One batch = one pair x three seeds, laid out exactly as in src/p4/collect.py."""
    ids_a, ids_b = lm.encode(tok, a["text"]), lm.encode(tok, b["text"])
    assert len(ids_a) == len(ids_b), a["pair"]
    n = len(ids_a)
    first_diff = next(i for i in range(n) if ids_a[i] != ids_b[i])
    members = [a] * len(SEEDS) + [b] * len(SEEDS)
    seeds = list(SEEDS) * 2
    ids = torch.tensor([ids_a] * len(SEEDS) + [ids_b] * len(SEEDS), device=device)
    x0 = torch.cat([lm.init_state(model, s, n) for s in seeds])
    e = lm.embed(model, ids)
    x = x0.to(device=e.device, dtype=e.dtype)
    norm = lambda v: v.flatten(1).norm(dim=1)  # noqa: E731
    loops, rel, cos_pos, cos_full, cos_last, prev, energy, kept = [], {}, [], [], [], None, None, {}
    for t in range(1, MAX_DEPTH + 1):
        new = lm.loop_step(model, e, x, t - 1)
        d = new - x
        step = (norm(d) / norm(x).clamp_min(1e-300)).cpu().double().numpy()
        step_last = (norm(d[:, -1:]) / norm(x[:, -1:]).clamp_min(1e-300)).cpu().double().numpy()
        logits = lm.decode(model, new)[:, -1].float().cpu()
        for i, (m, seed) in enumerate(zip(members, seeds)):
            r = lm.readout(logits[i], m["target_token_id"], m["other_token_id"])
            loops.append({"prompt": m["prompt"], "seed": seed, "t": t, **r, "step": step[i], "step_last": step_last[i]})
        if t in (EARLY, LATE):
            size = d.norm(dim=-1)
            rel[t] = (size / x.norm(dim=-1).clamp_min(1e-300)).cpu().double().numpy()
            if t == LATE:
                energy = size.cpu().double().numpy() ** 2
        if t > MAX_DEPTH - WINDOW:
            if prev is not None:
                cs = torch.nn.functional.cosine_similarity
                cos_pos.append(cs(d, prev, dim=-1).cpu().double().numpy())
                cos_full.append(cs(d.flatten(1), prev.flatten(1), dim=-1).cpu().double().numpy())
                cos_last.append(cs(d[:, -1], prev[:, -1], dim=-1).cpu().double().numpy())
            prev = d
        if t in (60, 62, 63):
            kept[t] = new
        x = new
    alternation = np.mean(cos_pos, axis=0)
    alt_full, alt_last = np.mean(cos_full, axis=0), np.mean(cos_last, axis=0)
    one = norm(x - kept[63]).clamp_min(1e-300)
    one_last = norm((x - kept[63])[:, -1:]).clamp_min(1e-300)
    ret = {"return2_full": norm(x - kept[62]) / one, "return4_full": norm(x - kept[60]) / one,
           "return2_last": norm((x - kept[62])[:, -1:]) / one_last, "return4_last": norm((x - kept[60])[:, -1:]) / one_last}
    ret = {k: v.cpu().double().numpy() for k, v in ret.items()}
    tokens = {id(a): [tok.decode([i]) for i in ids_a], id(b): [tok.decode([i]) for i in ids_b]}
    positions, runs = [], []
    for i, (m, seed) in enumerate(zip(members, seeds)):
        key = {"split": m["split"], "family": m["family"], "pair": m["pair"], "prompt": m["prompt"], "seed": seed}
        runs.append({**key, "n_positions": n, **{k: v[i] for k, v in ret.items()}, "alternation_full": alt_full[i], "alternation_last": alt_last[i]})
        for p in range(n):
            positions.append({**key, "position": p, "n_positions": n, "token": tokens[id(m)][p], "shared_prefix": bool(p < first_diff),
                              "step48": rel[EARLY][i, p], "step64": rel[LATE][i, p],
                              "ratio": rel[LATE][i, p] / rel[EARLY][i, p] if rel[EARLY][i, p] > 0 else float("nan"),
                              "alternation": alternation[i, p], "share_of_step64": energy[i, p] / energy[i].sum()})
    return loops, positions, runs


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", choices=("float32", "float64"), default="float32")
    ap.add_argument("--split", choices=("train", "dev", "test", "all"), default="test")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    out = Path(args.out)
    chunks = out / "chunks"
    chunks.mkdir(parents=True, exist_ok=True)
    start = time.time()
    torch.backends.cuda.matmul.allow_tf32 = False           # full-precision float32 products on NVIDIA hardware
    torch.backends.cudnn.allow_tf32 = False
    dtype = torch.float64 if args.dtype == "float64" else torch.float32
    model, tok = lm.load(args.device, dtype)
    if args.dtype == "float64":
        make_double(model)
    lin = check_linearity(model, tok, args.device)
    print("linearity check:", json.dumps(lin), flush=True)
    if args.dtype == "float64":
        assert 1.9 < lin["ratio"] < 2.1, "the loop does not respond linearly to a 1e-10 change: not double precision throughout"

    rows = [json.loads(x) for x in (lm.ROOT / "outputs" / "P4" / "prompts.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    pr = pd.DataFrame(rows)
    if args.split != "all":
        pr = pr[pr.split == args.split]
    pairs = [(g.iloc[0].to_dict(), g.iloc[1].to_dict()) for _, g in pr.sort_values("prompt").groupby("pair", sort=True)]
    if args.limit:
        pairs = pairs[: args.limit]
    done = 0
    for i, (a, b) in enumerate(pairs, 1):
        files = {k: chunks / f"{a['pair']}.{k}.csv" for k in ("loops", "positions", "runs")}
        if not all(f.is_file() for f in files.values()):
            loops, positions, runs = run_pair(model, tok, a, b, args.device)
            for k, data_, fields in (("loops", loops, LOOP_FIELDS), ("positions", positions, POS_FIELDS), ("runs", runs, RUN_FIELDS)):
                tmp = files[k].with_suffix(".tmp")
                pd.DataFrame(data_)[fields].to_csv(tmp, index=False, float_format="%.17g")
                tmp.replace(files[k])
            done += 1
        if i % 10 == 0 or i == len(pairs):
            print(f"  pair {i}/{len(pairs)}, {time.time() - start:.0f} s", flush=True)
    for k in ("loops", "positions", "runs"):
        parts = [pd.read_csv(chunks / f"{a['pair']}.{k}.csv") for a, _ in pairs]
        pd.concat(parts).to_csv(out / f"{k}.csv", index=False, float_format="%.17g")
    meta = {"device": args.device, "dtype": args.dtype, "split": args.split, "pairs": len(pairs), "pairs_computed_in_this_call": done,
            "seconds": round(time.time() - start, 1), "linearity_check": lin, "seeds": list(SEEDS), "max_depth": MAX_DEPTH,
            "torch": torch.__version__, "python": platform.python_version(), "platform": platform.platform(),
            "tf32_matmul": bool(torch.backends.cuda.matmul.allow_tf32), "tf32_cudnn": bool(torch.backends.cudnn.allow_tf32),
            "model_revision": lm.REVISION, "double_precision_patch": args.dtype == "float64"}
    try:
        import transformers
        meta["transformers"] = transformers.__version__
    except Exception:  # noqa: BLE001
        pass
    if args.device.startswith("cuda"):
        meta["gpu"] = torch.cuda.get_device_name()
        meta["gpu_memory_total_gb"] = round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1)
        meta["gpu_peak_allocated_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
        meta["cuda"] = torch.version.cuda
    (out / "meta.json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(meta), flush=True)
    print(f"DONE {args.dtype} {args.split}: {len(pairs)} pairs in {time.time() - start:.0f} s -> {out}", flush=True)


if __name__ == "__main__":
    main()
