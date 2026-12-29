"""Phase P4: collect readouts from Huginn for the locked prompt set.

For every matched pair (two prompts of equal length) and every seed, runs the recurrent
loop to depth 64 and records the two candidate logits, the full-vocabulary negative log
likelihood of the target and the relative state change.  readouts.csv holds the five
planned depths (4, 8, 16, 32, 64); loops.csv holds the same quantities after every loop.
One batch holds one pair x three seeds = six sequences; both members of a pair start
from the same initial state for a given seed.

The script prints progress only.  It never prints a logit, a loss or an accuracy, so
running it does not show anyone the held-out outcomes.

Run from the project root:   ./run.sh python src/p4/collect.py            (resumes if interrupted)
Smoke test on two pairs:     ./run.sh python src/p4/collect.py --limit 2 --run-id smoke
Writes outputs/P4/readouts.csv, features.csv, loops.csv, state_manifest.csv, collection.json,
collection_log.txt.
Last-position states go to the cache folder outside the project (see lm_common.CACHE).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import lm_common as lm  # noqa: E402

OUT = lm.ROOT / "outputs" / "P4"
SEEDS = (11, 23, 47)
DEPTHS = (4, 8, 16, 32, 64)
MAX_DEPTH = 64
DEVICE = "mps"
READ_FIELDS = ["family", "pair", "prompt", "split", "seed", "depth", "logit_target", "logit_other",
               "nll", "step"]
LOOP_FIELDS = ["prompt", "seed", "t", "logit_target", "logit_other", "nll", "entropy", "top_token",
               "step", "step_last"]


def atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def run_pair(model, tok, a: dict, b: dict, state_file: Path) -> dict:
    ids_a, ids_b = lm.encode(tok, a["text"]), lm.encode(tok, b["text"])
    assert len(ids_a) == len(ids_b), a["pair"]
    members = [a] * len(SEEDS) + [b] * len(SEEDS)
    seeds = list(SEEDS) * 2
    ids = torch.tensor([ids_a] * len(SEEDS) + [ids_b] * len(SEEDS), device=DEVICE)
    x0 = torch.cat([lm.init_state(model, s, len(ids_a)) for s in seeds])
    tr = lm.trace(model, ids, x0, MAX_DEPTH, range(1, MAX_DEPTH + 1), keep_states=True)

    states = tr["states"].numpy().astype(np.float16)          # (6, 64, width), last position
    state_file.parent.mkdir(parents=True, exist_ok=True)
    tmp = state_file.with_suffix(".tmp.npy")
    np.save(tmp, states)
    os.replace(tmp, state_file)

    readouts, features, steps = [], [], []
    for i, (row, seed) in enumerate(zip(members, seeds)):
        key = {"family": row["family"], "pair": row["pair"], "prompt": row["prompt"],
               "split": row["split"], "seed": seed}
        per_depth = {}
        for t in range(1, MAX_DEPTH + 1):
            r = lm.readout(tr["logits"][t][i], row["target_token_id"], row["other_token_id"])
            per_depth[t] = r
            # step: change of the whole prefix state in loop t; step_last: of the last position only
            steps.append({"prompt": row["prompt"], "seed": seed, "t": t,
                          "logit_target": r["logit_target"], "logit_other": r["logit_other"],
                          "nll": r["nll"], "entropy": r["entropy"], "top_token": r["top_token"],
                          "step": float(tr["step_full"][i, t - 1]),
                          "step_last": float(tr["step_last"][i, t - 1])})
        for d in DEPTHS:
            r = per_depth[d]
            readouts.append({**key, "depth": d, "logit_target": r["logit_target"],
                             "logit_other": r["logit_other"], "nll": r["nll"],
                             "step": float(tr["step_full"][i, d - 1])})
        r8 = per_depth[8]
        feat = {**key, "n_tokens": len(ids_a), "entropy8": r8["entropy"],
                "margin8_abs": abs(r8["logit_target"] - r8["logit_other"])}
        for t in (5, 6, 7, 8):
            feat[f"step{t}"] = float(tr["step_full"][i, t - 1])
            feat[f"step_last{t}"] = float(tr["step_last"][i, t - 1])
        features.append(feat)
    return {"readouts": readouts, "features": features, "steps": steps,
            "state_sha256": lm.sha256(state_file), "state_shape": list(states.shape),
            "order": [[m["prompt"], s] for m, s in zip(members, seeds)]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", default="p4-main-v1")
    ap.add_argument("--limit", type=int, default=0, help="only the first N training pairs (smoke test)")
    args = ap.parse_args()

    prompts_file = OUT / "prompts.jsonl"
    rows = [json.loads(line) for line in prompts_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    pairs = {}
    for r in rows:
        pairs.setdefault(r["pair"], []).append(r)
    assert len(rows) == 400 and len(pairs) == 200 and all(len(v) == 2 for v in pairs.values())
    order = sorted(pairs)
    if args.limit:
        order = [p for p in order if pairs[p][0]["split"] == "train"][: args.limit]

    settings = {"run_id": args.run_id, "model": lm.REPO_ID, "revision": lm.REVISION, "device": DEVICE,
                "dtype": "float32", "seeds": list(SEEDS), "depths": list(DEPTHS), "max_depth": MAX_DEPTH,
                "batch": "one pair x three seeds, members share the initial state per seed",
                "decoded": "after every loop",
                "prompts_sha256": lm.sha256(prompts_file), "torch": torch.__version__}
    tag = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()[:16]
    base = lm.CACHE / "P4" / f"{args.run_id}-{tag}"
    chunk_dir, state_dir = base / "chunks", base / "states"
    chunk_dir.mkdir(parents=True, exist_ok=True)

    log = [f"run {args.run_id}, settings tag {tag}", json.dumps(settings, sort_keys=True)]
    todo = [p for p in order if not (chunk_dir / f"{p}.json").is_file()]
    print(f"{len(order)} pairs in this run, {len(order) - len(todo)} already done, {len(todo)} to do", flush=True)
    if todo:
        model, tok = lm.load(DEVICE)
        t0 = time.time()
        for n, p in enumerate(todo, 1):
            a, b = sorted(pairs[p], key=lambda r: r["prompt"])
            chunk = run_pair(model, tok, a, b, state_dir / f"{p}.npy")
            chunk["settings_tag"] = tag
            atomic_write(chunk_dir / f"{p}.json", json.dumps(chunk))
            if n % 10 == 0 or n == len(todo):
                el = time.time() - t0
                print(f"  {n}/{len(todo)} pairs, {el:.0f} s elapsed, about {el / n * (len(todo) - n):.0f} s left", flush=True)
        log.append(f"collected {len(todo)} pairs in {time.time() - t0:.0f} s on {DEVICE}")

    readouts, features, steps, manifest = [], [], [], []
    for p in order:
        chunk = json.loads((chunk_dir / f"{p}.json").read_text(encoding="utf-8"))
        assert chunk["settings_tag"] == tag
        readouts += chunk["readouts"]
        features += chunk["features"]
        steps += chunk["steps"]
        manifest.append({"pair": p, "file": f"{p}.npy", "sha256": chunk["state_sha256"],
                         "shape": "x".join(map(str, chunk["state_shape"])),
                         "rows": ";".join(f"{q}:{s}" for q, s in chunk["order"])})
    suffix = "" if not args.limit else f"_{args.run_id}"
    rd = pd.DataFrame(readouts)[READ_FIELDS].sort_values(["prompt", "seed", "depth"])
    ft = pd.DataFrame(features).sort_values(["prompt", "seed"])
    st = pd.DataFrame(steps)[LOOP_FIELDS].sort_values(["prompt", "seed", "t"])
    rd.to_csv(OUT / f"readouts{suffix}.csv", index=False, float_format="%.9g", lineterminator="\n")
    ft.to_csv(OUT / f"features{suffix}.csv", index=False, float_format="%.9g", lineterminator="\n")
    st.to_csv(OUT / f"loops{suffix}.csv", index=False, float_format="%.9g", lineterminator="\n")
    pd.DataFrame(manifest).to_csv(OUT / f"state_manifest{suffix}.csv", index=False, lineterminator="\n")

    # completeness checks: counts and validity only, no outcome values
    num = np.concatenate([rd[["logit_target", "logit_other", "nll", "step"]].to_numpy().ravel(),
                          st[["logit_target", "logit_other", "nll", "entropy", "step", "step_last"]].to_numpy().ravel()])
    # two-candidate softmax over the pair of logits, against the tanh form
    z = st[["logit_target", "logit_other"]].to_numpy(dtype=np.float64)
    ez = np.exp(z - z.max(axis=1, keepdims=True))
    p_pair = ez[:, 0] / ez.sum(axis=1)
    ident = np.abs(np.tanh((z[:, 0] - z[:, 1]) / 2) - (2 * p_pair - 1)).max()
    same = rd.merge(st, left_on=["prompt", "seed", "depth"], right_on=["prompt", "seed", "t"], suffixes=("", "_loop"))
    agree = len(same) == len(rd) and all(np.array_equal(same[c].to_numpy(), same[c + "_loop"].to_numpy())
                                         for c in ("logit_target", "logit_other", "nll", "step"))
    log += [
        f"readout rows: {len(rd)} (expected {len(order) * 2 * len(SEEDS) * len(DEPTHS)})",
        f"unique (prompt, seed, depth): {len(rd.drop_duplicates(['prompt', 'seed', 'depth']))}",
        f"rows per split: {rd.groupby('split').size().to_dict()}",
        f"rows per seed: {rd.groupby('seed').size().to_dict()}",
        f"rows per depth: {rd.groupby('depth').size().to_dict()}",
        f"all values finite: {bool(np.isfinite(num).all())}; nll >= 0: {bool((rd.nll >= 0).all())}; "
        f"step >= 0: {bool((rd.step >= 0).all())}",
        f"loop rows: {len(st)} (expected {len(order) * 2 * len(SEEDS) * MAX_DEPTH}); "
        f"readouts.csv equals loops.csv at the five depths: {agree}",
        f"feature rows: {len(ft)}; state files: {len(manifest)} "
        f"({sum(math.prod(map(int, m['shape'].split('x'))) for m in manifest) * 2 / 1e9:.2f} GB as float16)",
        f"two-candidate identity tanh((z_t - z_o)/2) = 2 p_pair(target) - 1 over all {len(st)} loop rows: "
        f"largest absolute error {ident:.3e}",
        f"state cache: ~/{(state_dir).relative_to(Path.home())}",
    ]
    atomic_write(OUT / f"collection{suffix}.json", json.dumps(
        {**settings, "settings_tag": tag, "state_cache": f"~/{state_dir.relative_to(Path.home())}",
         "state_layout": "one file per pair: (6 sequences, 64 loops, width) float16, last position; row order in state_manifest.csv",
         "rerun": "./run.sh python src/p4/collect.py"}, indent=2) + "\n")
    atomic_write(OUT / f"collection_log{suffix}.txt", "\n".join(log) + "\n")
    print("\n".join(log[2:]), flush=True)


if __name__ == "__main__":
    main()
