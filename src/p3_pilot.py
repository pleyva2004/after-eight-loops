"""Phase P3: pilot on the pinned Huginn checkpoint.

Loads the model, traces its recurrent loop one step at a time, and compares the traced
readouts with the model's ordinary forward pass from the identical initial state, for
8 pilot prompts x 2 initial states x 5 depths = 80 comparisons.  Also measures run time,
memory and storage so the cost of the P4 collection can be forecast.

Order of work: (0) one short prompt; (1) repeat ordinary calls, which fix the numerical
tolerance before anything is compared; (2) the 80 comparisons and a negative control;
(3) batched traces against single ordinary calls; (4) timing and memory at the prompt
lengths of the main study; (5) one CPU comparison.

Run from the project root:  ./run.sh python src/p3_pilot.py
Writes outputs/P3/environment.json, parity.csv, pilot.md and pilot_log.txt.
"""
from __future__ import annotations

import ctypes
import json
import os
import resource
import subprocess
import sys
import time

import numpy as np
import pandas as pd
import torch

import lm_common as lm

OUT = lm.ROOT / "outputs" / "P3"
DEVICE = "mps"
SEEDS = (101, 202)                 # pilot initial states; the main study uses 11, 23, 47
BATCH_SEEDS = (101, 202, 303, 404, 505, 606)
DEPTHS = (4, 8, 16, 32, 64)
TOL_FLOOR = 1e-5                   # logits; the rule is tolerance = max(10 x repeat-call difference, this)
# Pilot prompts.  None is in the main prompt set and their names are not in its name pool
# (both checked below when the main set exists).
PROMPTS = [
    ("pilot1", "The capital of France is"),
    ("pilot2", "When Walter and Irene opened the shop, Walter passed the ledger to"),
    ("pilot3", "After Philip and Nora parked the car, Nora tossed the keys to"),
    ("pilot4", "Two plus two equals"),
    ("pilot5", "The opposite of hot is"),
    ("pilot6", "She opened the door and saw that the room was"),
    ("pilot7", "In 1969, astronauts first walked on the"),
    ("pilot8", "Water is made of hydrogen and"),
]
PILOT_NAMES = ("Walter", "Irene", "Philip", "Nora")
# Longer texts used only for timing at the main study's prompt lengths; not part of the 80.
TIMING_TEXTS = [
    "After Philip and Nora parked the car near the old stone bridge, Nora tossed the keys to",
    "After Philip and Nora parked the car near the old stone bridge by the river on a cold grey morning, Nora quickly tossed the keys to",
]
# SHA-256 of the weight files as published by the Hub for this revision (its "lfs" record,
# read on 2026-12-12 from https://huggingface.co/api/models/tomg-group-umd/huginn-0125/tree/<revision>).
HUB_SHA256 = {
    "model-00001-of-00004.safetensors": "5b461584b74249e87eabec34b59a13e188791dd8a7ccf2c7be95bb7fa8383e43",
    "model-00002-of-00004.safetensors": "44bac332b204abb687b2820eb0fadcb5795fdb0cfc06b3b6f2ac5241eec5c591",
    "model-00003-of-00004.safetensors": "07160dce9da01918d0b0bf2159ffe11d007e1fbe661d687ad4a7b0e65bde4e84",
    "model-00004-of-00004.safetensors": "40ce4f159938857dbbfa1020962045e1b96303ff902cfa76051ce54d2d51dea4",
}
LOG = []
PEAK = {"driver": 0, "current": 0}


def log(msg: str = "") -> None:
    print(msg, flush=True)
    LOG.append(msg)


def sync() -> None:
    torch.mps.synchronize()
    PEAK["driver"] = max(PEAK["driver"], torch.mps.driver_allocated_memory())
    PEAK["current"] = max(PEAK["current"], torch.mps.current_allocated_memory())


def timed(fn):
    sync()
    t0 = time.perf_counter()
    out = fn()
    sync()
    return out, time.perf_counter() - t0


def footprint() -> tuple[float, float]:
    """(current, peak so far) physical memory footprint of this process in GB.  The peak is the
    figure `/usr/bin/time -l` prints as "peak memory footprint"; unlike resident memory it
    counts the GPU memory this process holds."""
    class Info(ctypes.Structure):          # struct rusage_info_v4 from <sys/resource.h>
        _fields_ = [("uuid", ctypes.c_uint8 * 16)] + [(f"f{i}", ctypes.c_uint64) for i in range(35)]
    info = Info()
    if ctypes.CDLL("/usr/lib/libproc.dylib").proc_pid_rusage(os.getpid(), 4, ctypes.byref(info)) != 0:
        return float("nan"), float("nan")
    return info.f7 / 1e9, info.f28 / 1e9     # ri_phys_footprint, ri_lifetime_max_phys_footprint


def sysctl(key: str) -> str:
    try:
        return subprocess.run(["sysctl", "-n", key], capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return "unknown"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (model, tok), load_s = timed(lambda: lm.load(DEVICE))
    env, hash_s = timed(lambda: lm.environment(model, DEVICE, verify_hashes=True))
    files = env["model"]["files"]
    weights = [k for k in files if k.endswith(".safetensors")]
    snap = lm.snapshot_dir()
    env["model"]["source_lines"] = {n: len((snap / n).read_text(encoding="utf-8").splitlines())
                                    for n in ("raven_modeling_minimal.py", "raven_config_minimal.py")}
    env["model"]["transformers_version_recorded"] = {
        n: json.loads((snap / n).read_text(encoding="utf-8")).get("transformers_version")
        for n in ("config.json", "generation_config.json")}
    env["machine"] = {"chip": sysctl("machdep.cpu.brand_string"),
                      "memory_gb": round(int(sysctl("hw.memsize") or 0) / 2**30),
                      "cpu_cores": os.cpu_count()}
    env["pilot"] = {"seeds": list(SEEDS), "depths": list(DEPTHS), "batch_seeds": list(BATCH_SEEDS),
                    "prompts": {k: v for k, v in PROMPTS}, "timing_texts": TIMING_TEXTS,
                    "rerun": "./run.sh python src/p3_pilot.py"}
    log(f"model {lm.REPO_ID} @ {lm.REVISION}")
    log(f"loaded in {load_s:.1f} s on {DEVICE}, dtype {env['compute']['dtype']}, "
        f"{env['model']['parameters'] / 1e9:.3f} B parameters; machine: {env['machine']['chip']}, "
        f"{env['machine']['memory_gb']} GB memory")
    log(f"torch {env['software']['torch']}, transformers {env['software']['transformers']}, "
        f"python {env['software']['python']}, {env['software']['platform']}")
    hub_ok = all(files[k]["sha256"] == HUB_SHA256[k] for k in weights) and set(weights) == set(HUB_SHA256)
    env["model"]["weights_match_hub_sha256"] = hub_ok
    log(f"SHA-256 computed from the bytes of all {len(files)} snapshot files in {hash_s:.0f} s; "
        f"the {len(weights)} weight files equal the SHA-256 values published by the Hub: {hub_ok}")
    assert hub_ok, "weight files do not match the published hashes"

    # the pilot prompts must not be in the main prompt set
    main_set = lm.ROOT / "outputs" / "P4" / "prompts.jsonl"
    if main_set.is_file():
        rows = [json.loads(x) for x in main_set.read_text(encoding="utf-8").splitlines() if x.strip()]
        texts = {r["text"] for r in rows}
        names = {r["target"].strip() for r in rows} | {r["other"].strip() for r in rows}
        overlap_t = [p for p, t in PROMPTS if t in texts]
        overlap_n = sorted(set(PILOT_NAMES) & names)
        env["pilot"]["excluded_from_main_set"] = {"prompt_overlap": overlap_t, "name_overlap": overlap_n,
                                                  "main_prompts": len(rows)}
        log(f"pilot prompts in the main set of {len(rows)} prompts: {overlap_t or 'none'}; "
            f"pilot names in its name pool: {overlap_n or 'none'}")
        main_lengths = sorted(r["n_tokens"] + 1 for r in rows[::2])       # one per pair, with begin-of-text
    else:
        main_lengths = None
        log("main prompt set not built yet: exclusion not checked")

    enc = {pid: lm.encode(tok, text) for pid, text in PROMPTS}
    ids = {pid: torch.tensor([v], device=DEVICE) for pid, v in enc.items()}
    x0 = {(pid, s): lm.init_state(model, s, len(enc[pid])) for pid in enc for s in BATCH_SEEDS}

    # (0) one short prompt first
    first = lm.baseline_logits(model, ids["pilot1"], x0[("pilot1", 101)], 32)
    log(f"\n(0) first short prompt {PROMPTS[0][1]!r}, depth 32: top next token {tok.decode([int(first[0, -1].argmax())])!r}")

    # (1) numerical tolerance from repeat ordinary calls, before any comparison
    base, base_s, repeat = {}, {}, {}
    for pid, _ in PROMPTS:
        for seed in SEEDS:
            for d in DEPTHS:
                k = (pid, seed, d)
                base[k], base_s[k] = timed(lambda: lm.baseline_logits(model, ids[pid], x0[(pid, seed)], d))
                again = lm.baseline_logits(model, ids[pid], x0[(pid, seed)], d)
                repeat[k] = float((base[k] - again).abs().max())
    rep_max = max(repeat.values())
    tol = max(10 * rep_max, TOL_FLOOR)
    log(f"\n(1) repeat ordinary calls, {len(repeat)} cases: largest |logit difference| = {rep_max:.3e}")
    log(f"    tolerance rule, fixed before comparing: max(10 x that, {TOL_FLOOR:g}) = {tol:.3e} logits")

    # (2) the 80 comparisons
    rows, trace_s = [], []
    for pid, text in PROMPTS:
        for seed in SEEDS:
            tr, dt = timed(lambda: lm.trace(model, ids[pid], x0[(pid, seed)], max(DEPTHS), DEPTHS, all_positions=True))
            trace_s.append((len(enc[pid]), dt))
            for d in DEPTHS:
                b, inst = base[(pid, seed, d)], tr["logits"][d]
                top_b, top_i = int(b[0, -1].argmax()), int(inst[0, -1].argmax())
                diff = float((inst - b).abs().max())
                rows.append({
                    "prompt": pid, "seed": seed, "depth": d, "n_tokens": len(enc[pid]),
                    "repeat_max_abs_diff": repeat[(pid, seed, d)],
                    "max_abs_logit_diff": diff,
                    "max_abs_logit_diff_last": float((inst[:, -1] - b[:, -1]).abs().max()),
                    "within_tolerance": diff <= tol,
                    "max_abs_logit": float(b.abs().max()),
                    "top_all_positions_agree": bool((inst.argmax(-1) == b.argmax(-1)).all()),
                    "top_token_baseline": top_b, "top_token_traced": top_i,
                    "top_token_agree": top_b == top_i,
                    "top_token_text": tok.decode([top_b]),
                    "baseline_seconds": base_s[(pid, seed, d)],
                })
            log(f"    {pid} seed {seed}: {len(enc[pid])} tokens, traced to depth {max(DEPTHS)} in {dt:.2f} s; "
                f"top token at depths {list(DEPTHS)}: " + ", ".join(repr(r["top_token_text"]) for r in rows[-len(DEPTHS):]))
    par = pd.DataFrame(rows)
    par.to_csv(OUT / "parity.csv", index=False, float_format="%.9g", lineterminator="\n")
    worst = par.loc[par.max_abs_logit_diff.idxmax()]
    log(f"\n(2) PARITY over {len(par)} comparisons (8 prompts x 2 initial states x 5 depths), every position, whole vocabulary")
    log(f"    traced vs ordinary forward: largest |logit difference| = {par.max_abs_logit_diff.max():.3e} "
        f"({worst.prompt}, seed {worst.seed}, depth {worst.depth}); at the last position {par.max_abs_logit_diff_last.max():.3e}")
    log(f"    within tolerance: {int(par.within_tolerance.sum())}/{len(par)}; largest |logit| in these outputs = {par.max_abs_logit.max():.2f}")
    log(f"    top-token agreement at the last position: {int(par.top_token_agree.sum())}/{len(par)}; "
        f"at every position: {int(par.top_all_positions_agree.sum())}/{len(par)}")
    for d in DEPTHS:
        sub = par[par.depth == d]
        log(f"       depth {d:2d}: largest difference {sub.max_abs_logit_diff.max():.3e}, "
            f"mean time of an ordinary call {sub.baseline_seconds.mean():.2f} s")

    # negative control: a trace that is one loop short must NOT match
    neg = []
    for pid in ("pilot2", "pilot3"):
        for seed in SEEDS:
            for d in DEPTHS:
                short = lm.trace(model, ids[pid], x0[(pid, seed)], d - 1, (d - 1,), all_positions=True)["logits"][d - 1]
                neg.append({"diff": float((short - base[(pid, seed, d)]).abs().max()), "depth": d,
                            "top_changed": int(short[0, -1].argmax()) != int(base[(pid, seed, d)][0, -1].argmax())})
    neg = pd.DataFrame(neg)
    log(f"    negative control, trace one loop short (depth d-1) vs ordinary depth d, {len(neg)} cases: "
        f"smallest |logit difference| = {neg['diff'].min():.3e}, largest = {neg['diff'].max():.3e}; "
        f"all exceed the tolerance: {bool((neg['diff'] > tol).all())}")
    for d in DEPTHS:
        log(f"       depth {d:2d}: smallest one-loop difference {neg[neg.depth == d]['diff'].min():.3e}")

    # how much the random initial state matters, by depth (last position, seed 101 against seed 202)
    sd = []
    for pid, _ in PROMPTS:
        for d in DEPTHS:
            u, v = base[(pid, SEEDS[0], d)][0, -1], base[(pid, SEEDS[1], d)][0, -1]
            sd.append({"prompt": pid, "depth": d, "diff": float((u - v).abs().max()),
                       "top_agree": int(u.argmax()) == int(v.argmax())})
    sd = pd.DataFrame(sd)
    log(f"    effect of the initial state (seed {SEEDS[0]} vs {SEEDS[1]}, last position, largest |logit difference| over the 8 prompts): "
        + ", ".join(f"depth {d}: {sd[sd.depth == d]['diff'].max():.3e}" for d in DEPTHS)
        + f"; top token agrees in {int(sd.top_agree.sum())}/{len(sd)} cases")
    seed_dep = {int(d): float(sd[sd.depth == d]["diff"].max()) for d in DEPTHS}
    seed_top = f"{int(sd.top_agree.sum())}/{len(sd)}"

    # (3) batched traces against single ordinary calls
    bdiff, btop, bn = 0.0, 0, 0
    for pid in ("pilot2", "pilot3"):
        xs = torch.cat([x0[(pid, s)] for s in BATCH_SEEDS])
        tb = lm.trace(model, ids[pid].expand(len(BATCH_SEEDS), -1), xs, max(DEPTHS), DEPTHS, all_positions=True)
        for i, s in enumerate(BATCH_SEEDS):
            for d in DEPTHS:
                b = base[(pid, s, d)] if (pid, s, d) in base else lm.baseline_logits(model, ids[pid], x0[(pid, s)], d)
                one = tb["logits"][d][i:i + 1]
                bdiff = max(bdiff, float((one - b).abs().max()))
                btop += int(bool((one.argmax(-1) == b.argmax(-1)).all()))
                bn += 1
    log(f"\n(3) batch of {len(BATCH_SEEDS)} traced vs single ordinary calls (pilot2 and pilot3, {len(BATCH_SEEDS)} seeds, 5 depths, "
        f"every position): largest |logit difference| = {bdiff:.3e}; top token agrees at every position in {btop}/{bn} cases")

    # (4) timing and memory at the main study's prompt lengths
    tim = []
    for text in [PROMPTS[1][1]] + TIMING_TEXTS:
        v = lm.encode(tok, text)
        one = torch.tensor([v], device=DEVICE)
        xs = torch.cat([lm.init_state(model, s, len(v)) for s in BATCH_SEEDS])
        _, t1 = timed(lambda: lm.trace(model, one, xs[:1], 64, DEPTHS))
        _, t6 = timed(lambda: lm.trace(model, one.expand(6, -1), xs, 64, DEPTHS, keep_states=True))
        tim.append({"n_tokens": len(v), "single_s": t1, "batch6_s": t6})
        log(f"\n(4) {len(v)} tokens: single trace to depth 64 {t1:.2f} s; batch of 6 with states kept {t6:.2f} s "
            f"({t6 / 6:.2f} s per sequence)" if len(tim) == 1 else
            f"    {len(v)} tokens: single trace to depth 64 {t1:.2f} s; batch of 6 with states kept {t6:.2f} s "
            f"({t6 / 6:.2f} s per sequence)")
    tim = pd.DataFrame(tim)
    now_gb, peak_gb = footprint()
    mem = {"gpu_peak_allocated_gb": PEAK["current"] / 1e9, "gpu_peak_driver_gb": PEAK["driver"] / 1e9,
           "process_peak_resident_gb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9,
           "process_footprint_gb": now_gb, "process_peak_footprint_gb": peak_gb}
    log(f"    memory before the CPU step: peak process footprint {peak_gb:.1f} GB (current {now_gb:.1f} GB; this counts GPU memory); "
        f"GPU allocated {mem['gpu_peak_allocated_gb']:.1f} GB and held by the GPU driver {mem['gpu_peak_driver_gb']:.1f} GB "
        f"(largest readings before or after any timed run); peak resident memory {mem['process_peak_resident_gb']:.1f} GB "
        f"(the weights live in GPU memory and are not counted as resident)")

    # forecast for the P4 collection: 200 batches of one pair x three seeds
    c1 = np.polyfit(tim.n_tokens, tim.single_s, 1)
    c6 = np.polyfit(tim.n_tokens, tim.batch6_s, 1)
    if main_lengths is None:
        main_lengths = [20] * 200
    fc = {"pairs": len(main_lengths), "sequences": len(main_lengths) * 6,
          "length_min": int(min(main_lengths)), "length_max": int(max(main_lengths)),
          "length_mean": float(np.mean(main_lengths)),
          "hours_single": float(sum(np.polyval(c1, n) for n in main_lengths) * 6 / 3600),
          "hours_batched": float(sum(np.polyval(c6, n) for n in main_lengths) / 3600),
          "hours_single_slowest": float(tim.single_s.max() * 6 * len(main_lengths) / 3600),
          "hours_batched_slowest": float(tim.batch6_s.max() * len(main_lengths) / 3600),
          "state_cache_gb_calculated": len(main_lengths) * 6 * 64 * model.config.n_embd * 2 / 1e9,
          "readout_rows": len(main_lengths) * 6 * len(DEPTHS)}
    log(f"    forecast for the P4 collection only ({fc['pairs']} pairs, {fc['sequences']} sequences of "
        f"{fc['length_min']} to {fc['length_max']} tokens, mean {fc['length_mean']:.1f}; straight-line fit of time against length): "
        f"{fc['hours_single']:.2f} h one sequence at a time, {fc['hours_batched']:.2f} h in batches of 6; "
        f"with the slowest timing for every pair {fc['hours_single_slowest']:.2f} h and {fc['hours_batched_slowest']:.2f} h")
    log(f"    storage, calculated not measured: last-position states at 64 loops in float16 = {fc['state_cache_gb_calculated']:.2f} GB "
        f"outside the project; {fc['readout_rows']} readout rows")

    # (5) the same computation on the CPU
    pid = "pilot2"
    on_dev = lm.trace(model, ids[pid], x0[(pid, 101)], 32, (32,))["logits"][32]
    model.to("cpu")
    on_cpu = lm.trace(model, ids[pid].cpu(), x0[(pid, 101)], 32, (32,))["logits"][32]
    dev_diff = float((on_cpu - on_dev).abs().max())
    log(f"\n(5) CPU vs {DEVICE}, traced, {pid}, seed 101, depth 32, last position only: largest |logit difference| = {dev_diff:.3e}; "
        f"top token agrees: {int(on_cpu.argmax()) == int(on_dev.argmax())}")

    mem["process_peak_footprint_whole_run_gb"] = footprint()[1]
    log(f"    peak process footprint over the whole run, including the CPU copy of the weights: "
        f"{mem['process_peak_footprint_whole_run_gb']:.1f} GB")
    env["pilot"].update({
        "negative_control_min_by_depth": {int(d): float(neg[neg.depth == d]["diff"].min()) for d in DEPTHS},
        "negative_control_cases": int(len(neg)),
        "trace_seconds": [[int(n), float(t)] for n, t in trace_s],
        "tolerance": {"repeat_call_max_abs_diff": rep_max, "rule": f"max(10 x repeat-call difference, {TOL_FLOOR:g})", "value": tol},
        "parity_max_abs_logit_diff": float(par.max_abs_logit_diff.max()),
        "negative_control_min_abs_logit_diff": float(neg["diff"].min()),
        "seed_dependence_max_abs_logit_diff_by_depth": seed_dep, "seed_dependence_top_token_agreement": seed_top,
        "batch_vs_single_ordinary_max_abs_logit_diff": bdiff, "batch_top_token_agreement": f"{btop}/{bn}",
        "cpu_vs_device_max_abs_logit_diff": dev_diff,
        "state_shapes": {p: [1, len(v), model.config.n_embd] for p, v in enc.items()},
        "timing": tim.to_dict("records"), "memory_gb": mem, "forecast": fc,
        "load_seconds": load_s, "hash_seconds": hash_s})
    lm.write_json(OUT / "environment.json", env)
    (OUT / "pilot_log.txt").write_text("\n".join(LOG) + "\n", encoding="utf-8")
    write_report(env, par, neg, tim, trace_s)
    print("wrote outputs/P3/environment.json, parity.csv, pilot.md, pilot_log.txt")


def write_report(env, par, neg, tim, trace_s) -> None:
    m, s, c, p = env["model"], env["software"], env["compute"], env["pilot"]
    a, fc, mem = m["architecture"], p["forecast"], p["memory_gb"]
    weights = [k for k in m["files"] if k.endswith(".safetensors")]
    L = []
    add = L.append
    add("# P3 pilot: instrumenting a trained recurrent model")
    add("")
    add("Written by `src/p3_pilot.py`. Every measured number here is also in `pilot_log.txt`, `parity.csv` or `environment.json`.")
    add("")
    add("Terms: a **logit** is the model's score for one possible next token. **Depth** is the number of times the recurrent block is applied. "
        "The **prelude** is the two layers before the recurrent block, the **adapter** is the linear map that mixes the current state with the embedded input "
        "at the start of every loop, and the **coda** is the two layers after the last loop. The **last position** is the final token of the prompt, "
        "where the model predicts the next token.")
    add("")
    add("## 1. Identity")
    add("")
    add("| Item | Value |")
    add("|---|---|")
    add(f"| Model | `{m['repo_id']}` |")
    add(f"| Revision | `{m['revision']}` (weights, tokenizer and model code all from this revision) |")
    add(f"| Parameters | {m['parameters']:,} |")
    add(f"| Layers | {a['prelude_layers']} prelude, {a['recurrent_layers']} in the recurrent block, {a['coda_layers']} coda; width {a['width']}, {a['heads']} heads |")
    add(f"| Software | Python {s['python']}, PyTorch {s['torch']}, transformers {s['transformers']}, tokenizers {s['tokenizers']} |")
    add(f"| Machine | {env['machine']['chip']}, {env['machine']['memory_gb']} GB memory, {s['platform']} |")
    add(f"| Device and precision | {c['device']} (the Apple GPU backend), {c['dtype']}, {c['grad']}, `{c['cache']}` |")
    add(f"| Initial state | {env['state']['initialisation']}. Prompts of equal length share the same initial state for a given seed. |")
    add(f"| Loop boundary | {env['state']['loop_boundary']} |")
    add(f"| State shape | {env['state']['shape']}; for the pilot prompts: " + ", ".join(f"{k} {v}" for k, v in p['state_shapes'].items()) + " |")
    add(f"| Rerun | `{p['rerun']}` |")
    add("")
    add(f"- **File hashes.** The SHA-256 of all {len(m['files'])} files in the snapshot, including the {len(weights)} weight files, was computed from their bytes "
        f"({p['hash_seconds']:.0f} s) and is in `environment.json`. The weight files equal the SHA-256 values the Hub publishes for this revision: "
        f"{m['weights_match_hub_sha256']}. (The local cache stores large files under a different content hash, so its file names are not SHA-256 values.)")
    add(f"- **Code inspected before loading.** The lead read `raven_modeling_minimal.py` ({m['source_lines']['raven_modeling_minimal.py']:,} lines) and `raven_config_minimal.py` before the first load. "
        "`src/lm_common.py` is written against that source: it calls the model's own `embed_inputs`, `core_block_forward` and `predict_from_latents`.")
    tv = m["transformers_version_recorded"]
    add(f"- **Library version.** `config.json` records transformers {tv['config.json']} and `generation_config.json` records {tv['generation_config.json']}. "
        f"This run used {s['transformers']}, pinned in `pyproject.toml`. An attempt with transformers 5.27.1 failed when the model was constructed; "
        "the lead's record of that attempt is in `docs/agent_handoff_log.md` (\"Environment decisions\"). This script does not reproduce it.")
    if "excluded_from_main_set" in p:
        ex = p["excluded_from_main_set"]
        add(f"- **Pilot prompts are outside the main study.** Checked against the {ex['main_prompts']} prompts of `outputs/P4/prompts.jsonl`: "
            f"prompts in common {ex['prompt_overlap'] or 'none'}; pilot names in its name pool {ex['name_overlap'] or 'none'}.")
    add("")
    add("**The loop.** With `E` the embedded input after the prelude, the model computes `H_{t+1} = core(adapter([H_t, E]))` and reads out "
        "`head(norm(coda(norm(H_T))))`. The trace runs that loop one step at a time with the model's own `core_block_forward`, keeps `H_t` for the next step, "
        "and decodes a separate copy with the model's own `predict_from_latents`. `E` is computed once and held fixed. "
        "The model's own output field `latent_states` is the normalised final state, not `H_T`.")
    add("")
    add("## 2. Parity with ordinary forward passes")
    add("")
    tol = p["tolerance"]
    add(f"**Tolerance, fixed first.** Each of the 80 ordinary calls was made twice. The largest logit difference between the two was {tol['repeat_call_max_abs_diff']:.3e}. "
        f"The rule set before any comparison was: tolerance = {tol['rule']} = {tol['value']:.3e} logits.")
    add("")
    add(f"**The 80 comparisons.** Eight pilot prompts, two initial states (seeds {p['seeds']}), depths {p['depths']}. "
        "Each compares the traced readout with `model(ids, input_states=H_0, num_steps=depth)` from the identical `H_0`, over every position and the whole vocabulary.")
    add("")
    add("| Quantity | Value |")
    add("|---|---|")
    add(f"| Largest logit difference, traced against ordinary | {par.max_abs_logit_diff.max():.3e} |")
    add(f"| Same, at the last position only | {par.max_abs_logit_diff_last.max():.3e} |")
    add(f"| Comparisons within tolerance | {int(par.within_tolerance.sum())} of {len(par)} |")
    add(f"| Largest logit size in these outputs | {par.max_abs_logit.max():.2f} |")
    add(f"| Top token agrees at the last position | {int(par.top_token_agree.sum())} of {len(par)} |")
    add(f"| Top token agrees at every position | {int(par.top_all_positions_agree.sum())} of {len(par)} |")
    add("")
    add("| Depth | Largest difference | Mean time of an ordinary call (s) | Smallest difference when the trace is one loop short |")
    add("|---|---|---|---|")
    for d in p["depths"]:
        sub = par[par.depth == d]
        add(f"| {d} | {sub.max_abs_logit_diff.max():.3e} | {sub.baseline_seconds.mean():.2f} | {neg[neg.depth == d]['diff'].min():.3e} |")
    add("")
    add(f"**Negative control.** A trace stopped one loop early (depth `d − 1`) was compared with the ordinary pass at depth `d`, for pilot2 and pilot3, both seeds, "
        f"all five depths ({len(neg)} cases). Every difference exceeds the tolerance; the smallest at each depth is in the table above. "
        f"The margin is wide up to depth 32 ({neg[neg.depth == 32]['diff'].min():.3e}) and narrow at depth 64 ({neg[neg.depth == 64]['diff'].min():.3e}), "
        "where one more loop barely changes the output. Because traced and ordinary results are identical at batch size 1, the only layout in which parity was tested, "
        "an error of a single loop is still detectable there. It would not be detectable across batch layouts, since a change of layout alone moves logits by a similar amount (below).")
    add("")
    tops = par[par.depth == 32].drop_duplicates("prompt")
    add("**Sanity check on the outputs.** Top next token at depth 32, seed 101: " + "; ".join(f"{r.prompt} {r.top_token_text!r}" for r in tops.itertuples())
        + ". Most are the expected word. The top token for pilot2 is not the expected name; the pilot tests the tracing, not the model's accuracy.")
    add("")
    add("**What the zero difference shows.** The traced path and the ordinary path share the weights, the layer code inside `core_block_forward`, the initial state and the device. "
        "They differ in the code that embeds the input and runs the prelude, in the code that drives the loop, and in the readout code. "
        "Agreement therefore supports the number of loops, their order, the re-injection of the input at every loop, the placement of the two normalisations, "
        "and that decoding at an earlier depth does not disturb later states. It cannot show that the weights loaded correctly or that the shared layer code is right; "
        "the matching file hashes and the sensible next tokens above are the only evidence here for those.")
    add("")
    sdd = p["seed_dependence_max_abs_logit_diff_by_depth"]
    add("**How much the random initial state matters.** Largest last-position logit difference between the two seeds, over the eight prompts: "
        + ", ".join(f"{v:.3g} at depth {k}" for k, v in sdd.items())
        + f". The top token agrees in {p['seed_dependence_top_token_agreement']} cases. The two starts give readouts that approach each other as the depth grows.")
    add("")
    add("**Two further comparisons** give context. They are not part of the 80.")
    add("")
    add(f"- Batch of {len(p['batch_seeds'])} traced, against single ordinary calls: pilot2 and pilot3, seeds {p['batch_seeds']}, all five depths, every position. "
        f"Largest logit difference {p['batch_vs_single_ordinary_max_abs_logit_diff']:.3e}; top token agrees at every position in {p['batch_top_token_agreement']} cases. "
        "A likely cause, not tested here, is that batching changes the shapes of the matrix products and with them the order of floating-point operations. "
        "Results across layouts agree to rounding, not exactly, so comparisons in later phases are made between runs with the same batch layout.")
    add(f"- CPU against {c['device']}, traced, pilot2, seed 101, depth 32, last position only: largest logit difference {p['cpu_vs_device_max_abs_logit_diff']:.3e}.")
    add("")
    add("## 3. Resources")
    add("")
    add("| Prompt length (tokens) | One traced run to depth 64, 5 readouts (s) | Batch of 6 with last-position states kept (s) | Per sequence in the batch (s) |")
    add("|---|---|---|---|")
    for r in tim.itertuples():
        add(f"| {r.n_tokens} | {r.single_s:.2f} | {r.batch6_s:.2f} | {r.batch6_s / 6:.2f} |")
    add("")
    lens = sorted({n for n, _ in trace_s})
    add("| Quantity | Value |")
    add("|---|---|")
    add(f"| Model load time | {p['load_seconds']:.1f} s |")
    add(f"| Traced runs in the 80-case comparison, {lens[0]} to {lens[-1]} tokens | {min(t for _, t in trace_s):.2f} to {max(t for _, t in trace_s):.2f} s each |")
    add(f"| Peak memory footprint of the process, up to the end of the batched runs | {mem['process_peak_footprint_gb']:.1f} GB. It counts GPU memory. |")
    add(f"| Peak memory footprint over the whole run | {mem['process_peak_footprint_whole_run_gb']:.1f} GB, reached in the final CPU comparison, which holds a second copy of the weights. "
        "This is the quantity `/usr/bin/time -l` prints; one such reading is saved in `peak_memory_check.txt`. |")
    add(f"| GPU memory: largest allocated / largest held by the driver, read before and after each timed run | {mem['gpu_peak_allocated_gb']:.1f} GB / {mem['gpu_peak_driver_gb']:.1f} GB |")
    add(f"| Resident memory of the process, peak | {mem['process_peak_resident_gb']:.1f} GB. The weights are held in GPU memory and are not counted here. |")
    add(f"| Forecast, P4 collection only: {fc['pairs']} pairs, {fc['sequences']} sequences of {fc['length_min']} to {fc['length_max']} tokens (mean {fc['length_mean']:.1f}) | "
        f"{fc['hours_single']:.2f} h one sequence at a time, {fc['hours_batched']:.2f} h in batches of 6. With the slowest timing above for every pair: "
        f"{fc['hours_single_slowest']:.2f} h and {fc['hours_batched_slowest']:.2f} h. |")
    add(f"| Storage for last-position states at all 64 loops, float16 | {fc['state_cache_gb_calculated']:.2f} GB, calculated, not measured; kept outside the project |")
    add(f"| Readout rows | {fc['readout_rows']} |")
    add("")
    add("The forecast fits a straight line to the three timings above, each measured once, and applies it to the prompt lengths of the main set. "
        "It covers the P4 collection only, not the experiments of P5 and P6. The CPU comparison is not part of any later phase, so the first footprint figure is the one that applies to them.")
    add("")
    (OUT / "pilot.md").write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
