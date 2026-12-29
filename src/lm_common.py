"""Shared code for the Huginn experiments (phases P3 to P6).

The model is tomg-group-umd/huginn-0125 at a pinned revision, loaded from the local
Hugging Face cache with no network access. Its forward pass is

    E     = prelude(embedding(tokens))                 fixed input, computed once
    H_0   = random initial state                        truncated normal, see init_state
    H_t+1 = core(adapter([H_t, E]))                     one loop of the recurrent block
    logits = head(norm(coda(norm(H_T))))                readout after T loops

A "loop state" here is H_t, the tensor that the recurrent block hands to the next loop:
the output of the last of its four layers, before the final normalisation that only the
readout applies.  trace() below runs that loop one step at a time and decodes a copy of
H_t at chosen depths, leaving the state that continues the loop untouched.
"""
from __future__ import annotations

import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import hashlib
import json
import platform
import warnings
from pathlib import Path

import torch

REPO_ID = "tomg-group-umd/huginn-0125"
REVISION = "bb6621b65e90b6a4b9b29ef88dc83866d450470c"
ROOT = Path(__file__).resolve().parents[1]
CACHE = Path(os.environ.get("RECURRENT_CACHE", Path.home() / ".cache" / "recurrent-dynamics"))


def snapshot_dir() -> Path:
    hub = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub"
    return hub / ("models--" + REPO_ID.replace("/", "--")) / "snapshots" / REVISION


def rel(path: Path) -> str:
    """Project-relative path for records."""
    return str(Path(path).resolve().relative_to(ROOT))


def load(device: str = "mps", dtype: torch.dtype = torch.float32):
    """Model in eval mode on DEVICE, and its tokenizer."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    snap = snapshot_dir()
    if not (snap / "config.json").is_file():
        raise FileNotFoundError(f"model snapshot {REVISION} is not in the Hugging Face cache")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        tok = AutoTokenizer.from_pretrained(snap, local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(
            snap, trust_remote_code=True, torch_dtype=dtype, local_files_only=True)
    model.eval().to(device)
    for p in model.parameters():
        p.requires_grad_(False)
    return model, tok


def encode(tok, text: str) -> list[int]:
    """Token ids with the begin-of-text token in front, as the model card does."""
    return tok.encode(text, add_special_tokens=True)


def init_state(model, seed: int, n_tokens: int, batch: int = 1) -> torch.Tensor:
    """Initial state H_0 for one sequence, drawn as the model's own initialize_state draws it
    (truncated normal with the model's standard deviation, cut at three deviations, times the
    embedding scale), but from a seeded CPU generator so that it is the same tensor on every
    device and in every run.  The same (seed, n_tokens) always gives the same tensor."""
    cfg = model.config
    std = float(cfg.init_values["std"])
    g = torch.Generator(device="cpu").manual_seed(int(seed))
    x = torch.empty((1, n_tokens, cfg.n_embd), dtype=torch.float32)
    torch.nn.init.trunc_normal_(x, mean=0.0, std=std, a=-3 * std, b=3 * std, generator=g)
    x = x * float(model.emb_scale)
    return x.expand(batch, -1, -1).clone()


def embed(model, ids: torch.Tensor) -> torch.Tensor:
    """E(X): embedding, scaling and the two prelude layers.  Fixed for the whole loop."""
    # With a padding token present the model's embed_inputs would build an attention mask
    # that its ordinary forward never uses, so the two paths would differ.
    assert not bool((ids == model.config.pad_token_id).any()), "padding tokens are not supported here"
    e, _ = model.embed_inputs(ids)
    return e


def loop_step(model, e: torch.Tensor, x: torch.Tensor, t: int) -> torch.Tensor:
    """H_{t+1} from H_t: the adapter and the four recurrent layers, as the model's own
    core_block_forward does it.  T is the index of the loop being applied (0 for the first)."""
    freqs = model.freqs_cis[:, : e.shape[1]]
    block_idx = torch.tensor(model.config.n_layers_in_prelude - 1, dtype=torch.long)
    out, _ = model.core_block_forward(x, e, freqs, None, None, block_idx, t)
    return out


def decode(model, x: torch.Tensor) -> torch.Tensor:
    """Logits from a loop state: the model's own final normalisation, coda and head."""
    return model.predict_from_latents(x).logits


def rel_change(new: torch.Tensor, old: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """|new - old|_F / max(|old|_F, eps) per sequence, over every position and channel."""
    num = (new - old).float().flatten(1).norm(dim=1)
    den = old.float().flatten(1).norm(dim=1).clamp_min(eps)
    return num / den


@torch.inference_mode()
def trace(model, ids: torch.Tensor, x0: torch.Tensor, max_depth: int, read_depths=(),
          keep_states: bool = False, hook=None, all_positions: bool = False) -> dict:
    """Run the loop from x0 for MAX_DEPTH steps.

    Returns per-step relative changes over the full prefix and over the last position,
    the last-position logits at READ_DEPTHS (every position if ALL_POSITIONS), and
    optionally the last-position states.
    HOOK(t, x) may return a replacement for the state after loop t (t = 1 ... max_depth);
    it is how the perturbation and patching experiments intervene.
    """
    e = embed(model, ids)
    x = x0.to(device=e.device, dtype=e.dtype)
    out = {"step_full": [], "step_last": [], "logits": {}, "states": [] if keep_states else None}
    for t in range(1, max_depth + 1):
        new = loop_step(model, e, x, t - 1)
        out["step_full"].append(rel_change(new, x).cpu())
        out["step_last"].append(rel_change(new[:, -1:], x[:, -1:]).cpu())
        if hook is not None:
            repl = hook(t, new)
            if repl is not None:
                new = repl
        x = new
        if keep_states:
            out["states"].append(x[:, -1].float().cpu())
        if t in read_depths:
            lg = decode(model, x)
            out["logits"][t] = (lg if all_positions else lg[:, -1]).float().cpu()
    out["final_state"] = x
    out["step_full"] = torch.stack(out["step_full"], dim=1)      # (batch, max_depth)
    out["step_last"] = torch.stack(out["step_last"], dim=1)
    if keep_states:
        out["states"] = torch.stack(out["states"], dim=1)       # (batch, max_depth, width)
    return out


@torch.inference_mode()
def baseline_logits(model, ids: torch.Tensor, x0: torch.Tensor, depth: int) -> torch.Tensor:
    """The model's ordinary forward pass with the given initial state and depth."""
    x0 = x0.to(device=ids.device, dtype=model.transformer.wte.weight.dtype)
    return model(ids, input_states=x0, num_steps=int(depth), use_cache=False).logits.float().cpu()


def readout(logits_last: torch.Tensor, target: int, other: int) -> dict:
    """Scalar readouts from the last-position logits of one sequence."""
    lg = logits_last.double()
    logp = torch.log_softmax(lg, dim=-1)
    p = logp.exp()
    return {
        "logit_target": float(lg[target]),
        "logit_other": float(lg[other]),
        "nll": float(-logp[target]),
        "entropy": float(-(p * logp).sum()),
        "top_token": int(lg.argmax()),
    }


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def environment(model, device: str, verify_hashes: bool = True) -> dict:
    """Immutable details of the model and the software, for outputs/P3/environment.json.
    With VERIFY_HASHES every file, including the weight files, is hashed from its bytes."""
    import numpy
    import safetensors
    import tokenizers
    import transformers

    snap = snapshot_dir()
    files = {}
    for f in sorted(snap.iterdir()):
        real = f.resolve()
        # The cache stores large files under a content hash of its own (not their SHA-256),
        # so the SHA-256 is always computed from the bytes unless VERIFY_HASHES is off.
        files[f.name] = {"bytes": real.stat().st_size,
                         "sha256": sha256(real) if verify_hashes else None,
                         "cache_blob_name": real.name}
    p = next(model.parameters())
    cfg = model.config
    return {
        "model": {"repo_id": REPO_ID, "revision": REVISION, "files": files,
                  "parameters": sum(q.numel() for q in model.parameters()),
                  "architecture": {"width": cfg.n_embd, "heads": cfg.n_heads,
                                   "prelude_layers": cfg.n_layers_in_prelude,
                                   "recurrent_layers": cfg.n_layers_in_recurrent_block,
                                   "coda_layers": cfg.n_layers_in_coda,
                                   "vocab": cfg.vocab_size, "injection": cfg.injection_type,
                                   "trained_mean_recurrence": cfg.mean_recurrence}},
        "state": {"initialisation": "truncated normal, std = init_values['std'] = %.12g, cut at 3 std, "
                                    "times embedding scale %.12g; seeded CPU generator, float32"
                                    % (cfg.init_values["std"], model.emb_scale),
                  "loop_boundary": "output of the fourth recurrent layer, after its last normalisation; the readout "
                                   "then applies the final normalisation, the coda, the same normalisation again and the head",
                  "shape": "(batch, tokens, %d)" % cfg.n_embd,
                  "test_time_noise": cfg.test_time_noise},
        "software": {"python": platform.python_version(), "torch": torch.__version__,
                     "transformers": transformers.__version__, "tokenizers": tokenizers.__version__,
                     "safetensors": safetensors.__version__, "numpy": numpy.__version__,
                     "platform": platform.platform(), "machine": platform.machine()},
        "compute": {"device": device, "dtype": str(p.dtype).replace("torch.", ""),
                    "torch_threads": torch.get_num_threads(), "cache": "use_cache=False",
                    "grad": "inference mode"},
    }


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)
