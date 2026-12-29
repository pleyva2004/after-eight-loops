"""Five-minute trial before anything long: load the model, run one loop, print what matters.

Run from the project copy:   python src/replication/smoke.py [float32|float64]
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import lm_common as lm  # noqa: E402
from replicate import check_linearity, make_double  # noqa: E402


def main() -> None:
    name = sys.argv[1] if len(sys.argv) > 1 else "float32"
    dtype = torch.float64 if name == "float64" else torch.float32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    t0 = time.time()
    model, tok = lm.load("cuda", dtype)
    if name == "float64":
        make_double(model)
    print(f"loaded in {time.time() - t0:.0f} s; parameters {sum(p.numel() for p in model.parameters()):,}; dtype {next(model.parameters()).dtype}", flush=True)
    ids = torch.tensor([lm.encode(tok, "The capital of France is")], device="cuda")
    with torch.inference_mode():
        e = lm.embed(model, ids)
        x = lm.init_state(model, 11, ids.shape[1]).to(device=e.device, dtype=e.dtype)
        t1 = time.time()
        for t in range(8):
            x = lm.loop_step(model, e, x, t)
        torch.cuda.synchronize()
        loop_s = (time.time() - t1) / 8
        logits = lm.decode(model, x)[0, -1].float()
    top = tok.decode([int(logits.argmax())])
    print(f"state dtype {x.dtype}; finite {bool(torch.isfinite(x).all())}; seconds per loop {loop_s:.3f}; top token after 8 loops: {top!r}")
    print("linearity check:", check_linearity(model, tok, "cuda"))
    print(f"GPU {torch.cuda.get_device_name()}; total {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB; peak allocated {torch.cuda.max_memory_allocated() / 1e9:.2f} GB; "
          f"torch {torch.__version__}; TF32 matmul {torch.backends.cuda.matmul.allow_tf32}")
    print("SMOKE OK", name)


if __name__ == "__main__":
    main()
