"""Check the downloaded model files against the SHA-256 values recorded in outputs/P3/environment.json.

Run from the project copy:   python src/replication/verify_weights.py
Prints one line per file and ends with HASHES OK or stops with an error.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import lm_common as lm  # noqa: E402


def main() -> None:
    want = json.loads((lm.ROOT / "outputs" / "P3" / "environment.json").read_text(encoding="utf-8"))["model"]["files"]
    snap = lm.snapshot_dir()
    bad = []
    for name, rec in sorted(want.items()):
        path = (snap / name).resolve()
        got = lm.sha256(path) if path.is_file() else "missing"
        ok = got == rec["sha256"]
        print(f"{'ok ' if ok else 'BAD'} {name}  {got[:16]}", flush=True)
        if not ok:
            bad.append(name)
    if bad:
        raise SystemExit("hash mismatch or missing file: " + ", ".join(bad))
    print(f"HASHES OK: {len(want)} files match the values recorded on the first machine")


if __name__ == "__main__":
    main()
