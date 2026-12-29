"""Freeze every choice made on training and development data, then open the test split.

Collects the selection records of experiments A and D and of the P6 edit (with the hash
of the saved edit gradient), and the SHA-256 of every script and input file that the
held-out evaluation uses.  The fixed settings of experiments B and C and of the P6
analyses are constants inside those hashed scripts.  Writes outputs/P5/selection.json once
and refuses to overwrite it.  From then on src/p5/data.py lets scripts load test rows,
and logs any hashed file that has changed since the freeze.

Run from the project root:  ./run.sh python src/p5/freeze.py
"""
from __future__ import annotations

import datetime
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from p5 import data  # noqa: E402

ROOT = data.ROOT
SCRIPTS = ["src/lm_common.py", "src/lm_extra.py", "src/p5/data.py", "src/p5/freeze.py", "src/p5/linops.py", "src/p5/exp_c_calibrate.py",
           "src/p5/exp_a_forecast.py", "src/p5/exp_b_perturb.py", "src/p5/exp_c_jacobian.py",
           "src/p5/exp_d_patch.py", "src/p5/summarize.py", "src/p6/geometry.py", "src/p6/topology.py",
           "src/p6/edit.py", "src/p6/report.py", "src/p6/positions.py"]
INPUTS = ["outputs/P4/protocol.md", "outputs/P4/prompts.jsonl", "outputs/P4/readouts.csv", "outputs/P4/loops.csv",
          "outputs/P4/features.csv", "outputs/P4/controls.jsonl", "outputs/P4/controls_dev.jsonl",
          "outputs/P4/state_manifest.csv", "outputs/P4/collection.json", "pyproject.toml", "uv.lock"]
RECORDS = {"experiment_a": "outputs/P5/a_selection.json", "experiment_d": "outputs/P5/d_selection.json",
           "edit": "outputs/P6/edit_selection.json", "edit_gradient": "outputs/P6/edit_gradient.json"}


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    if data.SELECTION.exists():
        raise SystemExit("outputs/P5/selection.json already exists; the selection is frozen and is not rewritten.")
    missing = [p for p in SCRIPTS + INPUTS + list(RECORDS.values()) if not (ROOT / p).is_file()]
    if missing:
        raise SystemExit("cannot freeze, missing: " + ", ".join(missing))
    blob = {"frozen_at": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
            "statement": "All choices below were made with training and development rows only. "
                         "No analysis script had loaded a test row before this file was written. "
                         "(The collection script and tools/progress.py read all rows for structure checks and print no outcome.)",
            "hashes": {p: sha(ROOT / p) for p in SCRIPTS + INPUTS}}
    for key, rel in RECORDS.items():
        blob[key] = json.loads((ROOT / rel).read_text(encoding="utf-8"))
        blob["hashes"][rel] = sha(ROOT / rel)
    # the records must come from full runs and must agree with one another
    pr = data.prompts()
    n_dev_pairs, n_train = pr[pr.split == "dev"].pair.nunique(), int((pr.split == "train").sum())
    a, d, e, g = (blob[k] for k in ("experiment_a", "experiment_d", "edit", "edit_gradient"))
    problems = []
    if a["rows"] != {"train": 3 * n_train, "dev": 3 * int((pr.split == "dev").sum())}:
        problems.append(f"experiment A selection rows {a['rows']}")
    if d.get("pairs") != n_dev_pairs or "site_found" not in d:
        problems.append(f"experiment D selection covers {d.get('pairs')} of {n_dev_pairs} development pairs or lacks its interval")
    if g.get("training_prompts") != n_train:
        problems.append(f"edit gradient uses {g.get('training_prompts')} of {n_train} training prompts")
    if not (d["candidate"] == g["subspace"] == e["subspace"]):
        problems.append(f"subspaces differ: D {d['candidate']}, gradient {g['subspace']}, edit {e['subspace']}")
    if e.get("dev_rows") != 3 * int((pr.split == "dev").sum()):
        problems.append(f"edit size selected on {e.get('dev_rows')} development rows")
    # the edit size must have been chosen with the gradient that is on disk now
    npz = Path(g["saved"]).expanduser()
    if not npz.is_file() or sha(npz) != g["saved_sha256"]:
        problems.append("the saved edit gradient is missing or does not match its record")
    if e.get("gradient_sha256", g["saved_sha256"]) != g["saved_sha256"]:
        problems.append("the edit size was chosen with a different gradient")
    if (ROOT / RECORDS["edit"]).stat().st_mtime < (ROOT / RECORDS["edit_gradient"]).stat().st_mtime:
        problems.append("the edit size record is older than the gradient record")
    if problems:
        raise SystemExit("cannot freeze: " + "; ".join(problems))
    data.SELECTION.parent.mkdir(parents=True, exist_ok=True)
    data.SELECTION.write_text(json.dumps(blob, indent=2) + "\n", encoding="utf-8")
    print(f"frozen at {blob['frozen_at']}: {len(blob['hashes'])} files hashed; the test split is now open")


if __name__ == "__main__":
    main()
