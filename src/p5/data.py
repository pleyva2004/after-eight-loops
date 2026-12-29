"""Guarded access to the P4 tables.

Outcome rows and saved states of the held-out TEST families, and the held-out control
sentences, can be loaded only after the selection record
outputs/P5/selection.json exists.  That file is written once, by src/p5/freeze.py, after
every choice for experiments A-D and the P6 edit has been made on training and
development data, and it stores the hashes of the evaluation scripts.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
P4 = ROOT / "outputs" / "P4"
SELECTION = ROOT / "outputs" / "P5" / "selection.json"
OPEN = ("train", "dev")
SEEDS = (11, 23, 47)
DEPTHS = (4, 8, 16, 32, 64)


_checked = False


def check(splits) -> tuple:
    """Refuse the test split before the freeze.  After it, record any frozen file that has changed:
    results from a changed script are exploratory and are listed in outputs/P5/changes_after_freeze.txt."""
    global _checked
    splits = tuple(splits)
    assert set(splits) <= {"train", "dev", "test"}, splits
    if "test" in splits:
        if not SELECTION.is_file():
            raise SystemExit("The test split is sealed until outputs/P5/selection.json exists (see src/p5/freeze.py).")
        if not _checked:
            _checked = True
            import datetime
            import hashlib
            import sys
            frozen = json.loads(SELECTION.read_text(encoding="utf-8"))["hashes"]
            changed = [f for f, h in frozen.items()
                       if not (ROOT / f).is_file() or hashlib.sha256((ROOT / f).read_bytes()).hexdigest() != h]
            if changed:
                stamp = datetime.datetime.now().astimezone().isoformat(timespec="seconds")
                with (SELECTION.parent / "changes_after_freeze.txt").open("a", encoding="utf-8") as f:
                    f.write(f"{stamp}\t{' '.join(sys.argv)}\tchanged since the freeze: {', '.join(changed)}\n")
                print("WARNING: changed since the freeze (logged): " + ", ".join(changed), flush=True)
    return splits


def prompts() -> pd.DataFrame:
    """The 400 prompt records (texts, labels, splits) of all splits.  They hold no model output,
    so they are not guarded."""
    rows = [json.loads(x) for x in (P4 / "prompts.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    return pd.DataFrame(rows)


def controls(dev: bool = False) -> list[dict]:
    """The 100 control sentences: the selection set (DEV) or the held-out set (after the freeze only)."""
    if not dev:
        check(("test",))
    name = "controls_dev.jsonl" if dev else "controls.jsonl"
    return [json.loads(x) for x in (P4 / name).read_text(encoding="utf-8").splitlines() if x.strip()]


def readouts(splits=OPEN) -> pd.DataFrame:
    df = pd.read_csv(P4 / "readouts.csv")
    return df[df.split.isin(check(splits))].reset_index(drop=True)


def features(splits=OPEN) -> pd.DataFrame:
    df = pd.read_csv(P4 / "features.csv")
    return df[df.split.isin(check(splits))].reset_index(drop=True)


def loops(splits=OPEN) -> pd.DataFrame:
    """Readouts after every loop (t = 1 ... 64), with family, pair and split attached."""
    meta = prompts()[["prompt", "pair", "family", "split"]]
    df = pd.read_csv(P4 / "loops.csv").merge(meta, on="prompt", how="left")
    return df[df.split.isin(check(splits))].reset_index(drop=True)


def states(pairs, splits=OPEN) -> dict:
    """Last-position states, {(prompt, seed): array (64, width)}, for the given pair IDs."""
    info = json.loads((P4 / "collection.json").read_text(encoding="utf-8"))
    folder = Path(info["state_cache"]).expanduser()
    allowed = set(prompts().query("split in @splits").pair) if check(splits) else set()
    man = pd.read_csv(P4 / "state_manifest.csv").set_index("pair")
    out = {}
    for p in pairs:
        if p not in allowed:
            raise SystemExit(f"pair {p} is outside the requested splits {splits}")
        arr = np.load(folder / man.loc[p, "file"])
        keys = man.loc[p, "rows"].split(";")
        assert arr.shape[0] == len(keys), f"state file of {p} does not match its manifest row"
        for i, key in enumerate(keys):
            q, s = key.split(":")
            out[(q, int(s))] = arr[i]
    return out
