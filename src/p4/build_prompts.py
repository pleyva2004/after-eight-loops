"""Build the P4 IOI prompt set deterministically and validate it against the tokenizer.

Run from the project root:  ./run.sh python src/p4/build_prompts.py
Writes outputs/P4/prompts.jsonl, validation.txt, sample_for_review.md, all_pairs.md and name_tokens.jsonl.
Set HUGINN_TOKENIZER to override the tokenizer.json location.
"""
import json
import os
import random
import re
from collections import Counter
from pathlib import Path

from tokenizers import Tokenizer

from families import FAMILIES, MAX_PAIRS_PER_NAME, assign_names

SPLIT_SEED = 227
SPLIT_SIZES = {"train": 20, "dev": 8, "test": 12}
DEFAULT_TOKENIZER = (
    "~/.cache/huggingface/hub/models--tomg-group-umd--huginn-0125/snapshots/"
    "bb6621b65e90b6a4b9b29ef88dc83866d450470c/tokenizer.json"
)
OUT = Path(__file__).resolve().parents[2] / "outputs" / "P4"

tok = Tokenizer.from_file(os.path.expanduser(os.environ.get("HUGINN_TOKENIZER", DEFAULT_TOKENIZER)))


def ids(text: str) -> list:
    return tok.encode(text, add_special_tokens=False).ids


def split_of_family() -> dict:
    order = list(range(len(FAMILIES)))
    random.Random(SPLIT_SEED).shuffle(order)
    labels = [s for s, n in SPLIT_SIZES.items() for _ in range(n)]
    return {f: s for f, s in zip(order, labels, strict=True)}


def build() -> list:
    names, splits = assign_names(), split_of_family()
    rows = []
    for f, family in enumerate(FAMILIES):
        for k, filler in enumerate(family["fillers"]):
            a, b = names[(f, k)]
            for position, s, target in (("first", a, b), ("second", b, a)):
                text = family["template"].format(A=a, B=b, S=s, **filler)
                rows.append({
                    "prompt": f"Q{len(rows) + 1:04d}",
                    "pair": f"P{f * 5 + k + 1:03d}",
                    "family": f"F{f + 1:02d}",
                    "split": splits[f],
                    "text": text,
                    "target": " " + target,
                    "other": " " + s,
                    "target_token_id": None,
                    "other_token_id": None,
                    "n_tokens": len(ids(text)),
                    "repeated_position": position,
                    "template": family["template"],
                })
    return rows


def name_token_failures(row: dict) -> list:
    """Every name occurrence inside the prompt must be exactly one token."""
    enc = tok.encode(row["text"], add_special_tokens=False)
    problems = []
    for name in (row["target"].strip(), row["other"].strip()):
        for m in re.finditer(rf"\b{name}\b", row["text"]):
            covering = [(i, o) for i, o in zip(enc.ids, enc.offsets) if o[0] < m.end() and o[1] > m.start()]
            expected = ids(name if m.start() == 0 else " " + name)
            if len(expected) != 1 or [i for i, _ in covering] != expected:
                problems.append(f"{row['prompt']}: '{name}' at char {m.start()} is not one token")
    return problems


def validate(rows: list) -> tuple:
    failures = {k: [] for k in (
        "continuation is one token", "no merge across prompt/name boundary",
        "names inside prompt are one token", "repeated name twice, target once",
        "prompt ends in to/for/with", "pair members equal length", "pair answers swap",
        "no duplicate prompt text", "name use within limit", "no name pair reused",
        "names distinct within family", "family in one split",
    )}
    for row in rows:
        for key in ("target", "other"):
            cont = ids(row[key])
            if len(cont) != 1:
                failures["continuation is one token"].append(f"{row['prompt']} {key}")
                continue
            row[f"{key}_token_id"] = cont[0]
            if ids(row["text"]) + cont != ids(row["text"] + row[key]):
                failures["no merge across prompt/name boundary"].append(f"{row['prompt']} {key}")
        failures["names inside prompt are one token"] += name_token_failures(row)
        count = {k: len(re.findall(rf"\b{row[k].strip()}\b", row["text"])) for k in ("target", "other")}
        if count != {"target": 1, "other": 2}:
            failures["repeated name twice, target once"].append(f"{row['prompt']} {count}")
        if row["text"].split()[-1] not in {"to", "for", "with"}:
            failures["prompt ends in to/for/with"].append(row["prompt"])

    pair_names = Counter()
    name_pairs = Counter()
    for i in range(0, len(rows), 2):
        a, b = rows[i], rows[i + 1]
        if a["n_tokens"] != b["n_tokens"]:
            failures["pair members equal length"].append(a["pair"])
        if (a["target"], a["other"]) != (b["other"], b["target"]) or a["pair"] != b["pair"]:
            failures["pair answers swap"].append(a["pair"])
        both = (a["target"].strip(), a["other"].strip())
        pair_names.update(both)
        name_pairs[frozenset(both)] += 1

    texts = Counter(r["text"] for r in rows)
    failures["no duplicate prompt text"] = [t for t, n in texts.items() if n > 1]
    failures["name use within limit"] = [n for n, c in pair_names.items() if c > MAX_PAIRS_PER_NAME]
    failures["no name pair reused"] = [str(sorted(p)) for p, c in name_pairs.items() if c > 1]
    for fid in sorted({r["family"] for r in rows}):
        members = [r for r in rows if r["family"] == fid]
        if len({r["other"] for r in members}) != 10:
            failures["names distinct within family"].append(fid)
        if len({r["split"] for r in members}) != 1:
            failures["family in one split"].append(fid)
    return failures, pair_names


def summary(rows: list, failures: dict, pair_names: Counter) -> str:
    lines = [f"prompts: {len(rows)}  pairs: {len({r['pair'] for r in rows})}  "
             f"families: {len({r['family'] for r in rows})}  split seed: {SPLIT_SEED}", "", "splits:"]
    for split in SPLIT_SIZES:
        members = [r for r in rows if r["split"] == split]
        fams = sorted({r["family"] for r in members})
        lines.append(f"  {split:5s} families={len(fams):2d} pairs={len(members) // 2:3d} "
                     f"prompts={len(members):3d}  {' '.join(fams)}")

    # Name a of each pair is the first-mentioned name, so it is the "other" of the first member.
    female_first = 0
    from families import MALE
    for i in range(0, len(rows), 2):
        female_first += rows[i]["other"].strip() not in MALE
    lengths = [r["n_tokens"] for r in rows]
    special = len(tok.encode(rows[0]["text"]).ids) - rows[0]["n_tokens"]
    lines += [
        "", f"name order: female first in {female_first} pairs, male first in {200 - female_first}",
        f"repeated_position: {dict(Counter(r['repeated_position'] for r in rows))}",
        f"n_tokens (excluding special tokens): min={min(lengths)} max={max(lengths)} "
        f"mean={sum(lengths) / len(lengths):.1f}; default encode() adds {special} special token(s)",
        f"final word: {dict(Counter(r['text'].split()[-1] for r in rows))}",
        "", "checks:",
    ]
    for check, bad in failures.items():
        lines.append(f"  {'PASS' if not bad else 'FAIL'}  {check}" + ("" if not bad else f"  ({len(bad)}): {bad[:10]}"))
    lines += ["", f"names used: {len(pair_names)} (pairs per name; prompts = 2x)",
              "  " + "  ".join(f"{n}:{c}" for n, c in sorted(pair_names.items())),
              f"  distribution {{pairs: names}} = {dict(Counter(pair_names.values()))}"]
    return "\n".join(lines) + "\n"


def name_table(rows: list, pair_names: Counter) -> list:
    at_start = Counter(r["text"].split()[0] for r in rows if r["template"].startswith("{A}"))
    return [{"name": n, "spaced_ids": ids(" " + n), "bare_ids": ids(n), "pairs": pair_names[n],
             "prompts_starting_with_name": at_start[n]} for n in sorted(pair_names)]


def sample(rows: list) -> str:
    lines = ["# One pair per family", ""]
    for i in range(0, len(rows), 10):
        a, b = rows[i], rows[i + 1]
        lines += [f"## {a['family']} ({a['split']})", "", f"`{a['template']}`", "",
                  f"- a: {a['text']} → **{a['target'].strip()}**",
                  f"- b: {b['text']} → **{b['target'].strip()}**", ""]
    return "\n".join(lines)


def all_pairs(rows: list) -> str:
    """Member a of every pair, for reading the whole set; member b repeats the other name."""
    lines = ["# Member a of every pair", "", "| Family | Pair | Split | Prompt | Target |", "|---|---|---|---|---|"]
    for i in range(0, len(rows), 2):
        a = rows[i]
        lines.append(f"| {a['family']} | {a['pair']} | {a['split']} | {a['text']} | {a['target'].strip()} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    rows = build()
    failures, pair_names = validate(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "prompts.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    table = name_table(rows, pair_names)
    (OUT / "name_tokens.jsonl").write_text("".join(json.dumps(r) + "\n" for r in table))
    report = summary(rows, failures, pair_names)
    bad_start = [t["name"] for t in table if t["prompts_starting_with_name"] and len(t["bare_ids"]) != 1]
    report += (f"\nsentence-initial names: {sum(t['prompts_starting_with_name'] for t in table)} prompts start "
               f"with a name; not one bare token: {bad_start or 'none'} (ids in outputs/P4/name_tokens.jsonl)\n")
    (OUT / "validation.txt").write_text(report)
    (OUT / "sample_for_review.md").write_text(sample(rows))
    (OUT / "all_pairs.md").write_text(all_pairs(rows))
    print(report)
    if any(failures.values()) or bad_start:
        raise SystemExit("validation failed")


if __name__ == "__main__":
    main()
