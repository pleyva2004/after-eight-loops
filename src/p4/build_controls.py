"""Phase P4: draw the general-text control sentences used for preservation checks.

Source: WikiText-2 (raw), the Hugging Face dataset Salesforce/wikitext at a pinned
revision, licence CC BY-SA 3.0 and GFDL (text from Wikipedia).
  - 100 sentences from its TEST split        -> outputs/P4/controls.jsonl      (held out)
  - 100 sentences from its VALIDATION split  -> outputs/P4/controls_dev.jsonl  (for selection)

Each item is the first 24 tokens of one sentence: 16 prefix tokens and 8 continuation
tokens.  The loss of an item is the mean negative log likelihood of its 8 continuation
tokens given everything before them (the model reads all 24 tokens in one pass).

Run from the project root:  ./run.sh python src/p4/build_controls.py
The two source files are downloaded once into data/wikitext2/ without credentials.
"""
from __future__ import annotations

import io
import json
import random
import re
import sys
import urllib.request
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import lm_common as lm  # noqa: E402

OUT = lm.ROOT / "outputs" / "P4"
DATA = lm.ROOT / "data" / "wikitext2"
DATASET = "Salesforce/wikitext"
DATASET_REVISION = "b08601e04326c79dfdd32d625aee71d232d685c3"
CONFIG = "wikitext-2-raw-v1"
SPLITS = {"test": ("controls.jsonl", "C"), "validation": ("controls_dev.jsonl", "D")}
N_ITEMS, N_PREFIX, N_CONT = 100, 16, 8
SEED = 227


def fetch(split: str) -> Path:
    DATA.mkdir(parents=True, exist_ok=True)
    path = DATA / f"{split}.parquet"
    if not path.is_file():
        url = (f"https://huggingface.co/datasets/{DATASET}/resolve/{DATASET_REVISION}/"
               f"{CONFIG}/{split}-00000-of-00001.parquet")
        req = urllib.request.Request(url, headers={"User-Agent": "python-urllib"})
        with urllib.request.urlopen(req, timeout=60) as r:
            path.write_bytes(r.read())
    return path


def detokenize(s: str) -> str:
    """Undo the spacing conventions of WikiText so the text reads as ordinary prose."""
    s = s.replace(" @-@ ", "-").replace(" @,@ ", ",").replace(" @.@ ", ".")
    s = re.sub(r" ([.,;:!?%)\]])", r"\1", s)
    s = re.sub(r"([(\[$]) ", r"\1", s)
    s = re.sub(r" (n't|'s|'re|'ve|'m|'ll|'d)\b", r"\1", s)
    s = re.sub(r'" ([^"]*?) "', r'"\1"', s)
    return re.sub(r"\s+", " ", s).strip()


def main() -> None:
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(lm.snapshot_dir())
    names = set()
    for line in (OUT / "prompts.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            names |= {r["target"].strip(), r["other"].strip()}
    name_re = re.compile(r"\b(" + "|".join(sorted(map(re.escape, names))) + r")\b")

    log = [f"source {DATASET} @ {DATASET_REVISION}, config {CONFIG}; selection seed {SEED}; "
           f"{N_PREFIX} prefix + {N_CONT} continuation tokens"]
    chosen_texts = {}
    for split, (fname, letter) in SPLITS.items():
        path = fetch(split)
        lines = pd.read_parquet(io.BytesIO(path.read_bytes()))["text"].tolist()
        eligible, counts = [], {"paragraphs": 0, "sentences": 0}
        for row, line in enumerate(lines):
            text = line.strip()
            if not text or text.startswith("="):          # blank lines and headings
                continue
            counts["paragraphs"] += 1
            candidates = []
            for k, sent in enumerate(re.split(r"(?<= \.) ", text)):
                counts["sentences"] += 1
                clean = detokenize(sent)
                if (not clean.endswith(".") or not clean[0].isupper() or not clean.isascii()
                        or "<unk>" in clean or '"' in clean or name_re.search(clean)):
                    continue
                ids = lm.encode(tok, clean)
                if len(ids) - 1 < N_PREFIX + N_CONT:
                    continue
                candidates.append((k, clean, ids[: 1 + N_PREFIX + N_CONT]))
            if candidates:
                eligible.append((row, candidates))
        rng = random.Random(f"{SEED}-{split}")
        picked = sorted(rng.sample(range(len(eligible)), N_ITEMS))     # at most one sentence per paragraph
        items = []
        for n, j in enumerate(picked, 1):
            row, candidates = eligible[j]
            k, clean, ids = candidates[rng.randrange(len(candidates))]
            items.append({"id": f"{letter}{n:03d}", "source_split": split, "source_row": row, "sentence": k,
                          "text": tok.decode(ids[1:]), "sentence_text": clean, "token_ids": ids,
                          "n_prefix": N_PREFIX, "n_continuation": N_CONT})
        assert len({it["text"] for it in items}) == N_ITEMS
        assert all(len(it["token_ids"]) == 1 + N_PREFIX + N_CONT and it["token_ids"][0] == tok.bos_token_id
                   for it in items)
        chosen_texts[split] = {it["sentence_text"] for it in items}
        (OUT / fname).write_text("".join(json.dumps(it, ensure_ascii=False) + "\n" for it in items), encoding="utf-8")
        log.append(f"{split}: {lm.rel(path)} sha256 {lm.sha256(path)}; {len(lines)} lines, {counts['paragraphs']} paragraphs, "
                   f"{counts['sentences']} sentences, {len(eligible)} paragraphs with an eligible sentence; "
                   f"wrote {len(items)} items to outputs/P4/{fname}")
    overlap = chosen_texts["test"] & chosen_texts["validation"]
    log.append(f"sentences shared by the two sets: {len(overlap)}; IOI names appearing in any item: none (filtered)")
    assert not overlap
    (OUT / "controls_log.txt").write_text("\n".join(log) + "\n", encoding="utf-8")
    print("\n".join(log))


if __name__ == "__main__":
    main()
