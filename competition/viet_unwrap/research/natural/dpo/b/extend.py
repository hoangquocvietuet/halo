#!/usr/bin/env python3
"""Second-round inputs: extra pool candidates and the mode-B skeletons v6 already trained on.

Pool: the skeletons whose five candidates never gave both a clean and a bad one get four more
samples. Train: every mode-B row of data/halo-v6/train.jsonl is matched back to its skeleton,
excluding the 40 val ids and every holdout id.
"""

import hashlib
import json
import random
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODE_B = HERE.parents[1] / "modeb"
ROOT = HERE.parents[3]
sys.path.insert(0, str(MODE_B))
from build_v5 import stratified_sample  # noqa: E402
from prompt_b import build_messages_expand  # noqa: E402

TRAIN = ROOT / "data" / "halo-v6" / "train.jsonl"
PREFIX = "Dưới đây là dàn ý"


def load(path):
    with Path(path).open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def md5(text):
    return hashlib.md5(text.encode()).hexdigest()


def dump(rows, path):
    with Path(path).open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def main():
    items = load(HERE / "items.jsonl")
    feats = load(HERE / "cands-features.jsonl")
    have = {}
    for f in feats:
        entry = have.setdefault(f["id"], {"clean": False, "bad": False})
        entry["clean"] |= f["clean"]
        entry["bad"] |= f["bad"]
    gaps = [row for row in items if not have[row["id"]]["clean"] or not have[row["id"]]["bad"]]
    dump([{"id": row["id"], "messages": build_messages_expand(row["register"], row["draft"])}
          for row in gaps], HERE / "extra-prompts.jsonl")

    pairs = load(MODE_B / "pairs.jsonl")
    repaired = load(MODE_B / "repair" / "pairs-repaired.jsonl")
    by_prompt = {}
    for row in pairs + repaired:
        user = build_messages_expand(row["register"], row["draft"])[0]["content"]
        by_prompt[md5(user)] = row

    holdout = set()
    for path in list(MODE_B.glob("holdout*.jsonl")) + list(MODE_B.glob("holdout*/*.jsonl")) \
            + list((ROOT / "research/natural").glob("holdout*.jsonl")):
        holdout |= {row["id"] for row in load(path) if row.get("id")}
    dev_rows, _ = stratified_sample(pairs, 100, random.Random(0))
    dev_ids = {row["id"] for row in dev_rows}
    rest = [row for row in pairs if row["id"] not in dev_ids]
    val_rows, _ = stratified_sample(rest, 40, random.Random(0))
    val_ids = {row["id"] for row in val_rows}

    train_rows = load(TRAIN)
    train_items, excluded = [], Counter()
    for row in train_rows:
        messages = row["prompt"]
        if len(messages) != 2 or not messages[0]["content"].startswith(PREFIX):
            continue
        matched = by_prompt.get(md5(messages[0]["content"]))
        if matched is None:
            excluded["unmatched"] += 1
            continue
        if matched["id"] in val_ids:
            excluded["val"] += 1
            continue
        if matched["id"] in holdout:
            excluded["holdout"] += 1
            continue
        train_items.append({"id": matched["id"], "register": matched["register"],
                            "style": matched["style"], "draft": matched["draft"]})
    dump([{"id": row["id"], "messages": build_messages_expand(row["register"], row["draft"])}
          for row in train_items], HERE / "train-prompts.jsonl")
    dump(train_items, HERE / "train-items.jsonl")

    summary = {"gaps": len(gaps), "gap_by_register": dict(sorted(Counter(r["register"] for r in gaps).items())),
               "train_skeletons": len(train_items),
               "train_by_register": dict(sorted(Counter(r["register"] for r in train_items).items())),
               "train_by_style": dict(sorted(Counter(r["style"] for r in train_items).items())),
               "excluded": dict(excluded), "holdout_ids": len(holdout), "val_ids": len(val_ids)}
    (HERE / "extend.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
                                      encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
