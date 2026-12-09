#!/usr/bin/env python3
"""Build the mode-B DPO pool: HARD skeletons the v6 adapter never trained on.

A skeleton qualifies when its judge flags say HARD=yes, it is not in the mode-B dev split, not in
the 40 val ids build_v5 carved (same seed and allocation as data/halo-v5|v6), and not one of the
repaired skeletons v6 added to train.
"""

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

PAIRS = MODE_B / "pairs.jsonl"
FLAGS = MODE_B / "flags" / "pairs-flags.jsonl"
REPAIRED = MODE_B / "repair" / "pairs-repaired.jsonl"
V6_TRAIN = ROOT / "data" / "halo-v6" / "train.jsonl"


def load(path):
    with Path(path).open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def dump(rows, path):
    with Path(path).open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def main():
    pairs = load(PAIRS)
    flags = {row["id"]: row for row in load(FLAGS)}
    repaired = {row["id"] for row in load(REPAIRED)}

    dev_rows, _ = stratified_sample(pairs, 100, random.Random(0))
    dev_ids = {row["id"] for row in dev_rows}
    rest = [row for row in pairs if row["id"] not in dev_ids]
    val_rows, _ = stratified_sample(rest, 40, random.Random(0))
    val_ids = {row["id"] for row in val_rows}

    pool = [row for row in pairs
            if flags[row["id"]]["HARD"] == "yes"
            and not flags[row["id"]]["in_dev"]
            and row["id"] not in val_ids
            and row["id"] not in repaired]

    # The v6 train file holds the expand prompts as [user, assistant]; match on the user text.
    trained = {row["prompt"][0]["content"] for row in load(V6_TRAIN) if len(row["prompt"]) == 2}
    leaked = [row["id"] for row in pool
              if build_messages_expand(row["register"], row["draft"])[0]["content"] in trained]
    if leaked:
        raise SystemExit(f"pool rows already in v6 train: {len(leaked)}")

    items = [{"id": row["id"], "register": row["register"], "style": row["style"],
              "draft": row["draft"]} for row in pool]
    prompts = [{"id": row["id"],
                "messages": build_messages_expand(row["register"], row["draft"])} for row in pool]
    dump(items, HERE / "items.jsonl")
    dump(prompts, HERE / "prompts.jsonl")

    summary = {
        "pool": len(items),
        "by_register": dict(sorted(Counter(row["register"] for row in items).items())),
        "by_style": dict(sorted(Counter(row["style"] for row in items).items())),
        "excluded": {"hard": len(pairs) - sum(1 for r in pairs if flags[r["id"]]["HARD"] == "yes"),
                     "dev": len(dev_ids), "val": len(val_ids), "repaired": len(repaired)},
    }
    (HERE / "pool.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
                                    encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
