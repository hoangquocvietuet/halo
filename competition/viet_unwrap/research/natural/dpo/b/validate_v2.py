#!/usr/bin/env python3
"""Check pairs-v2.jsonl against the DPO row format, allowing only the extra `src` column."""

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "modeb"))
from prompt_b import build_messages_expand  # noqa: E402

REQUIRED = {"prompt", "chosen", "rejected"}
EXTRA = {"src"}


def load(path):
    with Path(path).open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def main():
    prompts = {build_messages_expand(row["register"], row["draft"])[0]["content"]
               for row in load(HERE / "items.jsonl") + load(HERE / "train-items.jsonl")}
    pairs = load(HERE / "pairs-v2.jsonl")
    errors = []
    for i, row in enumerate(pairs):
        if not REQUIRED <= set(row) or set(row) - REQUIRED - EXTRA:
            errors.append(f"{i}: keys {sorted(row)}")
            continue
        if row.get("src") not in ("pool", "train"):
            errors.append(f"{i}: src {row.get('src')!r}")
        prompt = row["prompt"]
        if not (isinstance(prompt, list) and len(prompt) == 1 and set(prompt[0]) == {"role", "content"}
                and prompt[0]["role"] == "user" and prompt[0]["content"] in prompts):
            errors.append(f"{i}: prompt is not one pool/train skeleton")
        for side in ("chosen", "rejected"):
            msgs = row[side]
            if not (isinstance(msgs, list) and len(msgs) == 1 and set(msgs[0]) == {"role", "content"}
                    and msgs[0]["role"] == "assistant"
                    and isinstance(msgs[0]["content"], str) and msgs[0]["content"].strip()):
                errors.append(f"{i}: {side} is not one assistant message")
        if row["chosen"] == row["rejected"]:
            errors.append(f"{i}: identical sides")
    if errors:
        print("\n".join(errors[:20]))
        raise SystemExit(f"schema errors: {len(errors)}/{len(pairs)}")
    print(f"pairs-v2 schema ok: {len(pairs)} rows")


if __name__ == "__main__":
    main()
