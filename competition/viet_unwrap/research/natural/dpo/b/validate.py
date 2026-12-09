#!/usr/bin/env python3
"""Schema check of pairs.jsonl against the DPO row format in halo-private dataset-formats.md."""

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "modeb"))
from prompt_b import build_messages_expand  # noqa: E402

ROLES = {"system", "user", "assistant"}


def load(path):
    with Path(path).open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def main():
    items = load(HERE / "items.jsonl")
    prompts = {build_messages_expand(row["register"], row["draft"])[0]["content"] for row in items}
    pairs = load(HERE / "pairs.jsonl")
    errors = []
    for i, row in enumerate(pairs):
        if set(row) != {"prompt", "chosen", "rejected"}:
            errors.append(f"{i}: keys {sorted(row)}")
            continue
        prompt = row["prompt"]
        if not (isinstance(prompt, list) and prompt and all(
                isinstance(m, dict) and set(m) == {"role", "content"}
                and m["role"] in ROLES and isinstance(m["content"], str) for m in prompt)):
            errors.append(f"{i}: prompt shape")
        elif prompt[0]["role"] != "user" or prompt[0]["content"] not in prompts:
            errors.append(f"{i}: prompt not a pool expand prompt")
        for side in ("chosen", "rejected"):
            msgs = row[side]
            if not (isinstance(msgs, list) and len(msgs) == 1 and isinstance(msgs[0], dict)
                    and set(msgs[0]) == {"role", "content"} and msgs[0]["role"] == "assistant"
                    and isinstance(msgs[0]["content"], str) and msgs[0]["content"].strip()):
                errors.append(f"{i}: {side} is not one assistant message")
        if row["chosen"] == row["rejected"]:
            errors.append(f"{i}: identical sides")
    if errors:
        print("\n".join(errors[:20]))
        raise SystemExit(f"schema errors: {len(errors)}/{len(pairs)}")
    print(f"pairs schema ok: {len(pairs)} rows")


if __name__ == "__main__":
    main()
