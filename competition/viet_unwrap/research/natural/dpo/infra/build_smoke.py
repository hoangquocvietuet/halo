"""Build DPO smoke pairs from the mode-A dev split: chosen keeps the target, rejected moves one number.

    .venv-research/bin/python research/natural/dpo/infra/build_smoke.py --n 32

Row shape follows agent-docs/data/dataset-formats.md: {"prompt": [user], "chosen": [assistant],
"rejected": [assistant]}. Only counts are printed; the texts stay private.
"""
import argparse
import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
import common  # noqa: E402

NUM = common.NUM


def changed(text: str) -> str | None:
    """The text with its first number replaced by a different one; None when it has none."""
    match = NUM.search(text)
    while match:
        digits = re.sub(r"\D", "", match.group(0))
        if digits:
            new = str(int(digits) + 1)
            return text[: match.start()] + new + text[match.end():]
        match = NUM.search(text, match.end())
    return None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", default=str(ROOT / "data/halo-v5/dev.jsonl"))
    parser.add_argument("--out", default=str(Path(__file__).resolve().parent / "smoke-pairs.jsonl"))
    parser.add_argument("--n", type=int, default=32)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    rows = [json.loads(line) for line in Path(args.src).open(encoding="utf-8") if line.strip()]
    eligible = []
    for index, row in enumerate(rows):
        messages = row["prompt"]
        user = [m for m in messages if m["role"] == "user"]
        assistant = [m for m in messages if m["role"] == "assistant"]
        if not user or not assistant:
            continue
        rejected = changed(assistant[-1]["content"])
        if rejected is None or rejected == assistant[-1]["content"]:
            continue
        eligible.append((index, user[0], assistant[-1], rejected))

    pick = random.Random(args.seed).sample(eligible, min(args.n, len(eligible)))
    pick.sort(key=lambda item: item[0])
    out = Path(args.out)
    with out.open("w", encoding="utf-8") as handle:
        for _, user, assistant, rejected in pick:
            handle.write(json.dumps({
                "prompt": [{"role": "user", "content": user["content"]}],
                "chosen": [{"role": "assistant", "content": assistant["content"]}],
                "rejected": [{"role": "assistant", "content": rejected}],
            }, ensure_ascii=False) + "\n")
    print(f"rows {len(rows)}, eligible {len(eligible)}, wrote {len(pick)} -> {out}")


if __name__ == "__main__":
    main()
