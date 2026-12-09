#!/usr/bin/env python3
"""Write the dev mode-A and mode-B prompt files for the vLLM generation runs.

    .venv-research/bin/python research/natural/modeb/make_gen_prompts.py --out /tmp/v4-work
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
from prompt import build_messages  # noqa: E402
from prompt_b import build_messages_expand  # noqa: E402


def load(path):
    with Path(path).open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def dump(rows, path):
    with Path(path).open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=Path("/tmp/v4-work"))
    ap.add_argument("--dev", type=Path, default=ROOT / "research/natural/dev.jsonl")
    ap.add_argument("--modeb-dev", type=Path, default=HERE / "dev.jsonl")
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)

    dev = load(args.dev)
    modeb = load(args.modeb_dev)
    a_rows = [{"id": row["id"], "messages": build_messages(row["register"], row["draft"])}
              for row in dev]
    b_rows = [{"id": row["id"], "messages": build_messages_expand(row["register"], row["draft"])}
              for row in modeb]
    dump(a_rows, args.out / "dev-a-prompts.jsonl")
    dump(b_rows, args.out / "modeb-b-prompts.jsonl")
    dump(a_rows + b_rows, args.out / "v4-prompts.jsonl")
    print(f"dev A {len(a_rows)} rows, modeb B {len(b_rows)} rows -> {args.out}")


if __name__ == "__main__":
    main()
