#!/usr/bin/env python3
"""Turn raw generation rows into the judge input files.

    python3 research/natural/dpo/audit/prep.py

Writes greedy.jsonl {id, output} and samples.jsonl {id, k, output} from the gen_llm_modal rows.
"""
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent


def load(path):
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def dump(path, rows, fields):
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps({k: row[k] for k in fields}, ensure_ascii=False) + "\n")


def main():
    items = {row["id"]: row for row in load(HERE / "items.jsonl")}
    greedy = load(HERE / "greedy-raw.jsonl")
    samples = load(HERE / "samples-raw.jsonl")

    missing = [rid for rid in items if rid not in {r["id"] for r in greedy}]
    if missing:
        raise SystemExit(f"{len(missing)} items lack greedy output: {missing[:3]}")
    rows = []
    for row in greedy:
        if row["id"] not in items:
            continue
        rows.append({"id": row["id"], "output": (row["text"] or "").strip(),
                     "finish": row["finish_reason"]})
    dump(HERE / "greedy.jsonl", rows, ("id", "output"))

    srows = [{"id": row["id"], "sample": int(row.get("sample", 0)), "text": (row["text"] or "").strip(),
              "finish": row["finish_reason"]} for row in samples if row["id"] in items]
    dump(HERE / "samples.jsonl", srows, ("id", "sample", "text"))

    per = Counter(row["id"] for row in srows)
    print(f"greedy {len(rows)} rows, empty {sum(1 for r in rows if not r['output'])}")
    print(f"samples {len(srows)} rows over {len(per)} items, empty {sum(1 for r in srows if not r['text'])}")
    print(f"samples per item: {dict(sorted(Counter(per.values()).items()))}")
    print(f"truncated greedy {sum(1 for r in rows if r['finish'] == 'length')}, "
          f"truncated samples {sum(1 for r in srows if r['finish'] == 'length')}")


if __name__ == "__main__":
    sys.exit(main())
