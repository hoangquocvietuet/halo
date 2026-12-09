#!/usr/bin/env python3
"""Split the raw generation rows into the judge inputs and the keep-pair candidates."""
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
    scale = {row["id"] for row in load(HERE / "items.jsonl")}
    keep = {row["id"] for row in load(HERE / "keep-items.jsonl")}
    greedy = load(HERE / "greedy-raw.jsonl")
    samples = load(HERE / "samples-raw.jsonl")

    def split(rows, tag):
        ids = scale if tag == "scale" else keep
        return [row for row in rows if row["id"] in ids]

    g_scale, g_keep = split(greedy, "scale"), split(greedy, "keep")
    s_scale, s_keep = split(samples, "scale"), split(samples, "keep")
    dump(HERE / "greedy.jsonl", [{"id": r["id"], "output": (r["text"] or "").strip()} for r in g_scale],
         ("id", "output"))
    dump(HERE / "keep-greedy.jsonl", [{"id": r["id"], "output": (r["text"] or "").strip()} for r in g_keep],
         ("id", "output"))
    dump(HERE / "samples.jsonl", [{"id": r["id"], "sample": int(r.get("sample", 0)),
                                   "text": (r["text"] or "").strip()} for r in s_scale],
         ("id", "sample", "text"))
    dump(HERE / "keep-samples.jsonl", [{"id": r["id"], "sample": int(r.get("sample", 0)),
                                        "text": (r["text"] or "").strip()} for r in s_keep],
         ("id", "sample", "text"))

    items = {row["id"]: row for row in load(HERE / "items.jsonl")}
    pairs = [(items[r["id"]]["draft"], r["text"]) for r in g_scale]
    pairs += [(items[r["id"]]["draft"], r["text"]) for r in s_scale]
    with (HERE / "pairs-bge.jsonl").open("w", encoding="utf-8") as handle:
        for a, b in pairs:
            handle.write(json.dumps({"a": b, "b": a}, ensure_ascii=False) + "\n")

    for name, rows in (("scale greedy", g_scale), ("keep greedy", g_keep),
                       ("scale samples", s_scale), ("keep samples", s_keep)):
        empty = sum(1 for r in rows if not (r.get("text") or "").strip())
        trunc = sum(1 for r in rows if r.get("finish_reason") == "length")
        print(f"{name}: {len(rows)} rows, empty {empty}, truncated {trunc}")
    print(f"per-item samples {dict(sorted(Counter(r['id'] for r in s_scale).items()))}"[:160])
    print(f"bge pairs {len(pairs)}")


if __name__ == "__main__":
    sys.exit(main())
