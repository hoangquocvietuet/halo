#!/usr/bin/env python3
"""Build data/halo-v4f: v4 minus the mode-A teacher/raft-j pairs the calibrated checker flagged HARD=yes.

    .venv-research/bin/python research/natural/factcheck/build_v4f.py
"""
import hashlib
import json
import re
import shutil
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
V4 = ROOT / "data/halo-v4"
OUT = ROOT / "data/halo-v4f"
FLAGS = ROOT / "research/natural/factcheck/train-flags.jsonl"
ROWS = ROOT / "research/natural/factcheck/train-flags-rows.jsonl"
SOURCES = ("teacher", "raft-j")
DRAFT_RE = re.compile(r"<doan-van>\n(.*)\n</doan-van>", re.S)


def load(path):
    with Path(path).open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def dump(rows, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def md5_text(text):
    return hashlib.md5(text.encode("utf-8")).hexdigest()


def md5_file(path):
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


meta = {row["id"]: row for row in load(ROWS)}
flagged, flagged_keys = {}, set()
for row in load(FLAGS):
    if row["source"] not in SOURCES or row["split"] != "train" or row["HARD"] != "yes":
        continue
    src = meta[row["id"]]
    flagged[(src["draft_md5"], src["target_md5"])] = row["source"]
    flagged_keys.add(row["id"])
expected = len(flagged)

train = load(V4 / "train.jsonl")
kept, hits, unflagged = [], Counter(), []
for row in train:
    user, target = row["prompt"][0]["content"], row["prompt"][1]["content"]
    match = DRAFT_RE.search(user)
    if not match:
        kept.append(row)
        continue
    key = (md5_text(match.group(1)), md5_text(target))
    if key in flagged:
        hits[key] += 1
    else:
        kept.append(row)

removed = sum(hits.values())
by_source = Counter(flagged[key] for key in hits)
missing = [key for key in flagged if key not in hits]
dupes = {key: n for key, n in hits.items() if n > 1}
delta = (removed - expected) / expected if expected else 0.0

OUT.mkdir(parents=True, exist_ok=True)
dump(kept, OUT / "train.jsonl")
shutil.copyfile(V4 / "dev.jsonl", OUT / "dev.jsonl")

report = {
    "tool": "build_v4f.py",
    "rule": "drop every v4 mode-A row whose (draft, target) is a teacher or raft-j TRAIN pair with HARD=yes "
            "in research/natural/factcheck/train-flags.jsonl",
    "inputs": {
        "v4_train": {"rows": len(train), "md5": md5_file(V4 / "train.jsonl")},
        "v4_dev": {"rows": len(load(V4 / "dev.jsonl")), "md5": md5_file(V4 / "dev.jsonl")},
        "flags": {"path": str(FLAGS), "rows": len(meta), "md5": md5_file(FLAGS)},
    },
    "flagged_pairs": expected,
    "removed_rows": removed,
    "removed_by_source": dict(by_source),
    "removed_by_register": dict(Counter(meta[key]["register"] for key in flagged_keys)),
    "delta_vs_flagged": round(delta, 6),
    "flagged_pairs_not_found": len(missing),
    "pairs_removed_twice": dupes,
    "splits": {
        "train": {"rows": len(kept), "md5": md5_file(OUT / "train.jsonl")},
        "dev": {"rows": len(load(OUT / "dev.jsonl")), "md5": md5_file(OUT / "dev.jsonl")},
    },
    "v4_train_rows": len(train),
}
(OUT / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
print(json.dumps(report, ensure_ascii=False, separators=(",", ":")))
