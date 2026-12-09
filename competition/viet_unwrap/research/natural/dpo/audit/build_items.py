#!/usr/bin/env python3
"""Pick 120 unseen llm-texts rows for the v5 self-sample audit.

    python3 research/natural/dpo/audit/build_items.py

Eligible: split dsel/deval, no teacher target, and the text never appears as a draft or
target in the data/halo-v5 train/dev prompts or in research/natural/dev.jsonl.
Selection is deterministic: md5(id) within a register quota (largest remainder).

Writes items.jsonl {id, register, draft} and gen-prompts.jsonl {id, messages, split}.
"""
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT))

import common  # noqa: E402
import prompt  # noqa: E402

N = 120
SPLITS = ("dsel", "deval")
NAT = ROOT / "research" / "natural"
USER = re.compile(r"<doan-van>\n(.*?)\n</doan-van>", re.S)


def load(path):
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def halo_texts(paths):
    """Every draft and target string a halo prompt set was trained on."""
    seen = set()
    for path in paths:
        for row in load(path):
            messages = row["prompt"]
            for msg in messages:
                content = msg.get("content") or ""
                if msg.get("role") == "user":
                    found = USER.search(content)
                    seen.add(common.norm(found.group(1) if found else content))
                else:
                    seen.add(common.norm(content))
    return seen


def quotas(counts, total):
    exact = {reg: total * n / sum(counts.values()) for reg, n in counts.items()}
    out = {reg: int(v) for reg, v in exact.items()}
    order = sorted(exact, key=lambda reg: (-(exact[reg] - out[reg]), reg))
    for reg in order[:total - sum(out.values())]:
        out[reg] += 1
    return out


def main():
    texts = load(NAT / "llm-texts.jsonl")
    teacher_ids = {row["id"] for row in load(NAT / "teacher" / "pairs.jsonl") if row.get("target")}
    trained = halo_texts([ROOT / "data" / "halo-v5" / "train.jsonl", ROOT / "data" / "halo-v5" / "dev.jsonl"])
    trained |= {common.norm(row["draft"]) for row in load(NAT / "dev.jsonl")}

    eligible = [row for row in texts
                if row.get("split") in SPLITS
                and row["id"] not in teacher_ids
                and common.norm(row["text"]) not in trained
                and common.norm(row["text"])]
    by_reg = Counter(row["register"] for row in eligible)
    if len(eligible) < N:
        raise SystemExit(f"only {len(eligible)} eligible texts, need {N}")

    quota = quotas(by_reg, N)
    picked = []
    for reg, want in sorted(quota.items()):
        pool = sorted((row for row in eligible if row["register"] == reg),
                      key=lambda row: hashlib.md5(row["id"].encode()).hexdigest())
        picked.extend(pool[:want])

    with (HERE / "items.jsonl").open("w", encoding="utf-8") as handle:
        for row in picked:
            handle.write(json.dumps({"id": row["id"], "register": row["register"],
                                     "draft": row["text"]}, ensure_ascii=False) + "\n")
    with (HERE / "gen-prompts.jsonl").open("w", encoding="utf-8") as handle:
        for row in picked:
            handle.write(json.dumps({"id": row["id"], "split": "audit",
                                     "messages": prompt.build_messages(row["register"], row["text"])},
                                    ensure_ascii=False) + "\n")

    pool = {"eligible": len(eligible), "by_split": dict(sorted(Counter(r["split"] for r in eligible).items())),
            "by_register": dict(sorted(by_reg.items())), "teacher_ids": len(teacher_ids),
            "trained_texts": len(trained), "selected": quota}
    (HERE / "pool.json").write_text(json.dumps(pool, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(pool, ensure_ascii=False))


if __name__ == "__main__":
    main()
