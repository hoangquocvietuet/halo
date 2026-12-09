#!/usr/bin/env python3
"""Pick the scale-up audit items plus the keep rows the DPO-a pairs are built from.

    python3 research/natural/dpo/a/build_items.py

Scale items: the audit eligibility rule, minus the 120 audit ids, 320 chosen by md5(id) inside
per-register quotas. Keep items: 250 `kind: keep` rows of data/halo/train-meta.jsonl by md5(id);
their draft is the user turn of the aligned data/halo/train.jsonl row, which is also the target.

Writes items.jsonl, keep-items.jsonl, gen-prompts.jsonl, pool.json.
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

N = 320
KEEP = 250
SPLITS = ("dsel", "deval")
NAT = ROOT / "research" / "natural"
AUDIT = NAT / "dpo" / "audit"
USER = re.compile(r"<doan-van>\n(.*?)\n</doan-van>", re.S)


def load(path):
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def halo_texts(paths):
    seen = set()
    for path in paths:
        for row in load(path):
            for msg in row["prompt"]:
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
    audit_ids = {row["id"] for row in load(AUDIT / "items.jsonl")}

    eligible = [row for row in texts
                if row.get("split") in SPLITS
                and row["id"] not in teacher_ids
                and row["id"] not in audit_ids
                and common.norm(row["text"]) not in trained
                and common.norm(row["text"])]
    by_reg = Counter(row["register"] for row in eligible)
    if sum(by_reg.values()) < N:
        raise SystemExit(f"only {sum(by_reg.values())} eligible texts, need {N}")
    quota = quotas(by_reg, N)

    items = []
    for reg, want in sorted(quota.items()):
        pool = sorted((row for row in eligible if row["register"] == reg),
                      key=lambda row: hashlib.md5(row["id"].encode()).hexdigest())
        items.extend({"id": row["id"], "register": row["register"], "draft": row["text"]}
                     for row in pool[:want])

    meta = load(ROOT / "data" / "halo" / "train-meta.jsonl")
    train = load(ROOT / "data" / "halo" / "train.jsonl")
    if len(meta) != len(train):
        raise SystemExit(f"meta/train rows differ: {len(meta)} vs {len(train)}")
    keeps = []
    for row_meta, row_train in zip(meta, train):
        if row_meta.get("kind") != "keep":
            continue
        found = USER.search(row_train["prompt"][0]["content"])
        if not found:
            continue
        keeps.append({"id": row_meta["id"], "register": row_meta["register"],
                      "draft": found.group(1)})
    keeps.sort(key=lambda row: hashlib.md5(row["id"].encode()).hexdigest())
    keeps = keeps[:KEEP]

    scale_ids = {row["id"] for row in items}
    for row in keeps:
        if row["id"] in scale_ids:
            row["id"] = f"keep:{row['id']}"

    def dump(path, rows, fields):
        with path.open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps({k: row[k] for k in fields}, ensure_ascii=False) + "\n")

    dump(HERE / "items.jsonl", items, ("id", "register", "draft"))
    dump(HERE / "keep-items.jsonl", keeps, ("id", "register", "draft"))
    with (HERE / "gen-prompts.jsonl").open("w", encoding="utf-8") as handle:
        for split, rows in (("scale", items), ("keep", keeps)):
            for row in rows:
                handle.write(json.dumps({"id": row["id"], "split": split,
                                         "messages": prompt.build_messages(row["register"], row["draft"])},
                                        ensure_ascii=False) + "\n")

    pool = {"eligible": len(eligible), "by_register": dict(sorted(by_reg.items())),
            "quota": quota, "keep_pool": sum(1 for row in meta if row.get("kind") == "keep"),
            "keep_selected": len(keeps)}
    (HERE / "pool.json").write_text(json.dumps(pool, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(pool, ensure_ascii=False))
    print(f"items {len(items)} keep {len(keeps)}")


if __name__ == "__main__":
    main()
