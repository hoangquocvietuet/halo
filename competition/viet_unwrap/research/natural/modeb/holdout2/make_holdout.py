#!/usr/bin/env python3
"""Filter generated skeletons with make_pairs rules, keep 60 balanced rows, write holdout.jsonl.

    .venv-research/bin/python research/natural/modeb/holdout/make_holdout.py

Runs the exact make_pairs filter chain (strip_meta, numbers, names, ratio, meta, bullets),
then keeps up to 12 rows per register with alternating styles. Prints counts only, never row text.
"""
import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODE_B = HERE.parent
NATURAL = MODE_B.parent
ROOT = NATURAL.parents[1]
for path in (ROOT, NATURAL, MODE_B, NATURAL / "diag", NATURAL / "race"):
    sys.path.insert(0, str(path))
import common  # noqa: E402
import make_pairs  # noqa: E402
import clean_llm  # noqa: E402

REGISTERS = ("bao", "blog", "forum", "ke", "social-post")
STYLES = ("outline", "draft")
PER_REGISTER = 12
TARGET = 60


def order_key(row_id):
    return hashlib.md5(("modeb-holdout-pick|" + row_id).encode("utf-8")).hexdigest()


def balanced_pick(rows, count):
    by_style = defaultdict(list)
    for row in sorted(rows, key=lambda r: order_key(r["id"])):
        by_style[row["style"]].append(row)
    out = []
    while len(out) < count:
        moved = False
        for style in STYLES:
            if len(out) >= count:
                break
            if by_style[style]:
                out.append(by_style[style].pop(0))
                moved = True
        if not moved:
            break
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gpu-seconds", type=int, default=0)
    ap.add_argument("--pool-unused", type=int, default=0)
    ap.add_argument("--candidate-batch", default="")
    args = ap.parse_args()
    items = {}
    for path in sorted(HERE.glob("items*.jsonl")):
        items.update({row["id"]: row for row in common.load_jsonl(path)})
    raw = {}
    for path in sorted((HERE / "raw").glob("*.jsonl")):
        raw.update({str(row["id"]): row for row in common.load_jsonl(path)})
    reasons = defaultdict(lambda: {"total": 0, "by_style": Counter(), "by_register": Counter()})
    dropped = {"total": 0, "by_style": Counter(), "by_register": Counter()}
    truncated, unknown = 0, 0
    kept_by_register, kept_by_style = Counter(), Counter()
    ratios = defaultdict(list)
    kept, kept_unselected = [], 0

    for item_id, row in raw.items():
        item = items.get(item_id)
        if item is None:
            unknown += 1
            continue
        style, registry = item["style"], item["register"]
        text, _ = make_pairs.strip_meta(row.get("text") or "")
        human = item["human_text"]
        draft_syllables = len(common.syllables_in(text))
        human_syllables = max(len(common.syllables_in(human)), 1)
        ratio = draft_syllables / human_syllables
        failed = []
        if row.get("finish_reason") == "length":
            truncated += 1
            failed.append("truncated")
        if not text or not common.WORD.findall(text):
            failed.append("empty")
        else:
            if make_pairs.surviving_meta(text):
                failed.append("meta")
            if clean_llm.REFUSAL.search(text[:240]):
                failed.append("refusal")
            if not make_pairs.is_vietnamese(text):
                failed.append("non_vietnamese")
            if not make_pairs.number_multiset_covered(text, human) or \
                    make_pairs.FACT.number_extra(human, make_pairs.FACT.number_index(text)):
                failed.append("numbers")
            if make_pairs.name_recall(text, human) < make_pairs.MIN_NAME_RECALL:
                failed.append("names")
            if not make_pairs.MIN_RATIO <= ratio <= make_pairs.MAX_RATIO:
                failed.append("ratio")
            if style == "outline" and not make_pairs.BULLET_LINE.search(text):
                failed.append("no_bullets")
        if failed:
            dropped["total"] += 1
            dropped["by_style"][style] += 1
            dropped["by_register"][registry] += 1
            for reason in failed:
                reasons[reason]["total"] += 1
                reasons[reason]["by_style"][style] += 1
                reasons[reason]["by_register"][registry] += 1
            continue
        kept.append({"id": item_id, "draft": text, "target": human, "register": registry,
                     "task": "expand", "style": style, "source": "skel-q32"})
        kept_by_register[registry] += 1
        kept_by_style[style] += 1
        ratios[style].append(round(ratio, 4))

    by_register = defaultdict(list)
    for row in kept:
        by_register[row["register"]].append(row)
    picked = []
    for registry in REGISTERS:
        picked.extend(balanced_pick(by_register.get(registry, []), PER_REGISTER))
    if len(picked) < TARGET:
        chosen = {row["id"] for row in picked}
        rest = [row for row in kept if row["id"] not in chosen]
        pool = defaultdict(list)
        for row in sorted(rest, key=lambda r: order_key(r["id"])):
            pool[row["register"]].append(row)
        while len(picked) < TARGET:
            moved = False
            for registry in REGISTERS:
                if len(picked) >= TARGET:
                    break
                if pool[registry]:
                    picked.append(pool[registry].pop(0))
                    moved = True
            if not moved:
                break
    picked.sort(key=lambda r: (REGISTERS.index(r["register"]), r["style"], order_key(r["id"])))
    kept_unselected = len(kept) - len(picked)

    out = HERE / "holdout.jsonl"
    with out.open("w", encoding="utf-8") as handle:
        for row in picked:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    digest = hashlib.md5(out.read_bytes()).hexdigest()

    report = {
        "generated": {"prompts": len(items), "raw_rows": len(raw), "missing": len(items) - len(raw),
                      "unknown_ids": unknown, "truncated": truncated},
        "drop_reasons": {reason: {"total": block["total"],
                                  "by_style": dict(sorted(block["by_style"].items())),
                                  "by_register": dict(sorted(block["by_register"].items()))}
                         for reason, block in sorted(reasons.items())},
        "dropped": {"total": dropped["total"],
                    "by_style": dict(sorted(dropped["by_style"].items())),
                    "by_register": dict(sorted(dropped["by_register"].items()))},
        "passing": {"total": len(kept), "by_register": dict(sorted(kept_by_register.items())),
                    "by_style": dict(sorted(kept_by_style.items()))},
        "holdout": {"rows": len(picked),
                    "by_register": dict(sorted(Counter(r["register"] for r in picked).items())),
                    "by_style": dict(sorted(Counter(r["style"] for r in picked).items())),
                    "kept_but_unselected": kept_unselected},
        "median_ratio": {style: (round(sorted(v)[len(v) // 2], 4) if v else None)
                         for style, v in ratios.items()},
        "ratio_bounds": [make_pairs.MIN_RATIO, make_pairs.MAX_RATIO],
        "min_name_recall": make_pairs.MIN_NAME_RECALL,
        "md5": digest,
        "source": "skel-q32",
        "pool": {"unused_holdout_items": args.pool_unused, "candidates": len(items),
                 "candidate_batch": args.candidate_batch},
        "spend": {"gpu_seconds": args.gpu_seconds, "h100_rate_usd_per_hour": 3.95,
                  "usd": round(args.gpu_seconds / 3600 * 3.95, 3)},
    }
    (HERE / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                                      encoding="utf-8")

    print("prompts", len(items), "raw", len(raw), "missing", len(items) - len(raw),
          "truncated", truncated)
    print("drop reasons:", {reason: block["total"] for reason, block in sorted(reasons.items())})
    print("dropped", dropped["total"], "passing", len(kept), "holdout", len(picked),
          "unselected", kept_unselected)
    print("holdout by register:", report["holdout"]["by_register"])
    print("holdout by style:", report["holdout"]["by_style"])
    print("md5", digest)


if __name__ == "__main__":
    main()
