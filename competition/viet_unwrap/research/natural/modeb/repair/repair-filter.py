"""Filter repaired skeletons exactly like make_pairs.py, with the ratio bound widened to 0.2-0.85."""
import hashlib
import json
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODE = HERE.parent
NATURAL = MODE.parent
ROOT = NATURAL.parents[1]
for path in (ROOT, NATURAL, NATURAL / "diag", NATURAL / "race", MODE):
    sys.path.insert(0, str(path))
import common  # noqa: E402
import clean_llm  # noqa: E402
import factcheck_stats as FACT  # noqa: E402
import make_pairs as MP  # noqa: E402

MIN_RATIO = 0.20
MAX_RATIO = 0.85
MIN_NAME_RECALL = MP.MIN_NAME_RECALL


def load(path):
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


items = {row["id"]: row for row in load(HERE / "repair-items.jsonl")}
raw = {}
for row in load(HERE / "raw-qwen3-32b-repair.jsonl"):
    raw[str(row["id"])] = row
reasons = defaultdict(lambda: {"total": 0, "by_style": Counter(), "by_register": Counter()})
dropped = {"total": 0, "by_style": Counter(), "by_register": Counter(),
           "by_register_style": Counter()}
kept_by_register, kept_by_style, kept_by_both = Counter(), Counter(), Counter()
ratios = defaultdict(list)
pairs, truncated, stripped_meta, unknown = [], 0, 0, 0


def bump(reason, style, registry):
    reasons[reason]["total"] += 1
    reasons[reason]["by_style"][style] += 1
    reasons[reason]["by_register"][registry] += 1


for item_id, row in raw.items():
    item = items.get(item_id)
    if item is None:
        unknown += 1
        continue
    style, registry = item["style"], item["register"]
    text, stripped = MP.strip_meta(row.get("text") or "")
    stripped_meta += stripped
    human = item["human_text"]
    ratio = len(common.syllables_in(text)) / max(len(common.syllables_in(human)), 1)
    failed = []
    if row.get("finish_reason") == "length":
        truncated += 1
        failed.append("truncated")
    if not text or not common.WORD.findall(text):
        failed.append("empty")
    else:
        if MP.surviving_meta(text):
            failed.append("meta")
        if clean_llm.REFUSAL.search(text[:240]):
            failed.append("refusal")
        if not MP.is_vietnamese(text):
            failed.append("non_vietnamese")
        if not MP.number_multiset_covered(text, human) or \
                FACT.number_extra(human, FACT.number_index(text)):
            failed.append("numbers")
        if MP.name_recall(text, human) < MIN_NAME_RECALL:
            failed.append("names")
        if not MIN_RATIO <= ratio <= MAX_RATIO:
            failed.append("ratio")
        if style == "outline" and not MP.BULLET_LINE.search(text):
            failed.append("no_bullets")
    if failed:
        dropped["total"] += 1
        dropped["by_style"][style] += 1
        dropped["by_register"][registry] += 1
        dropped["by_register_style"][f"{registry}/{style}"] += 1
        for reason in failed:
            bump(reason, style, registry)
        continue
    pairs.append({"id": item_id, "draft": text, "target": human, "register": registry,
                  "task": "expand", "style": style, "source": "skel-q32-repair"})
    kept_by_register[registry] += 1
    kept_by_style[style] += 1
    kept_by_both[f"{registry}/{style}"] += 1
    ratios[style].append(round(ratio, 4))
    ratios["all"].append(round(ratio, 4))

pairs.sort(key=lambda row: row["id"])
with (HERE / "pairs-prerepair.jsonl").open("w", encoding="utf-8") as handle:
    for pair in pairs:
        handle.write(json.dumps(pair, ensure_ascii=False) + "\n")

missing = len(items) - (len(raw) - unknown)
stats = {
    "input": {"candidates": len(items), "raw_rows": len(raw), "missing": missing,
              "unknown_ids": unknown, "truncated": truncated, "meta_stripped": stripped_meta},
    "drop_reasons": {reason: {"total": block["total"],
                              "by_style": dict(sorted(block["by_style"].items())),
                              "by_register": dict(sorted(block["by_register"].items()))}
                     for reason, block in sorted(reasons.items())},
    "dropped": {"total": dropped["total"],
                "by_style": dict(sorted(dropped["by_style"].items())),
                "by_register": dict(sorted(dropped["by_register"].items())),
                "by_register_style": dict(sorted(dropped["by_register_style"].items()))},
    "kept": {"total": len(pairs),
             "by_register": dict(sorted(kept_by_register.items())),
             "by_style": dict(sorted(kept_by_style.items())),
             "by_register_style": dict(sorted(kept_by_both.items()))},
    "median_ratio": {k: round(statistics.median(v), 4) if v else None for k, v in ratios.items()},
    "ratio_bounds": [MIN_RATIO, MAX_RATIO],
    "pairs_md5": hashlib.md5((HERE / "pairs-prerepair.jsonl").read_bytes()).hexdigest(),
}
(HERE / "repair-filter.json").write_text(json.dumps(stats, ensure_ascii=False, indent=1) + "\n",
                                         encoding="utf-8")
print(json.dumps({k: stats[k] for k in ("input", "dropped", "kept", "median_ratio")},
                 ensure_ascii=False, separators=(",", ":")))
print("drop reasons:", {r: b["total"] for r, b in sorted(stats["drop_reasons"].items())})
