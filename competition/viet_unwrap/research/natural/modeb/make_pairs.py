#!/usr/bin/env python3
"""Clean the generated skeletons, filter them against the human text, write pairs.jsonl + report.json.

    .venv-research/bin/python research/natural/modeb/make_pairs.py

Every dropped row is counted under each rule it breaks, by style and register. Prints counts only,
never row text.
"""
import argparse
import hashlib
import json
import re
import statistics
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
NATURAL = HERE.parent
ROOT = NATURAL.parents[1]
for path in (ROOT, NATURAL, NATURAL / "diag", NATURAL / "race"):
    sys.path.insert(0, str(path))
import common  # noqa: E402
import build_items  # noqa: E402
import clean_llm  # noqa: E402
import factcheck_stats as FACT  # noqa: E402
from convert_edit import clean as clean_edit  # noqa: E402

MIN_RATIO = 0.20
MAX_RATIO = 0.75
MIN_NAME_RECALL = 0.8
STYLES = ("outline", "draft")

PREAMBLE_LINE = re.compile(
    r"^\s*(?:#{1,6}\s*)?(?:\*\*)?(?:dưới đây là|sau đây là|đây là|bản tóm tắt|tóm tắt|dàn ý|"
    r"bản rút gọn|outline|skeleton)\b[^.\n]{0,60}[:：]\s*(?:\*\*)?\s*$", re.I)
TITLE_ONLY = re.compile(r"^\s*(?:#{1,6}\s*\S[^\n]*|\*\*[^*\n]{1,80}\*\*|dàn ý|bản tóm tắt)\s*$", re.I)
BULLET_LINE = re.compile(r"^\s*(?:[-*+•]|\d+[.)])\s+\S", re.M)


def strip_meta(text):
    """Drop leading wrapper/title lines and trailing rules; returns (text, stripped)."""
    value = clean_edit(text)
    stripped = False
    for _ in range(2):
        lines = value.split("\n")
        while lines and not lines[0].strip():
            lines.pop(0)
        if lines and PREAMBLE_LINE.match(lines[0].strip()):
            optional = lines[0].strip()
            del lines[0]
            value = "\n".join(lines).strip()
            stripped = stripped or bool(optional)
            continue
        break
    lines = [line for line in value.split("\n") if not clean_llm.RULE.match(line)]
    return "\n".join(lines).strip(), stripped


def number_multiset_covered(draft, target):
    """Every human number, with multiplicity, is matched by a skeleton token or its digit groups."""
    pool = FACT.NUMBER.findall(common.nfc(draft))
    variants = [FACT.number_variants(tok) for tok in pool]
    groups = [set(re.findall(r"\d+", tok)) for tok in pool]
    used = [False] * len(pool)
    for tok in FACT.NUMBER.findall(common.nfc(target)):
        want = FACT.number_variants(tok)
        for index, candidate in enumerate(variants):
            if not used[index] and candidate & want:
                used[index] = True
                break
        else:
            pieces = set(re.findall(r"\d+", tok))
            # A range or a date is one fact even when the skeleton spaces it out.
            if any(sep in tok for sep in "-\u2013\u2014/") and pieces and all(
                    any(not used[i] and piece in groups[i] for i in range(len(pool)))
                    for piece in pieces):
                for piece in pieces:
                    for i in range(len(pool)):
                        if not used[i] and piece in groups[i]:
                            used[i] = True
                            break
                continue
            return False
    return True


def name_recall(draft, target):
    """Share of the human names the skeleton keeps; a bullet-initial name still counts as kept."""
    target_names = set(FACT.name_tokens(target))
    if not target_names:
        return 1.0
    present = set(FACT.name_tokens(draft))
    lowered = common.nfc(draft).lower()
    kept = sum(1 for name in target_names
               if name in present or re.search(rf"(?<!\w){re.escape(name)}(?!\w)", lowered))
    return kept / len(target_names)


def is_vietnamese(text):
    if common.SCRIPT_BAD.search(text):
        return False
    letters = clean_llm.LETTER.findall(text)
    if not letters:
        return False
    share = sum(1 for char in letters if char.lower() in clean_llm.DIACRITIC) / len(letters)
    return share >= clean_llm.MIN_DIACRITIC_SHARE


def surviving_meta(text):
    first = text.split("\n", 1)[0]
    if TITLE_ONLY.match(first):
        return True
    if clean_llm.REFUSAL.search(text[:240]):
        return False  # counted as refusal
    for pattern in (clean_llm.START_WRAP, clean_llm.OPENER, clean_llm.EXPLAIN, clean_llm.META_FREE,
                    common.PREAMBLE):
        if pattern.match(first):
            return True
    return False


def bump(counter, reason, style, registry):
    counter[reason]["total"] += 1
    counter[reason]["by_style"][style] += 1
    counter[reason]["by_register"][registry] += 1


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--items", type=Path, default=HERE / "items.jsonl")
    ap.add_argument("--raw", type=Path, default=HERE / "raw-qwen3-32b.jsonl")
    ap.add_argument("--out-dir", type=Path, default=HERE)
    args = ap.parse_args()
    items = {row["id"]: row for row in common.load_jsonl(args.items)}
    raw = {}
    for row in common.load_jsonl(args.raw):
        raw[str(row["id"])] = row
    reasons = defaultdict(lambda: {"total": 0, "by_style": Counter(), "by_register": Counter()})
    dropped = {"total": 0, "by_style": Counter(), "by_register": Counter(),
               "by_register_style": Counter()}
    kept_by_register, kept_by_style, kept_by_both = Counter(), Counter(), Counter()
    ratios = defaultdict(list)
    pairs, stripped_meta, truncated = [], 0, 0
    unknown = 0

    for item_id, row in raw.items():
        item = items.get(item_id)
        if item is None:
            unknown += 1
            continue
        style, registry = item["style"], item["register"]
        text, stripped = strip_meta(row.get("text") or "")
        stripped_meta += stripped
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
            if surviving_meta(text):
                failed.append("meta")
            if clean_llm.REFUSAL.search(text[:240]):
                failed.append("refusal")
            if not is_vietnamese(text):
                failed.append("non_vietnamese")
            if not number_multiset_covered(text, human) or \
                    FACT.number_extra(human, FACT.number_index(text)):
                failed.append("numbers")
            if name_recall(text, human) < MIN_NAME_RECALL:
                failed.append("names")
            if not MIN_RATIO <= ratio <= MAX_RATIO:
                failed.append("ratio")
            if style == "outline" and not BULLET_LINE.search(text):
                failed.append("no_bullets")
        if failed:
            dropped["total"] += 1
            dropped["by_style"][style] += 1
            dropped["by_register"][registry] += 1
            dropped["by_register_style"][f"{registry}/{style}"] += 1
            for reason in failed:
                bump(reasons, reason, style, registry)
            continue
        pairs.append({"id": item_id, "draft": text, "target": human, "register": registry,
                      "task": "expand", "style": style, "source": "skel-q32"})
        kept_by_register[registry] += 1
        kept_by_style[style] += 1
        kept_by_both[f"{registry}/{style}"] += 1
        ratios[style].append(round(ratio, 4))
        ratios["all"].append(round(ratio, 4))

    missing = len(items) - (len(raw) - unknown)
    out = args.out_dir / "pairs.jsonl"
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as handle:
        for pair in pairs:
            handle.write(json.dumps(pair, ensure_ascii=False) + "\n")
    digest = hashlib.md5(out.read_bytes()).hexdigest()

    def med(values):
        return round(statistics.median(values), 4) if values else None

    report = {
        "selection": build_items.selection()[1],
        "generated": {"prompts": len(items), "raw_rows": len(raw), "missing": missing,
                      "unknown_ids": unknown,
                      "truncated": truncated, "meta_stripped": stripped_meta},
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
        "median_ratio": {"outline": med(ratios["outline"]), "draft": med(ratios["draft"]),
                         "all": med(ratios["all"])},
        "ratio_bounds": [MIN_RATIO, MAX_RATIO],
        "min_name_recall": MIN_NAME_RECALL,
        "pairs": len(pairs),
        "pairs_md5": digest,
        "source": "skel-q32",
    }
    (args.out_dir / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                                      encoding="utf-8")

    print(f"prompts {len(items)} raw {len(raw)} missing {missing} unknown {unknown} "
          f"truncated {truncated}")
    print("drop reasons:", {reason: block["total"] for reason, block in sorted(reasons.items())})
    print("dropped", dropped["total"], "kept", len(pairs))
    print("kept by register:", dict(sorted(kept_by_register.items())))
    print("kept by style:", dict(sorted(kept_by_style.items())))
    print("kept register/style:", dict(sorted(kept_by_both.items())))
    print("median ratio:", report["median_ratio"], "md5", digest)


if __name__ == "__main__":
    main()
