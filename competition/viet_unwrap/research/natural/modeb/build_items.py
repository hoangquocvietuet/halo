#!/usr/bin/env python3
"""Build mode-B items and skeleton prompts: one human text per row, style by stable hash.

    .venv-research/bin/python research/natural/modeb/build_items.py

Writes items.jsonl and prompts.jsonl next to this file and prints counts only, never row text.
"""
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
NATURAL = HERE.parent
ROOT = NATURAL.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(NATURAL))
import common  # noqa: E402

CORPORA = (NATURAL / "llm-texts.jsonl", NATURAL / "llm-texts-polish2.jsonl")
DROP_SPLITS = frozenset({"dev", "holdout"})
MIN_SYLLABLES = 60
MAX_SYLLABLES = 600
REGISTER_CAP = 2000
TOTAL_CAP = 8000
STYLES = ("outline", "draft")

OUTLINE = """Compress the Vietnamese text below into a bare outline of its content.

Rules:
- Write the outline in Vietnamese.
- 3-6 bullet lines, each starting with "- " and at most 12 words.
- Neutral wording, the main ideas only. Cut every opinion, feeling, scene detail, example, aside and slang word.
- Keep every number, date, name, place and direct quote exactly as written in the source.
- The outline must be much shorter than the source, well under 60% of its length.
- Output only the bullet lines. No preamble, no explanation.
"""
DRAFT = """Rewrite the Vietnamese text below as one short neutral paragraph holding only its main ideas.

Rules:
- Write the paragraph in Vietnamese.
- Aim for about half the length of the source, never more than 60% of it.
- Keep every number, date, name, place and direct quote exactly as written in the source.
- Plain neutral wording. Cut every opinion, feeling, scene detail, example, aside and slang word.
- Add no fact, opinion or comment of your own.
- Output only the paragraph. No preamble, no explanation.
"""


def stable_key(*parts):
    return hashlib.md5("|".join(parts).encode("utf-8")).hexdigest()


def style_of(human_id):
    return STYLES[int(stable_key(human_id, "style")[:8], 16) % 2]


def load_pool():
    """One row per human_id, minus any id that also appears in a dev or holdout split."""
    rows, blocked = {}, set()
    for path in CORPORA:
        for row in common.load_jsonl(path):
            human_id = str(row.get("human_id") or "")
            if not human_id or not row.get("human_text"):
                continue
            if row.get("split") in DROP_SPLITS:
                blocked.add(human_id)
            rows.setdefault(human_id, row)
    return {hid: row for hid, row in rows.items() if hid not in blocked}, len(blocked)


def selection():
    """Pool, per-register funnel and the picked items; the one place the sample is defined."""
    pool, blocked = load_pool()
    before, after = Counter(), Counter()
    by_register = defaultdict(list)
    for human_id, row in pool.items():
        registry = row["register"]
        before[registry] += 1
        text = common.norm(row["human_text"])
        syllables = len(common.syllables_in(text))
        if not MIN_SYLLABLES <= syllables <= MAX_SYLLABLES:
            continue
        after[registry] += 1
        by_register[registry].append({
            "id": f"mb-{human_id}",
            "human_id": human_id,
            "register": registry,
            "split": row["split"],
            "style": style_of(human_id),
            "syllables": syllables,
            "human_text": text,
        })

    # Stable shuffle inside each register, then the per-register cap and a round-robin total cap.
    capped = {}
    for registry, items in by_register.items():
        items.sort(key=lambda item: stable_key("order", item["human_id"]))
        capped[registry] = items[:REGISTER_CAP]
    order = sorted(capped)
    picked, index = [], 0
    while len(picked) < TOTAL_CAP:
        added = False
        for registry in order:
            if index < len(capped[registry]) and len(picked) < TOTAL_CAP:
                picked.append(capped[registry][index])
                added = True
        if not added:
            break
        index += 1
    per_register = {
        registry: {"pool": before[registry], "eligible_60_600": after[registry],
                   "capped_2000": len(capped.get(registry, ())),
                   "items": sum(1 for item in picked if item["register"] == registry)}
        for registry in sorted(before)
    }
    counts = {"pool_unique_human_ids": len(pool), "blocked_dev_holdout_ids": blocked,
              "per_register": per_register, "items": len(picked),
              "styles": dict(sorted(Counter(item["style"] for item in picked).items()))}
    return picked, counts


def main():
    picked, counts = selection()
    items, prompts = [], []
    for item in picked:
        items.append({key: item[key] for key in
                      ("id", "human_id", "register", "split", "style", "syllables", "human_text")})
        body = OUTLINE if item["style"] == "outline" else DRAFT
        prompts.append({
            "id": item["id"],
            "split": "modeb",
            "style": item["style"],
            "register": item["register"],
            "messages": [
                {"role": "system", "content": "You are a meticulous Vietnamese editor."},
                {"role": "user", "content":
                    f"{body}\n<van-ban>\n{item['human_text']}\n</van-ban>\n"},
            ],
        })

    for name, rows in (("items.jsonl", items), ("prompts.jsonl", prompts)):
        with (HERE / name).open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"pool {counts['pool_unique_human_ids']} unique human ids, "
          f"{counts['blocked_dev_holdout_ids']} ids blocked by dev/holdout")
    print(f"{'register':16s} {'pool':>6s} {'in60-600syl':>13s} {'capped':>7s} {'items':>6s}")
    for registry, block in counts["per_register"].items():
        print(f"{registry:16s} {block['pool']:6d} {block['eligible_60_600']:13d} "
              f"{block['capped_2000']:7d} {block['items']:6d}")
    print(f"total {'':16s} {counts['pool_unique_human_ids']:6d} "
          f"{sum(b['eligible_60_600'] for b in counts['per_register'].values()):13d} "
          f"{sum(b['capped_2000'] for b in counts['per_register'].values()):7d} "
          f"{counts['items']:6d}")
    print("styles:", counts["styles"])


if __name__ == "__main__":
    main()
