#!/usr/bin/env python3
"""Build the mode-B holdout pool: unused holdout-pool human items, 60-600 syllables, 5 registers.

    .venv-research/bin/python research/natural/modeb/holdout/build_pool.py
    .venv-research/bin/python research/natural/modeb/holdout/build_pool.py \
        --quotas bao:6,blog:4,ke:2 --skip-existing --out-suffix -extra

Reuses make_prompts.gather for the human pool and build_items for style/prompt shape.
Writes items.jsonl and prompts.jsonl under this directory; prints counts only, never row text.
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
import make_prompts  # noqa: E402
import build_items  # noqa: E402

SEED = 13
REGISTERS = ("bao", "blog", "forum", "ke", "social-post")
MIN_SYLLABLES = 60
MAX_SYLLABLES = 600
PER_REGISTER = 22


def load_ids(path):
    return {row.get("human_id") or row.get("id")
            for row in common.load_jsonl(path)}


def order_key(human_id):
    return hashlib.md5(("modeb-holdout|" + human_id).encode("utf-8")).hexdigest()


def parse_quotas(value):
    quotas = {}
    for part in value.split(","):
        if ":" in part:
            name, count = part.split(":", 1)
            quotas[name.strip()] = int(count)
    return quotas


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quotas", default="", help="register:count list, default 22 each")
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--out-suffix", default="")
    args = parser.parse_args()
    quotas = parse_quotas(args.quotas)

    guard = make_prompts.PoolGuard(ROOT / "data" / "eval-pool.jsonl")
    items, dropped = make_prompts.gather(guard)
    for item in items:
        item["split"] = make_prompts.split_of(item["base"], SEED)
    pool = [item for item in items if item["split"] == "holdout"]

    used = load_ids(NATURAL / "holdout2" / "used.jsonl")
    used |= {row["human_id"] for row in common.load_jsonl(NATURAL / "holdout2" / "prompts.jsonl")}
    used |= {row["human_id"] for row in common.load_jsonl(NATURAL / "modeb" / "items.jsonl")}
    used |= load_ids(NATURAL / "prompts.jsonl")
    if args.skip_existing:
        for path in HERE.glob("items*.jsonl"):
            used |= {row["human_id"] for row in common.load_jsonl(path)}
    pool = [item for item in pool if item["id"] not in used]

    available, eligible = Counter(), defaultdict(list)
    for item in pool:
        registry = item["register"]
        if registry not in REGISTERS:
            continue
        available[registry] += 1
        syllables = len(common.syllables_in(common.norm(item["text"])))
        if MIN_SYLLABLES <= syllables <= MAX_SYLLABLES:
            eligible[registry].append((syllables, item))

    picked = []
    for registry in REGISTERS:
        rows = sorted(eligible[registry], key=lambda pair: order_key(pair[1]["id"]))
        picked.extend((syllables, item) for syllables, item in rows[:quotas.get(registry, PER_REGISTER)])

    items_out, prompts_out = [], []
    for syllables, item in picked:
        human_id = item["id"]
        style = build_items.style_of(human_id)
        row_id = f"mbh-{human_id}"
        items_out.append({"id": row_id, "human_id": human_id, "register": item["register"],
                          "split": "modeb-holdout", "style": style,
                          "syllables": syllables, "human_text": item["text"]})
        body = build_items.OUTLINE if style == "outline" else build_items.DRAFT
        prompts_out.append({
            "id": row_id, "split": "modeb-holdout", "style": style,
            "register": item["register"],
            "messages": [
                {"role": "system", "content": "You are a meticulous Vietnamese editor."},
                {"role": "user", "content": f"{body}\n<van-ban>\n{item['text']}\n</van-ban>\n"},
            ],
        })

    for name, rows in ((f"items{args.out_suffix}.jsonl", items_out),
                       (f"prompts{args.out_suffix}.jsonl", prompts_out)):
        with (HERE / name).open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    print("holdout pool after exclusions:", len(pool))
    for registry in REGISTERS:
        print(f"  {registry}: available {available[registry]}, eligible60-600 {len(eligible[registry])}, "
              f"picked {sum(1 for _, it in picked if it['register'] == registry)}")
    print("picked", len(items_out), "styles:", dict(sorted(Counter(r['style'] for r in items_out).items())))
    print("dropped human rows:", dict(dropped))


if __name__ == "__main__":
    main()
