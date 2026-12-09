#!/usr/bin/env python3
"""Judge-free mode-B preference pairs: a clean expansion beats one that invents or drops facts.

A candidate is clean when it adds no number, name or quote that its skeleton lacks, keeps every
skeleton number and name, is at least 1.1x the skeleton's word count and does not loop. Pairs keep
one such clean candidate as `chosen` and a fact-inventing, fact-dropping or looping one as
`rejected`, closest in length to each other.
"""

import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(HERE.parents[1] / "modeb"))
sys.path.insert(0, str(ROOT))
from prompt_b import build_messages_expand  # noqa: E402
from common import names, norm, numbers  # noqa: E402

QUOTE = re.compile(r'[“"]([^”"]{1,400})[”"]')
MIN_RATIO = 1.1
NGRAM = 8
REPEAT = 3
RATE_PER_GPU_HOUR = 3.30  # Modal H100 list price, USD


def load(path):
    with Path(path).open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def words(text):
    return norm(text).split()


def quoted(text):
    return [norm(m.group(1)) for m in QUOTE.finditer(text) if len(words(m.group(1))) >= 4]


def looped(text, finish_reason):
    if finish_reason == "length":
        return True
    tokens = [w.lower() for w in words(text)]
    counts = Counter(tuple(tokens[i:i + NGRAM]) for i in range(len(tokens) - NGRAM + 1))
    return any(count >= REPEAT for count in counts.values())


def features(out, skel, finish_reason):
    out_low, skel_low = norm(out).lower(), norm(skel).lower()
    inv_numbers = numbers(out) - numbers(skel)
    inv_names = names(out) - names(skel)
    inv_quotes = [q for q in quoted(out) if q.lower() not in skel_low]
    drop_numbers = numbers(skel) - numbers(out)
    drop_names = names(skel) - names(out)
    wc_out, wc_skel = len(words(out)), len(words(skel))
    loop = looped(out, finish_reason)
    invention = {"numbers": sorted(inv_numbers), "names": sorted(inv_names), "quotes": inv_quotes}
    drop = {"numbers": sorted(drop_numbers), "names": sorted(drop_names)}
    return {
        "k": None,
        "words": wc_out,
        "ratio": wc_out / wc_skel if wc_skel else 0.0,
        "invention": invention,
        "drop": drop,
        "loop": loop,
        "has_invention": any(invention.values()),
        "has_drop": any(drop.values()),
        "clean": not any(invention.values()) and not any(drop.values()) and not loop
                 and wc_out / wc_skel >= MIN_RATIO if wc_skel else False,
        "bad": any(invention.values()) or any(drop.values()) or loop,
        "priority": 0 if any(invention.values()) else 1 if any(drop.values()) else 2 if loop else 3,
    }


def rates(rows):
    n = len(rows)
    return {
        "n": n,
        "invention_rate": sum(r["has_invention"] for r in rows) / n,
        "number_invention_rate": sum(bool(r["invention"]["numbers"]) for r in rows) / n,
        "name_invention_rate": sum(bool(r["invention"]["names"]) for r in rows) / n,
        "quote_invention_rate": sum(bool(r["invention"]["quotes"]) for r in rows) / n,
        "drop_rate": sum(r["has_drop"] for r in rows) / n,
        "loop_rate": sum(r["loop"] for r in rows) / n,
        "median_ratio": sorted(r["ratio"] for r in rows)[n // 2] if n else 0.0,
        "clean_rate": sum(r["clean"] for r in rows) / n,
        "bad_rate": sum(r["bad"] for r in rows) / n,
    }


def main():
    items = load(HERE / "items.jsonl")
    by_id = {row["id"]: row for row in items}
    raw = load(HERE / "raw-gen.jsonl")
    if len(raw) != len(items) * 5:
        raise SystemExit(f"raw rows {len(raw)} != items {len(items)} x 5")

    cands, feats = [], []
    per_item = defaultdict(list)
    for row in raw:
        item = by_id[row["id"]]
        cands.append({"id": row["id"], "k": row["k"], "output": row["text"],
                      "finish_reason": row["finish_reason"]})
        feat = features(row["text"], item["draft"], row["finish_reason"])
        feat.update(id=row["id"], k=row["k"], words_out=feat["words"])
        feats.append(feat)
        per_item[row["id"]].append((row["k"], feat, row["text"]))
    with (HERE / "cands.jsonl").open("w", encoding="utf-8") as handle:
        for row in sorted(cands, key=lambda r: (r["id"], r["k"])):
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    with (HERE / "cands-features.jsonl").open("w", encoding="utf-8") as handle:
        for row in feats:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    pairs = []
    for row in items:
        group = per_item[row["id"]]
        clean = [g for g in group if g[1]["clean"]]
        bad = [g for g in group if g[1]["bad"]]
        if not clean or not bad:
            continue
        _, _, rej_text = min(bad, key=lambda g: (g[1]["priority"], g[0]))
        rej_words = len(words(rej_text))
        _, _, cho_text = min(clean, key=lambda g: (abs(g[1]["words"] - rej_words), g[0]))
        prompt = build_messages_expand(row["register"], row["draft"])
        pairs.append({
            "prompt": prompt,
            "chosen": [{"role": "assistant", "content": cho_text}],
            "rejected": [{"role": "assistant", "content": rej_text}],
            "_id": row["id"], "_register": row["register"], "_style": row["style"],
        })
    with (HERE / "pairs.jsonl").open("w", encoding="utf-8") as handle:
        for row in pairs:
            handle.write(json.dumps({k: v for k, v in row.items() if not k.startswith("_")},
                                    ensure_ascii=False) + "\n")

    greedy = [f for f in feats if f["k"] == 0]
    samples = [f for f in feats if f["k"] >= 1]
    chosen_words = [len(words(p["chosen"][0]["content"])) for p in pairs]
    rejected_words = [len(words(p["rejected"][0]["content"])) for p in pairs]
    spend = json.loads((HERE / "gen-log.json").read_text()) if (HERE / "gen-log.json").exists() else {}
    stats = {
        "pool": len(items),
        "candidates": len(cands),
        "greedy": rates(greedy),
        "samples": rates(samples),
        "pairs": len(pairs),
        "pairs_by_register": dict(sorted(Counter(p["_register"] for p in pairs).items())),
        "pairs_by_style": dict(sorted(Counter(p["_style"] for p in pairs).items())),
        "pairs_by_register_style": {f"{k[0]}/{k[1]}": v for k, v in
                                    sorted(Counter((p["_register"], p["_style"]) for p in pairs).items())},
        "mean_chosen_words": sum(chosen_words) / len(chosen_words) if pairs else 0.0,
        "mean_rejected_words": sum(rejected_words) / len(rejected_words) if pairs else 0.0,
        "mean_words_gap": (sum(chosen_words) - sum(rejected_words)) / len(pairs) if pairs else 0.0,
        "spend": spend,
    }
    (HERE / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n",
                                     encoding="utf-8")
    print(json.dumps({k: stats[k] for k in ("pool", "candidates", "pairs", "greedy", "samples",
                                            "mean_chosen_words", "mean_rejected_words")},
                     ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
