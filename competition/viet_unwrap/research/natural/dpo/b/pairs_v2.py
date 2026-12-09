#!/usr/bin/env python3
"""Round-2 pairs: up to two per skeleton from the pool (9 candidates) and the v6-train skeletons.

Pair k keeps its own rejected candidate, taken in invention > drop > loop order, and the clean
candidate closest in word count to it; the second pair prefers a clean the first one did not use.
"""

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "modeb"))
sys.path.insert(0, str(HERE.parents[3]))
import classify as C  # noqa: E402
from prompt_b import build_messages_expand  # noqa: E402


def load(path):
    with Path(path).open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def dump(rows, path):
    with Path(path).open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def features_of(path, src):
    out = []
    for row in load(path):
        out.append({"id": row["id"], "k": row["k"], "src": src, "output": row["text"],
                    "finish_reason": row["finish_reason"]})
    return out


def two_pairs(group):
    if not group:
        return []
    skeletons = {g["draft"] for g in group}
    if len(skeletons) != 1:
        raise SystemExit(f"two skeletons under one id: {len(skeletons)}")
    skel = skeletons.pop()
    for g in group:
        g["feat"] = C.features(g["output"], skel, g["finish_reason"])
        g["words"] = g["feat"]["words"]
    cleans = sorted((g for g in group if g["feat"]["clean"]), key=lambda g: g["k"])
    bads = sorted((g for g in group if g["feat"]["bad"]),
                  key=lambda g: (g["feat"]["priority"], g["k"]))
    if not cleans:
        return []
    out, used = [], set()
    for rejected in bads[:2]:
        pool = [g for g in cleans if g["k"] not in used] or cleans
        chosen = min(pool, key=lambda g: (abs(g["words"] - rejected["words"]), g["k"]))
        used.add(chosen["k"])
        out.append((chosen, rejected))
    return out


def rates(rows):
    n = len(rows)
    if not n:
        return {"n": 0}
    return {
        "n": n,
        "invention_rate": sum(r["feat"]["has_invention"] for r in rows) / n,
        "number_invention_rate": sum(bool(r["feat"]["invention"]["numbers"]) for r in rows) / n,
        "name_invention_rate": sum(bool(r["feat"]["invention"]["names"]) for r in rows) / n,
        "quote_invention_rate": sum(bool(r["feat"]["invention"]["quotes"]) for r in rows) / n,
        "drop_rate": sum(r["feat"]["has_drop"] for r in rows) / n,
        "loop_rate": sum(r["feat"]["loop"] for r in rows) / n,
        "median_ratio": sorted(r["feat"]["ratio"] for r in rows)[n // 2],
        "clean_rate": sum(r["feat"]["clean"] for r in rows) / n,
        "bad_rate": sum(r["feat"]["bad"] for r in rows) / n,
    }


def main():
    items = [dict(row, src="pool") for row in load(HERE / "items.jsonl")]
    items += [dict(row, src="train") for row in load(HERE / "train-items.jsonl")]
    cands = features_of(HERE / "raw-gen.jsonl", "pool")
    cands += features_of(HERE / "extra-raw-gen.jsonl", "pool")
    cands += features_of(HERE / "train-raw-gen.jsonl", "train")

    by_id = defaultdict(list)
    skeletons = {row["id"]: row for row in items}
    for cand in cands:
        item = skeletons[cand["id"]]
        by_id[cand["id"]].append(dict(cand, draft=item["draft"]))
    missing = [cid for cid in skeletons if cid not in by_id]
    if missing:
        raise SystemExit(f"skeletons without candidates: {len(missing)}")

    pairs, kept_cands = [], []
    for row in items:
        group = by_id[row["id"]]
        for chosen, rejected in two_pairs(group):
            pairs.append({
                "src": row["src"],
                "prompt": build_messages_expand(row["register"], row["draft"]),
                "chosen": [{"role": "assistant", "content": chosen["output"]}],
                "rejected": [{"role": "assistant", "content": rejected["output"]}],
                "_id": row["id"], "_register": row["register"], "_style": row["style"],
            })
        kept_cands.extend(group)

    with (HERE / "pairs-v2.jsonl").open("w", encoding="utf-8") as handle:
        for row in pairs:
            handle.write(json.dumps({k: v for k, v in row.items() if not k.startswith("_")},
                                    ensure_ascii=False) + "\n")
    dump([{k: v for k, v in c.items() if k not in ("output", "draft")} for c in kept_cands],
         HERE / "cands-features-v2.jsonl")

    pool = [c for c in kept_cands if c["src"] == "pool"]
    train = [c for c in kept_cands if c["src"] == "train"]
    gap = (sum(len(C.words(p["chosen"][0]["content"])) for p in pairs)
           - sum(len(C.words(p["rejected"][0]["content"])) for p in pairs))
    chosen_words = [len(C.words(p["chosen"][0]["content"])) for p in pairs]
    rejected_words = [len(C.words(p["rejected"][0]["content"])) for p in pairs]
    stats = json.loads((HERE / "stats.json").read_text())
    stats["pairs"] = stats.get("pairs", 0)  # round 1, unchanged
    stats["pairs_v2"] = {
        "total": len(pairs),
        "by_src": dict(sorted(Counter(p["src"] for p in pairs).items())),
        "by_register": dict(sorted(Counter(p["_register"] for p in pairs).items())),
        "by_style": dict(sorted(Counter(p["_style"] for p in pairs).items())),
        "by_src_register": {f"{s}/{r}": n for (s, r), n in
                            sorted(Counter((p["src"], p["_register"]) for p in pairs).items())},
        "skeletons_with_pairs": len({p["_id"] for p in pairs}),
        "skeletons": {"pool": len([i for i in items if i["src"] == "pool"]),
                      "train": len([i for i in items if i["src"] == "train"])},
        "mean_chosen_words": sum(chosen_words) / len(pairs),
        "mean_rejected_words": sum(rejected_words) / len(pairs),
        "mean_words_gap": gap / len(pairs),
        "pairs_per_skeleton": dict(sorted(Counter(Counter(p["_id"] for p in pairs).values()).items())),
    }
    stats["train_skeletons"] = {"greedy": rates([c for c in train if c["k"] == 0]),
                                "samples": rates([c for c in train if c["k"] >= 1])}
    stats["pool_candidates_v2"] = {"greedy": rates([c for c in pool if c["k"] == 0]),
                                   "samples": rates([c for c in pool if c["k"] >= 1])}
    stats["candidates_v2"] = {"pool": len(pool), "train": len(train), "total": len(kept_cands)}
    stats["spend_v2"] = json.loads((HERE / "gen-log-v2.json").read_text())
    (HERE / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n",
                                     encoding="utf-8")
    print(json.dumps({k: stats[k] for k in ("pairs_v2", "train_skeletons", "candidates_v2")},
                     ensure_ascii=False, indent=1)[:2600])


if __name__ == "__main__":
    main()
