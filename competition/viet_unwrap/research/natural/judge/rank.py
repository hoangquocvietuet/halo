#!/usr/bin/env python3
"""Rank race candidates against v3b from order-balanced judge verdicts.

    python3 research/natural/judge/rank.py --prompts research/natural/judge/prompts/rerank.jsonl \
        --raw research/natural/judge/raw-rerank-qwen3-6.jsonl
"""
import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import parse_pair as pp

HERE = Path(__file__).resolve().parent
NAT = HERE.parent
DEFAULT_ITEMS = NAT / "dev.jsonl"
V3B = "v3b"


def norm(text):
    return " ".join(text.split())


def wilson(k, n, z=1.96):
    if n == 0:
        return 0.0, 1.0
    p = k / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, centre - half), min(1.0, centre + half)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--raw", required=True)
    ap.add_argument("--items", default=str(DEFAULT_ITEMS))
    ap.add_argument("--gens-dir", default=str(NAT / "race" / "gens"))
    ap.add_argument("--v3b", default=str(NAT / "race" / "gens" / "v3b.jsonl"))
    ap.add_argument("--top", type=int, default=3)
    args = ap.parse_args()

    prompts = pp.load_jsonl(args.prompts)
    raw = {row["id"]: row for row in pp.load_jsonl(args.raw)}
    items = {row["id"]: row for row in pp.load_jsonl(args.items)}
    v3b = {row["id"]: row["output"] for row in pp.load_jsonl(args.v3b)}
    cands = list(dict.fromkeys(row["candidate"] for row in prompts))

    votes = defaultdict(lambda: defaultdict(dict))
    fails = defaultdict(int)
    for row in prompts:
        rec = raw.get(row["id"])
        verdict = None if rec is None else pp.verdict_of(rec.get("text") or "")
        if verdict is None:
            fails[row["candidate"]] += 1
            pick = None
        else:
            pick = row["systems"][verdict - 1]
        votes[row["candidate"]][row["item"]][row["order"]] = pick

    print(f"rows {len(prompts)} | candidates {len(cands)} | parse fails {sum(fails.values())}")
    print(f"{'candidate':<30} {'cand':>4} {'v3b':>4} {'flip':>5} {'ident':>5} "
          f"{'share':>6}  95% CI")
    res = {}
    for cand in cands:
        texts = {row["id"]: row["output"]
                 for row in pp.load_jsonl(Path(args.gens_dir) / f"{cand}.jsonl")}
        identical = sum(1 for i in items if i in texts and norm(texts[i]) == norm(v3b[i]))
        cw = vw = flips = missing = 0
        for orders in votes[cand].values():
            ab, ba = orders.get("ab"), orders.get("ba")
            if ab is None or ba is None:
                missing += 1
            elif ab == ba:
                if ab == cand:
                    cw += 1
                elif ab == V3B:
                    vw += 1
            else:
                flips += 1
        n = cw + vw
        lo, hi = wilson(cw, n)
        res[cand] = {"cand": cw, "v3b": vw, "flips": flips, "identical": identical,
                     "missing": missing, "n": n, "share": cw / n if n else 0.0,
                     "lo": lo, "hi": hi}
        print(f"{cand:<30} {cw:>4} {vw:>4} {flips:>5} {identical:>5} "
              f"{res[cand]['share']:>6.3f}  [{lo:.3f}, {hi:.3f}]")
        if missing:
            print(f"  missing verdicts on {missing} items, parse fails {fails[cand]}")

    ranked = sorted(res, key=lambda c: (res[c]["share"], res[c]["n"]), reverse=True)
    for cand in ranked[:args.top]:
        per = defaultdict(lambda: [0, 0])
        for item, orders in votes[cand].items():
            ab, ba = orders.get("ab"), orders.get("ba")
            if ab is None or ab != ba:
                continue
            reg = items[item]["register"]
            per[reg][0 if ab == cand else 1] += 1
        print(f"\n{cand} by register:")
        for reg in sorted(per):
            cw, vw = per[reg]
            n = cw + vw
            lo, hi = wilson(cw, n)
            print(f"  {reg:<15} n={n:<3} cand={cw:<3} v3b={vw:<3} "
                  f"share={cw / n if n else 0:.2f} [{lo:.2f}, {hi:.2f}]")


if __name__ == "__main__":
    main()
