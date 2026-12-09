#!/usr/bin/env python3
"""Selective precision, ensembles and position bias from saved judge raws.

    python3 research/natural/judge/ensemble.py \
        --raw research/natural/judge/raw-qwen3-32b.jsonl \
        --raw research/natural/judge/raw-gpt-oss-120b.jsonl \
        --raw research/natural/judge/raw-glm-4-32b-0414.jsonl \
        --raw research/natural/judge/raw-qwen3-6-35b-a3b.jsonl
"""
import argparse
import re
from collections import Counter
from pathlib import Path

import parse_pair as pp

HERE = Path(__file__).resolve().parent
DEFAULT_PROMPTS = HERE / "prompts" / "judge-ab.jsonl"
V3B = "v3b"


def load_model(path, prompts):
    name = re.sub(r"^raw-", "", Path(path).stem)
    raw = {row["id"]: row for row in pp.load_jsonl(path)}
    votes, slots = {}, []
    for row in prompts:
        rec = raw.get(row["id"])
        verdict = None if rec is None else pp.verdict_of(rec.get("text") or "")
        if verdict is not None:
            slots.append(verdict)
        votes.setdefault(row["item"], {})[row["order"]] = (
            None if verdict is None else row["systems"][verdict - 1])
    slot1 = sum(1 for s in slots if s == 1) / len(slots) if slots else None
    return name, votes, slot1


def summarize(decided, gold):
    g = [i for i in gold if i in decided]
    yes = [i for i in g if decided[i]]
    ok = [i for i in yes if decided[i] == gold[i]]
    sw = [i for i in yes if decided[i] != V3B]
    swok = [i for i in sw if decided[i] == gold[i]]
    return {
        "n": len(g), "dec": len(yes),
        "cov": len(yes) / len(g) if g else 0.0,
        "ok": len(ok), "prec": len(ok) / len(yes) if yes else None,
        "sw_n": len(sw), "sw_ok": len(swok),
        "sw_prec": len(swok) / len(sw) if sw else None,
    }


def vote_list(by_model, item, names=None):
    votes = []
    for name, row in by_model.items():
        if names and name not in names:
            continue
        for order in ("ab", "ba"):
            pick = row["votes"].get(item, {}).get(order)
            if pick:
                votes.append(pick)
    return votes


def majority(votes):
    if not votes:
        return None
    pick, count = Counter(votes).most_common(1)[0]
    return pick if count * 2 > len(votes) else None


def at_least(votes, k):
    if not votes:
        return None
    pick, count = Counter(votes).most_common(1)[0]
    return pick if count >= k else None


def unanimous(votes):
    return votes[0] if votes and len(set(votes)) == 1 else None


def pct(x):
    return "n/a" if x is None else f"{x:.2f}"


def cell(st):
    cov = f"{st['cov']:.2f} ({st['dec']}/{st['n']})"
    prec = "n/a" if st["prec"] is None else f"{st['prec']:.2f} ({st['ok']}/{st['dec']})"
    sw = "n/a" if st["sw_prec"] is None else f"{st['sw_prec']:.2f} ({st['sw_ok']}/{st['sw_n']})"
    return cov, prec, sw


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--prompts", default=str(DEFAULT_PROMPTS))
    ap.add_argument("--raw", action="append", required=True)
    ap.add_argument("--key", default=pp.DEFAULT_KEY)
    ap.add_argument("--answers", action="append", default=None)
    args = ap.parse_args()

    prompts = pp.load_jsonl(args.prompts)
    gold, split = pp.opus_labels(pp.load_key(args.key), args.answers or pp.DEFAULT_ANSWERS)
    by_model, slots = {}, {}
    for path in args.raw:
        name, votes, slot1 = load_model(path, prompts)
        by_model[name] = {"votes": votes}
        slots[name] = slot1

    rows = []
    for name, row in by_model.items():
        decided = {i: (d["ab"] if d.get("ab") and d.get("ab") == d.get("ba") else None)
                   for i, d in row["votes"].items()}
        rows.append((name, summarize(decided, gold), slots[name], None))

    pair = [n for n in by_model if n.startswith("qwen3-6") or n.startswith("qwen3-32b")]
    rules = [
        ("ens-majority8", lambda i: majority(vote_list(by_model, i))),
        ("ens-q36+q32(3of4)", lambda i: at_least(vote_list(by_model, i, set(pair)), 3)),
        ("ens-unanimous8", lambda i: unanimous(vote_list(by_model, i))),
    ]
    for name, rule in rules:
        decided = {i: rule(i) for i in gold}
        rows.append((name, summarize(decided, gold), None, rule))

    print(f"b8=best8-dselx; gold {len(gold)}; votes/item: " +
          ", ".join(f"{n} {slot:+.2f}" if slot is not None else n for n, slot in slots.items()))
    print(f"{'row':<22} {'coverage':>14} {'precision':>16} {'switch-prec':>16} {'slot1':>6}")
    print("-" * 78)
    for name, st, slot1, rule in rows:
        cov, prec, sw = cell(st)
        slot = "  -" if slot1 is None else f"{slot1:.2f}"
        print(f"{name:<22} {cov:>14} {prec:>16} {sw:>16} {slot:>6}")
    print()
    order = [i for i in split]
    print("split opus: " + " | ".join(f"{i}={split[i][0]} vs {split[i][1]}" for i in order))
    for name, rule in rules:
        picks = " | ".join((rule(i) or "-") for i in order)
        print(f"  {name}: {picks}")


if __name__ == "__main__":
    main()
