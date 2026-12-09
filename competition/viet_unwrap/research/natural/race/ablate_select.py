#!/usr/bin/env python3
"""Ablate where best8-dsel's dev gain comes from: five cheap selection variants.

    python research/natural/race/ablate_select.py --out-dir research/natural/race/gens

Reuses select_best's gate (numbers, relaxed names, bge-m3 cos >= tau) and D_sel probabilities, so a
variant differs from best8-dsel only in which candidates it may pick. Emits one gens file per
variant, {id, output}, draft fallback included. Also re-derives best8-dsel and prints how far it
agrees with an existing gens file, as a self-check of the shared gate/probability path.
"""
import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
NAT = HERE.parent
ROOT = NAT.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(NAT))
import common  # noqa: E402
import select_best  # noqa: E402

VARIANTS = ("greedy-gate", "greedy-dsel", "first-pass", "best4-dsel", "best8-dsel+greedy")
CHECK = "best8-dsel"


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--samples", type=Path, default=NAT / "race/raw/v3b-k8-dev.jsonl")
    ap.add_argument("--items", type=Path, default=NAT / "dev.jsonl")
    ap.add_argument("--greedy", type=Path, default=HERE / "gens/v3b.jsonl")
    ap.add_argument("--scorer", type=Path, default=select_best.SCORER)
    ap.add_argument("--check-gens", type=Path, default=HERE / "gens/best8-dsel.jsonl")
    ap.add_argument("--out-dir", type=Path, default=HERE / "gens")
    return ap.parse_args(argv)


def load_gens(path):
    out = {}
    for row in common.load_jsonl(path):
        rid = str(row.get("id") or "")
        if rid:
            out[rid] = common.nfc(str(row.get("output") or "")).strip()
    return out


def main(argv=None):
    args = parse_args(argv)
    tau = select_best.load_tau(args.scorer)
    items = select_best.load_items(args.items, "draft")
    samples, total = select_best.load_samples(args.samples)
    greedy = load_gens(args.greedy)

    # One gate pass and one D_sel pass over every candidate any variant may use.
    texts, owners = [], []  # owners[k] = (item position, sample index or "greedy")
    for pos, item in enumerate(items):
        draft = item["draft"]
        for sample_index, text in samples.get(item["id"], []):
            if text and text != draft:
                texts.append(text)
                owners.append((pos, sample_index))
        g = greedy.get(item["id"], "")
        if g and g != draft:
            texts.append(g)
            owners.append((pos, "greedy"))
    checks = select_best.gate([items[pos]["draft"] for pos, _ in owners], texts, tau)
    probs = select_best.probabilities(texts, "dsel")
    p_draft = select_best.probabilities([item["draft"] for item in items], "dsel")
    ok, p, by_item = {}, {}, {}
    for (pos, key), (numbers_ok, names_ok, cos_ok), prob in zip(owners, checks, probs):
        ok[(pos, key)] = numbers_ok and names_ok and cos_ok
        p[(pos, key)] = float(prob)
        by_item.setdefault(pos, []).append(key)
    texts_of = {(pos, key): text for (pos, key), text in zip(owners, texts)}

    def text_for(pos, key):
        if key is None:
            return items[pos]["draft"]
        return texts_of[(pos, key)]

    def best_of(pos, keys):
        passing = [key for key in keys if ok.get((pos, key))]
        if not passing:
            return None
        # Lowest P(LLM) wins; ties keep sample order, greedy last so a sample is preferred.
        return min(passing, key=lambda key: (p[(pos, key)], 1 if key == "greedy" else 0,
                                             0 if key == "greedy" else key))

    plans = {}
    for pos, item in enumerate(items):
        keys = sorted((key for key in by_item.get(pos, []) if key != "greedy"))
        greedy_ok = ok.get((pos, "greedy"), False)
        plan = {}
        plan["greedy-gate"] = "greedy" if greedy_ok else next(
            (key for key in keys if ok[(pos, key)]), None)
        plan["greedy-dsel"] = "greedy" if greedy_ok else best_of(pos, keys)
        plan["first-pass"] = next((key for key in keys if ok[(pos, key)]), None)
        pick4 = best_of(pos, [key for key in keys if key <= 3])
        plan["best4-dsel"] = pick4 if pick4 is not None and p[(pos, pick4)] <= p_draft[pos] else None
        pick8 = best_of(pos, keys)
        plan[CHECK] = pick8 if pick8 is not None and p[(pos, pick8)] <= p_draft[pos] else None
        greedy_pool = keys + (["greedy"] if greedy_ok else [])
        pick9 = best_of(pos, greedy_pool)
        plan["best8-dsel+greedy"] = (
            pick9 if pick9 is not None and p[(pos, pick9)] <= p_draft[pos] else None)
        plans[item["id"]] = plan

    args.out_dir.mkdir(parents=True, exist_ok=True)
    counts = {}
    for name in VARIANTS:
        rows = [{"id": item["id"], "output": text_for(pos, plans[item["id"]][name])}
                for pos, item in enumerate(items)]
        path = args.out_dir / f"ablate-{name.replace('+', '-plus-')}.jsonl"
        with common.JsonlWriter(path) as writer:
            for row in rows:
                writer.write(row)
        counts[name] = sum(1 for row, item in zip(rows, items)
                           if row["output"] != item["draft"])
        print(f"{name}: {len(rows)} rows, non-draft {counts[name]} -> {path}")

    if args.check_gens.is_file():
        want = load_gens(args.check_gens)
        same = sum(1 for item in items
                   if text_for(items.index(item), plans[item["id"]][CHECK]) == want.get(item["id"]))
        print(f"self-check {CHECK}: {same}/{len(items)} identical to {args.check_gens}")
    print(f"items {len(items)}, samples {total}, candidates {len(texts)}, tau {tau:.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
