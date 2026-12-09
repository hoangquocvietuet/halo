#!/usr/bin/env python3
"""Fold the judge verdicts into picked.jsonl and report.json.

    python3 research/natural/dpo/audit/finalize.py --spend <usd> --wall-s <s>

picked.jsonl is {id, output, source: greedy|sample-k}; the source comes from the candidate whose
text matches the picked output in candidates.jsonl.
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT))

import common  # noqa: E402
sys.path.insert(0, str(HERE.parent.parent / "judge"))
import parse_pair  # noqa: E402


def load(path):
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def norm(text):
    return " ".join((text or "").split())


def fidelity(draft, out):
    return common.numbers(out) == common.numbers(draft) and common.names(out) == common.names(draft)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spend", type=float, default=None)
    ap.add_argument("--wall-s", type=float, default=None)
    args = ap.parse_args()

    items = load(HERE / "items.jsonl")
    greedy = {r["id"]: r["output"] for r in load(HERE / "greedy.jsonl")}
    samples = load(HERE / "samples.jsonl")
    picked = {r["id"]: r["output"] for r in load(HERE / "picked-gens.jsonl")}
    cands = {r["id"]: r for r in load(HERE / "candidates.jsonl")}

    draft = {row["id"]: row["draft"] for row in items}
    gate_greedy = sum(1 for rid in draft if fidelity(draft[rid], greedy[rid]))
    gate_sample = [fidelity(draft[r["id"]], r["text"]) for r in samples]

    rows = []
    sources = Counter()
    for row in items:
        rid = row["id"]
        out = picked[rid]
        key = norm(out)
        source = "greedy"
        for cand in cands[rid]["alternatives"]:
            if norm(cand["text"]) == key:
                source = "greedy" if cand["alt"] == "greedy" else f"sample-{cand['alt'][1:]}"
                break
        sources["greedy" if source == "greedy" else "sample"] += 1
        rows.append({"id": rid, "output": out, "source": source})
    with (HERE / "picked.jsonl").open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    judged = load(HERE / "round1.out.jsonl")
    parsed = [parse_pair.verdict_of(str(r.get("text") or "")) for r in judged]
    sides = {}
    for row, verdict in zip(judged, parsed):
        item, alt, order = row["id"].split("|")
        if verdict is not None:
            sides.setdefault((item, alt), {})[order] = verdict
    # ab puts greedy first, ba puts the sample first: the same rewrite winning both orders
    # means the verdict numbers differ (1 vs 2).
    consistent = sum(1 for d in sides.values() if len(d) == 2 and d["ab"] != d["ba"])

    switches = sum(1 for row in rows if row["source"] != "greedy")
    jpass = {"greedy": 0, "sample": 0, "greedy_n": 0, "sample_n": 0}
    for rid, row in cands.items():
        g = row["greedy"]
        jpass["greedy_n"] += 1
        jpass["greedy"] += int(bool(g["pass"]))
        for cand in row["alternatives"]:
            jpass["sample_n"] += 1
            jpass["sample"] += int(bool(cand["pass"]))

    report = {
        "pool": json.loads((HERE / "pool.json").read_text(encoding="utf-8")),
        "items": len(items),
        "greedy_rows": len(greedy),
        "greedy_empty": sum(1 for v in greedy.values() if not v.strip()),
        "picked_rows": len(rows),
        "picked_empty": sum(1 for row in rows if not row["output"].strip()),
        "samples_rows": len(samples),
        "fidelity": {"greedy_pass": gate_greedy, "greedy_n": len(draft),
                     "sample_pass": sum(gate_sample), "sample_n": len(gate_sample),
                     "greedy_rate": gate_greedy / max(len(draft), 1),
                     "sample_rate": sum(gate_sample) / max(len(gate_sample), 1)},
        "jbest_gate": {"greedy_pass": jpass["greedy"], "greedy_n": jpass["greedy_n"],
                       "sample_pass": jpass["sample"], "sample_n": jpass["sample_n"]},
        "judge": {"rows": len(judged), "parsed": sum(1 for v in parsed if v is not None),
                  "parse_rate": sum(1 for v in parsed if v is not None) / max(len(judged), 1),
                  "alternatives_both_orders": len(sides), "consistent": consistent,
                  "consistent_rate": consistent / max(len(sides), 1)},
        "sources": dict(sorted(sources.items())),
        "switched": switches,
        "switch_rate": switches / max(len(rows), 1),
        "spend_usd": args.spend,
        "wall_s": args.wall_s,
    }
    (HERE / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n",
                                      encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    sys.exit(main())
