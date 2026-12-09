#!/usr/bin/env python3
"""Write picked.jsonl, pairs.jsonl and stats.json for the DPO-a build.

    python3 research/natural/dpo/a/finalize.py --spend <usd> --wall-s <s>
"""
import argparse
import difflib
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "research" / "natural" / "judge"))

import common  # noqa: E402
import parse_pair  # noqa: E402
import prompt  # noqa: E402


def load(path):
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def norm(text):
    return " ".join((text or "").split())


def fidelity(draft, out):
    return common.numbers(out) == common.numbers(draft) and common.names(out) == common.names(draft)


def words(text):
    return len(norm(text).split())


def row(item, chosen, rejected, src):
    return {"prompt": [{"role": "user", "content": prompt.build_user(item["register"], item["draft"])}],
            "chosen": [{"role": "assistant", "content": chosen}],
            "rejected": [{"role": "assistant", "content": rejected}],
            "src": src}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spend", type=float, default=None)
    ap.add_argument("--wall-s", type=float, default=None)
    args = ap.parse_args()

    items = {row["id"]: row for row in load(HERE / "items.jsonl")}
    keeps = {row["id"]: row for row in load(HERE / "keep-items.jsonl")}
    greedy = {r["id"]: r["output"] for r in load(HERE / "greedy.jsonl")}
    samples = load(HERE / "samples.jsonl")
    picked = {r["id"]: r["output"] for r in load(HERE / "picked-gens.jsonl")}
    cands = {r["id"]: r for r in load(HERE / "candidates.jsonl")}
    keep_greedy = {r["id"]: r["output"] for r in load(HERE / "keep-greedy.jsonl")}
    keep_samples = {}
    for row in load(HERE / "keep-samples.jsonl"):
        keep_samples.setdefault(row["id"], []).append(row)

    # picked.jsonl with the source of each pick
    picked_rows, sources = [], Counter()
    for rid, item in items.items():
        out = picked[rid]
        key = norm(out)
        source = "greedy"
        for cand in cands[rid]["alternatives"]:
            if norm(cand["text"]) == key:
                source = "greedy" if cand["alt"] == "greedy" else f"sample-{cand['alt'][1:]}"
                break
        sources["greedy" if source == "greedy" else "sample"] += 1
        picked_rows.append({"id": rid, "output": out, "source": source})
    with (HERE / "picked.jsonl").open("w", encoding="utf-8") as handle:
        for row in picked_rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    pairs, dropped = [], 0
    by_src, by_reg = Counter(), Counter()
    for rid, item in items.items():
        chosen, rejected = picked[rid], greedy[rid]
        if norm(chosen) == norm(rejected):
            dropped += 1
            continue
        pairs.append(row(item, chosen, rejected, "switch"))
        by_src["switch"] += 1
        by_reg[item["register"]] += 1

    keep_stats = {"skipped_identical": 0, "greedy_rejected": 0, "sample_rejected": 0}
    for rid, item in keeps.items():
        draft = item["draft"]
        target = norm(draft)
        cand = keep_greedy.get(rid, "")
        if norm(cand) == target:
            cand = ""
            best = None
            for sample in keep_samples.get(rid, []):
                score = difflib.SequenceMatcher(None, norm(draft).split(),
                                                norm(sample["text"]).split()).ratio()
                if norm(sample["text"]) != target and (best is None or score < best[0]):
                    best = (score, sample["text"])
            if best is None:
                keep_stats["skipped_identical"] += 1
                continue
            cand = best[1]
            keep_stats["sample_rejected"] += 1
        else:
            keep_stats["greedy_rejected"] += 1
        if norm(cand) == target:
            keep_stats["skipped_identical"] += 1
            continue
        pairs.append(row(item, draft, cand, "keep"))
        by_src["keep"] += 1
        by_reg[item["register"]] += 1

    with (HERE / "pairs.jsonl").open("w", encoding="utf-8") as handle:
        for pair in pairs:
            handle.write(json.dumps(pair, ensure_ascii=False) + "\n")

    judged = load(HERE / "round1.out.jsonl")
    verdicts = {}
    parsed = 0
    for entry in judged:
        verdict = parse_pair.verdict_of(str(entry.get("text") or ""))
        parsed += int(verdict is not None)
        item_id, alt, order = entry["id"].split("|")
        if verdict is not None:
            verdicts.setdefault((item_id, alt), {})[order] = verdict
    consistent = sum(1 for d in verdicts.values() if len(d) == 2 and d["ab"] != d["ba"])
    sample_favored = sum(1 for d in verdicts.values() if len(d) == 2 and d["ab"] == 2)

    gate_greedy = sum(1 for rid, item in items.items() if fidelity(item["draft"], greedy[rid]))
    gate_sample = [fidelity(items[r["id"]]["draft"], r["text"]) for r in samples]
    jpass = {"greedy": 0, "greedy_n": 0, "sample": 0, "sample_n": 0}
    for rid, row_ in cands.items():
        jpass["greedy_n"] += 1
        jpass["greedy"] += int(bool(row_["greedy"]["pass"]))
        for cand in row_["alternatives"]:
            jpass["sample_n"] += 1
            jpass["sample"] += int(bool(cand["pass"]))

    switched = sum(1 for r in picked_rows if r["source"] != "greedy")
    stats = {
        "pool": json.loads((HERE / "pool.json").read_text(encoding="utf-8")),
        "items": len(items), "keep_items": len(keeps),
        "greedy_rows": len(greedy), "samples_rows": len(samples),
        "greedy_empty": sum(1 for v in greedy.values() if not v.strip()),
        "fidelity": {"greedy_pass": gate_greedy, "greedy_n": len(items),
                     "sample_pass": sum(gate_sample), "sample_n": len(gate_sample)},
        "jbest_gate": jpass,
        "judge": {"rows": len(judged), "parse_rate": parsed / max(len(judged), 1),
                  "alternatives": len(verdicts), "consistent": consistent,
                  "agreement": consistent / max(len(verdicts), 1),
                  "sample_favored_both": sample_favored},
        "switched": switched, "switch_rate": switched / max(len(items), 1),
        "sources": dict(sorted(sources.items())),
        "pairs": {"total": len(pairs), "by_src": dict(sorted(by_src.items())),
                  "by_register": dict(sorted(by_reg.items())), "dropped_equal": dropped,
                  "keep": keep_stats},
        "mean_words": {
            "chosen": sum(words(p["chosen"][0]["content"]) for p in pairs) / max(len(pairs), 1),
            "rejected": sum(words(p["rejected"][0]["content"]) for p in pairs) / max(len(pairs), 1),
            "switch_chosen": sum(words(p["chosen"][0]["content"]) for p in pairs if p["src"] == "switch") / max(1, by_src["switch"]),
            "switch_rejected": sum(words(p["rejected"][0]["content"]) for p in pairs if p["src"] == "switch") / max(1, by_src["switch"]),
            "keep_chosen": sum(words(p["chosen"][0]["content"]) for p in pairs if p["src"] == "keep") / max(1, by_src["keep"]),
            "keep_rejected": sum(words(p["rejected"][0]["content"]) for p in pairs if p["src"] == "keep") / max(1, by_src["keep"]),
        },
        "spend_usd": args.spend, "wall_s": args.wall_s,
    }
    (HERE / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    sys.exit(main())
