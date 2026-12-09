#!/usr/bin/env python3
"""Score open-weight pairwise judges against the Opus gold labels.

    python3 research/natural/judge/parse_pair.py \
        --prompts research/natural/judge/prompts/judge-ab.jsonl \
        --raw research/natural/judge/raw-qwen3-32b.jsonl
"""
import argparse
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
DEFAULT_PROMPTS = HERE / "prompts" / "judge-ab.jsonl"
DEFAULT_ITEMS = ROOT / "research" / "natural" / "dev.jsonl"
DEFAULT_A = ROOT / "research" / "natural" / "race" / "gens" / "v3b.jsonl"
DEFAULT_B = ROOT / "research" / "natural" / "race" / "gens" / "best8-dselx.jsonl"
DEFAULT_KEY = "/tmp/natural-judge/sheet1.key.json"
DEFAULT_ANSWERS = ["/tmp/natural-judge/answers-a.txt", "/tmp/natural-judge/answers-b.txt"]

THINK = re.compile(r"<think\b[^>]*>.*?</think\s*>", re.S)
SPECIAL = re.compile(r"<\|[^|>]*\|>")
HARMONY_FINAL = re.compile(r"<\|channel\|>final<\|message\|>")
ASSISTANT_FINAL = re.compile(r"assistant.?final", re.I)
VERDICT = re.compile(r"VERDICT\s*:\s*([12])", re.I)
WORD = re.compile(r"\w+")


def load_jsonl(path):
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def clean(text):
    text = THINK.sub("", text or "")
    if HARMONY_FINAL.search(text):
        text = HARMONY_FINAL.split(text)[-1]
    marks = list(ASSISTANT_FINAL.finditer(text))
    if marks:
        text = text[marks[-1].end():]
    return SPECIAL.sub("", text)


def verdict_of(text):
    hits = VERDICT.findall(clean(text))
    return int(hits[-1]) if hits else None


def load_key(path):
    with open(path, encoding="utf-8") as handle:
        return {int(k): v for k, v in json.load(handle).items()}


def load_overall(path):
    out = {}
    for line in open(path, encoding="utf-8"):
        m = re.match(r"\s*(\d+)\s*\|", line)
        o = re.search(r"overall\s*[:=]\s*([ABab=])", line)
        if m and o:
            out[int(m.group(1))] = o.group(1).upper()
    return out


def opus_labels(key, answers):
    picks = [load_overall(path) for path in answers]
    gold, split = {}, {}
    for k, entry in key.items():
        vals = [p.get(k) for p in picks]
        if any(v is None for v in vals):
            continue
        if len(set(vals)) == 1 and vals[0] != "=":
            gold[entry["id"]] = entry[vals[0]]
        else:
            split[entry["id"]] = [entry[v] if v != "=" else "=" for v in vals]
    return gold, split


def lev(a, b):
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def evaluate(prompts, raw_path, gold, split, v3b_name):
    raw = {}
    for row in load_jsonl(raw_path):
        raw.setdefault(row["id"], row)
    picks, fails = {}, []
    trunc = 0
    for row in prompts:
        rec = raw.get(row["id"])
        if rec is not None and rec.get("finish_reason") == "length":
            trunc += 1
        verdict = None if rec is None else verdict_of(rec.get("text") or rec.get("output") or "")
        if verdict is None:
            fails.append(row["id"])
        picks.setdefault(row["item"], {})[row["order"]] = (
            None if verdict is None else row["systems"][verdict - 1])
    orders = sorted({order for d in picks.values() for order in d})
    consistent = [i for i, d in picks.items()
                  if len(orders) > 1 and all(d.get(o) is not None for o in orders)
                  and len({d[o] for o in orders}) == 1]
    g = [i for i in picks if i in gold]
    cc = sum(1 for i in consistent if i in gold and picks[i][orders[0]] == gold[i])
    soft = sum(sum(0.5 for o in orders if picks[i].get(o) == gold[i]) for i in g)
    lenient = sum(1 for i in g if any(picks[i].get(o) == gold[i] for o in orders))
    decided = [p for d in picks.values() for p in d.values() if p]
    v3b = sum(1 for p in decided if p == v3b_name)
    return {
        "rows": len(prompts), "fail": len(fails), "trunc": trunc,
        "n_items": len(picks), "consistent": len(consistent), "n_gold": len(g),
        "cc": cc, "soft": float(soft), "lenient": lenient,
        "v3b": v3b, "decided": len(decided),
        "share": v3b / len(decided) if decided else 0.0,
        "picks": picks, "split_picks": [i for i in picks if i in split],
    }


def baseline_tables(prompts, items_path, a_path, b_path):
    items = {row["id"]: row for row in load_jsonl(items_path)}
    text_a = {row["id"]: row["output"] for row in load_jsonl(a_path)}
    text_b = {row["id"]: row["output"] for row in load_jsonl(b_path)}
    names = None
    for row in prompts:
        if row["order"] == "ab":
            names = row["systems"]
            break
    if names is None:
        return []
    name_a, name_b = names
    ids = sorted({row["item"] for row in prompts})
    longer, edist = {}, {}
    for i in ids:
        original, ta, tb = items[i]["draft"], text_a[i], text_b[i]
        longer[i] = "=" if len(ta) == len(tb) else (name_a if len(ta) > len(tb) else name_b)
        org_words = WORD.findall(original.lower())
        da = lev(org_words, WORD.findall(ta.lower()))
        db = lev(org_words, WORD.findall(tb.lower()))
        edist[i] = "=" if da == db else (name_a if da > db else name_b)
    return [("baseline-longer", longer, ids), ("baseline-editdist", edist, ids)]


def baseline_stats(picks, ids, gold, split, v3b_name):
    g = [i for i in ids if i in gold]
    cc = sum(1 for i in g if picks[i] == gold[i])
    decided = [picks[i] for i in ids if picks[i]]
    v3b = sum(1 for p in decided if p == v3b_name)
    return {
        "rows": len(ids), "fail": 0, "trunc": 0, "n_items": len(ids),
        "consistent": len(ids), "n_gold": len(g), "cc": cc, "soft": float(cc),
        "lenient": cc, "v3b": v3b, "decided": len(decided),
        "share": v3b / len(decided) if decided else 0.0,
        "picks": {i: {"ab": picks[i], "ba": picks[i]} for i in ids},
        "split_picks": [i for i in ids if i in split],
    }


def print_row(name, st):
    consist = f"{st['consistent']}/{st['n_items']}"
    cc = f"{st['cc']}/{st['n_gold']}"
    share = f"{st['share']:.2f} ({st['v3b']}/{st['decided']})"
    print(f"{name:<28} {st['fail']:>5} {consist:>12} {cc:>12} {st['soft']:>8.1f} {share:>16}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--prompts", default=str(DEFAULT_PROMPTS))
    ap.add_argument("--raw", action="append", default=[])
    ap.add_argument("--key", default=DEFAULT_KEY)
    ap.add_argument("--answers", action="append", default=None)
    ap.add_argument("--items", default=str(DEFAULT_ITEMS))
    ap.add_argument("--a", default=str(DEFAULT_A))
    ap.add_argument("--b", default=str(DEFAULT_B))
    ap.add_argument("--v3b-name", default="v3b")
    ap.add_argument("--json", default="")
    args = ap.parse_args()

    prompts = load_jsonl(args.prompts)
    answers = args.answers or DEFAULT_ANSWERS
    key = load_key(args.key)
    gold, split = opus_labels(key, answers)
    n_items = len({row["item"] for row in prompts})
    print(f"prompts: {len(prompts)} rows / {n_items} items; gold {len(gold)} unanimous, "
          f"{len(split)} split; answers: {', '.join(answers)}")
    print()
    header = (f"{'model':<28} {'fail':>5} {'consistent':>12} {'agree_cc':>12} "
              f"{'soft':>8} {'v3b_share':>16}")
    print(header)
    print("-" * len(header))
    details, payload = [], {"prompts": args.prompts, "gold_items": len(gold), "models": {}}
    for path in args.raw:
        name = re.sub(r"^raw-", "", Path(path).stem)
        st = evaluate(prompts, path, gold, split, args.v3b_name)
        print_row(name, st)
        details.append((name, st))
        payload["models"][name] = {k: v for k, v in st.items() if k != "picks"}
    for name, picks, ids in baseline_tables(prompts, args.items, args.a, args.b):
        st = baseline_stats(picks, ids, gold, split, args.v3b_name)
        print_row(name, st)
        details.append((name, st))
        payload["models"][name] = {k: v for k, v in st.items() if k != "picks"}
    print()
    for name, st in details:
        split_line = " | ".join(
            f"{i}: ab={st['picks'][i].get('ab')} ba={st['picks'][i].get('ba')}"
            for i in st["split_picks"])
        print(f"  {name}: consistent {st['consistent']}/{st['n_items']}, "
              f"either-order correct {st['lenient']}/{st['n_gold']}, "
              f"parse fails {st['fail']}, length-truncated {st['trunc']}")
        if split_line:
            print(f"    split picks: {split_line}")
    if split:
        print()
        print("  opus split items: "
              + "; ".join(f"{i} = {' vs '.join(v)}" for i, v in split.items()))
    if args.json:
        with open(args.json, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=1)
        print(f"\nwrote {args.json}")


if __name__ == "__main__":
    main()
