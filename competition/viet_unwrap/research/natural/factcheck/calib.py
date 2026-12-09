"""Score the fact-checker raws against the judge gold and write calib.json."""
import json, re
from pathlib import Path

R = Path(__file__).resolve().parent
MODELS = {
    "qwen3-32b": "raw-qwen3-32b.jsonl",
    "qwen3-6-35b-a3b": "raw-qwen3-6-35b-a3b.jsonl",
    "gpt-oss-120b": "raw-gpt-oss-120b.jsonl",
}
CLASSES = ["gold_major", "gold_minor", "gold_ok"]
THINK = re.compile(r"<think\b[^>]*>.*?</think\s*>", re.S)
OPEN_THINK = re.compile(r"<think\b[^>]*>.*$", re.S)
SPECIAL = re.compile(r"<\|[^|>]*\|>")
HARD_RE = re.compile(r"(?i)HARD:\s*(yes|no)")
SOFT_RE = re.compile(r"(?i)SOFT:\s*(yes|no)")


def clean(text):
    t = THINK.sub("", text or "")
    t = OPEN_THINK.sub("", t)
    return SPECIAL.sub("", t).strip()


def parse(text):
    t = clean(text)
    lines = [l.strip() for l in t.splitlines() if l.strip()]
    if len(lines) >= 2 and re.fullmatch(r"(?i)HARD:\s*(yes|no)", lines[-2]) and re.fullmatch(r"(?i)SOFT:\s*(yes|no)", lines[-1]):
        return HARD_RE.match(lines[-2]).group(1).lower(), SOFT_RE.match(lines[-1]).group(1).lower(), True
    return None, None, False


def prf(gold, pred):
    tp = sum(1 for g, p in zip(gold, pred) if g and p)
    fp = sum(1 for g, p in zip(gold, pred) if (not g) and p)
    fn = sum(1 for g, p in zip(gold, pred) if g and (not p))
    tn = len(gold) - tp - fp - fn
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4)}


def rate(gold, pred, cls):
    idx = [i for i, g in enumerate(gold) if g == cls]
    if not idx:
        return None
    return round(sum(1 for i in idx if pred[i]) / len(idx), 4)


gold = [json.loads(l) for l in (R / "gold.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
gold_cls = [r["gold"] for r in gold]
by_system = {}
for r in gold:
    by_system.setdefault(r["system"], {"n": 0, "class": {c: 0 for c in CLASSES}})
    by_system[r["system"]]["n"] += 1
    by_system[r["system"]]["class"][r["gold"]] += 1

calib = {"gold": {"rows": len(gold), "ids": len({r["id"] for r in gold}),
                  "classes": {c: gold_cls.count(c) for c in CLASSES},
                  "by_system": by_system,
                  "dups_dropped": sum(len(r["dup_sheets"]) for r in gold)}}

spend_path = R / "spending.json"
spend = json.loads(spend_path.read_text()) if spend_path.exists() else {}

per = {}
for slug, fn in MODELS.items():
    p = R / fn
    raw = {}
    if p.exists():
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                raw[r["id"]] = r
    rows, hard, soft = [], [], []
    fails = strict_fail = trunc = 0
    toks = []
    for r in gold:
        rec = raw.get(r["rowkey"])
        if not rec:
            continue
        h, s, strict = parse(rec["text"])
        trunc += rec.get("finish_reason") == "length"
        toks.append(rec.get("n_tokens") or 0)
        if h is None:
            fails += 1
            continue
        if not strict:
            strict_fail += 1
        rows.append(r["rowkey"])
        hard.append(h == "yes")
        soft.append(s == "yes")
    keep = set(rows)
    gcls = [r["gold"] for r in gold if r["rowkey"] in keep]
    info = {"rows": len(rows), "parse_fail": fails, "format_offshape": strict_fail,
            "truncated": trunc, "mean_tokens": round(sum(toks) / len(toks), 1) if toks else None,
            "pred_yes": {"hard": sum(hard), "soft": sum(soft)},
            "hard_vs_gold_major": prf([g == "gold_major" for g in gcls], hard),
            "hard_yes_rate": {c: rate(gcls, hard, c) for c in CLASSES},
            "soft_yes_rate": {c: rate(gcls, soft, c) for c in CLASSES}}
    if slug in spend:
        info["wall_s"] = spend[slug]
        info["usd_est"] = round(spend[slug] / 3600 * 3.95, 2)
    per[slug] = (info, rows, hard, soft, gcls)
calib["models"] = {k: v[0] for k, v in per.items()}

slugs = [s for s in MODELS if per.get(s, (None, [], [], [], []))[1]]
common = None
for slug in slugs:
    ids = set(per[slug][1])
    common = ids if common is None else (common & ids)
if common:
    order = [r["rowkey"] for r in gold if r["rowkey"] in common]
    pos = {slug: {k: i for i, k in enumerate(per[slug][1])} for slug in slugs}
    gcls, vh, vs = [], [], []
    gmap = {r["rowkey"]: r["gold"] for r in gold}
    for k in order:
        gcls.append(gmap[k])
        vh.append(sum(per[s][2][pos[s][k]] for s in slugs) >= 2)
        vs.append(sum(per[s][3][pos[s][k]] for s in slugs) >= 2)
    calib["vote_2of3"] = {"models": slugs, "rows": len(order),
                          "pred_yes": {"hard": sum(vh), "soft": sum(vs)},
                          "hard_vs_gold_major": prf([g == "gold_major" for g in gcls], vh),
                          "hard_yes_rate": {c: rate(gcls, vh, c) for c in CLASSES},
                          "soft_yes_rate": {c: rate(gcls, vs, c) for c in CLASSES}}
else:
    calib["vote_2of3"] = None

calib["spend"] = {"usd_est_total": round(sum((v.get("usd_est") or 0) for v in calib["models"].values()), 2)}
rec_path = R / "rec.json"
if rec_path.exists():
    calib["recommended"] = json.loads(rec_path.read_text())
(R / "calib.json").write_text(json.dumps(calib, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
print(json.dumps(calib, ensure_ascii=False, separators=(",", ":")))
