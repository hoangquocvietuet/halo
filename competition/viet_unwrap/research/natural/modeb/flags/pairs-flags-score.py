"""Parse the pairs-flags raws into per-row flags and write pairs-flags.jsonl + summary.json."""
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROWS = HERE / "pairs-flags-rows.jsonl"
RAW = HERE / "pairs-flags-raw.jsonl"
LOG = HERE / "pairs-flags-run-log.jsonl"
OUT = HERE / "pairs-flags.jsonl"
SUMMARY = HERE / "summary.json"

THINK = re.compile(r"<think\b[^>]*>.*?</think\s*>", re.S)
OPEN_THINK = re.compile(r"<think\b[^>]*>.*$", re.S)
SPECIAL = re.compile(r"<\|[^|>]*\|>")
HARD_RE = re.compile(r"(?i)^HARD:\s*(yes|no)$")
SOFT_RE = re.compile(r"(?i)^SOFT:\s*(yes|no)$")
LABELS = {"HARD_ITEMS": "hard", "SOFT_ITEMS": "soft", "DROPPED_ITEMS": "dropped"}
LABEL_RE = re.compile(r"(?i)(HARD_ITEMS|SOFT_ITEMS|DROPPED_ITEMS)[\s*]*:")
ITEM_RE = re.compile(r"^\s*(?:[-*\u2022]|\d+[.)])\s+\S")


def clean(text):
    t = THINK.sub("", text or "")
    t = OPEN_THINK.sub("", t)
    return SPECIAL.sub("", t).strip()


def answer(text):
    """HARD/SOFT verdicts plus per-list item counts from the final answer block."""
    lines = [l.strip() for l in clean(text).splitlines()]
    if len(lines) < 2:
        return None, None, 0, 0
    hard = HARD_RE.match(lines[-2])
    soft = SOFT_RE.match(lines[-1])
    if not (hard and soft):
        return None, None, 0, 0
    start = None
    for i, line in enumerate(lines):
        label = LABEL_RE.search(line)
        if label and label.group(1).upper() == "HARD_ITEMS":
            start = i
    counts = {"hard": 0, "soft": 0, "dropped": 0}
    if start is not None:
        current = None
        for line in lines[start:]:
            label = LABEL_RE.search(line)
            if label:
                current = LABELS[label.group(1).upper()]
                continue
            if HARD_RE.match(line) or SOFT_RE.match(line):
                current = None
                continue
            if current and ITEM_RE.match(line):
                counts[current] += 1
    return hard.group(1).lower(), soft.group(1).lower(), counts["hard"], counts["soft"]


def load(path):
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def rate(flags):
    n = len(flags)
    yes = sum(1 for f in flags if f["HARD"] == "yes")
    return {"rows": n, "hard_yes": yes, "hard_yes_rate": round(yes / n, 4) if n else 0.0}


def group(flags, key):
    out = {}
    for flag in flags:
        out.setdefault(flag[key], []).append(flag)
    return {k: rate(v) for k, v in sorted(out.items())}


rows = load(ROWS)
raw = {r["id"]: r for r in load(RAW)}
runs = [r for r in load(LOG)] if LOG.exists() else []

flags, missing = [], []
for row in rows:
    rec = raw.get(row["id"])
    if rec is None:
        missing.append(row["id"])
        continue
    hard, soft, n_hard, n_soft = answer(rec["text"])
    flags.append({"id": row["id"], "register": row["register"], "style": row["style"],
                  "in_dev": row["in_dev"], "HARD": hard, "SOFT": soft,
                  "n_hard_items": n_hard, "n_soft_items": n_soft,
                  "parse_ok": hard is not None})

with OUT.open("w", encoding="utf-8") as handle:
    for flag in flags:
        handle.write(json.dumps(flag, ensure_ascii=False) + "\n")

train = [f for f in flags if not f["in_dev"]]
dev = [f for f in flags if f["in_dev"]]
survive = {}
for key in ("register", "style"):
    counts = {}
    for flag in train:
        if flag["HARD"] == "no":
            counts[flag[key]] = counts.get(flag[key], 0) + 1
    survive[key] = dict(sorted(counts.items()))

summary = {
    "checker": "openai/gpt-oss-120b",
    "pairs": ROWS.name,
    "rows_expected": len(rows),
    "rows_flagged": len(flags),
    "rows_missing": len(missing),
    "missing_ids": missing,
    "parse_ok": sum(1 for f in flags if f["parse_ok"]),
    "hard_yes_rate": rate(flags),
    "hard_yes_rate_dev": rate(dev),
    "hard_yes_rate_train": rate(train),
    "hard_yes_rate_by_register": group(flags, "register"),
    "hard_yes_rate_by_style": group(flags, "style"),
    "hard_yes_rate_dev_by_register": group(dev, "register"),
    "hard_yes_rate_dev_by_style": group(dev, "style"),
    "soft_yes_rate": round(sum(1 for f in flags if f["SOFT"] == "yes") / len(flags), 4) if flags else 0.0,
    "n_soft_items_mean": round(sum(f["n_soft_items"] for f in flags) / len(flags), 3) if flags else 0.0,
    "n_hard_items_mean": round(sum(f["n_hard_items"] for f in flags) / len(flags), 3) if flags else 0.0,
    "train_rows": len(train),
    "train_survive_hard_no": sum(1 for f in train if f["HARD"] == "no"),
    "train_survive_hard_no_by_register": survive["register"],
    "train_survive_hard_no_by_style": survive["style"],
    "spend_usd_est": round(sum(r.get("usd_est", 0) for r in runs), 4),
    "wall_s": round(sum(r.get("wall_s", 0) for r in runs), 1),
    "shards": [{"shard": r.get("shard"), "rows": r.get("rows"), "wall_s": r.get("wall_s"),
                "usd_est": r.get("usd_est"), "finish_reasons": r.get("finish_reasons")}
               for r in runs],
}
SUMMARY.write_text(json.dumps(summary, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
print(json.dumps(summary, ensure_ascii=False, separators=(",", ":")))
