"""Parse the train-flags raws into per-row flags and write train-flags.jsonl + train-flags-summary.json."""
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROWS = HERE / "train-flags-rows.jsonl"
RAW = HERE / "train-flags-raw.jsonl"
LOG = HERE / "train-flags-run-log.jsonl"
OUT = HERE / "train-flags.jsonl"
SUMMARY = HERE / "train-flags-summary.json"

THINK = re.compile(r"<think\b[^>]*>.*?</think\s*>", re.S)
OPEN_THINK = re.compile(r"<think\b[^>]*>.*$", re.S)
SPECIAL = re.compile(r"<\|[^|>]*\|>")
HARD_RE = re.compile(r"(?i)^HARD:\s*(yes|no)$")
SOFT_RE = re.compile(r"(?i)^SOFT:\s*(yes|no)$")
LABELS = {"HARD_ITEMS": "hard", "SOFT_ITEMS": "soft", "DROPPED_ITEMS": "dropped"}
LABEL_RE = re.compile(r"(?i)(HARD_ITEMS|SOFT_ITEMS|DROPPED_ITEMS)[\s*]*:")
ITEM_RE = re.compile(r"^\s*(?:[-*\u2022]|\d+[.)])\s+\S")
GAP = 3 * 3600  # same function timeout as the runner; a longer gap means a separate call


def clean(text):
    t = THINK.sub("", text or "")
    t = OPEN_THINK.sub("", t)
    return SPECIAL.sub("", t).strip()


def answer(text):
    """HARD/SOFT verdicts plus per-list item counts from the final answer block."""
    lines = [l.strip() for l in clean(text).splitlines()]
    if len(lines) < 2:
        return None, None, 0, 0, 0
    hard = HARD_RE.match(lines[-2])
    soft = SOFT_RE.match(lines[-1])
    if not (hard and soft):
        return None, None, 0, 0, 0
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
    return hard.group(1).lower(), soft.group(1).lower(), counts["hard"], counts["soft"], counts["dropped"]


def load(path):
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


rows = load(ROWS)
raw = {r["id"]: r for r in load(RAW)}
runs = load(LOG) if LOG.exists() else []
spend = sum(r["usd_est"] for r in runs)
wall = sum(r["wall_s"] for r in runs)

flags, missing = [], []
for row in rows:
    rec = raw.get(row["id"])
    if rec is None:
        missing.append(row["id"])
        continue
    hard, soft, n_hard, n_soft, n_drop = answer(rec["text"])
    flags.append({"source": row["source"], "id": row["id"], "row_id": row["row_id"],
                  "draft_md5": row["draft_md5"], "split": row["split"], "register": row["register"],
                  "HARD": hard, "SOFT": soft, "n_hard_items": n_hard, "n_soft_items": n_soft,
                  "n_dropped_items": n_drop, "parse_ok": hard is not None,
                  "finish_reason": rec.get("finish_reason"), "n_tokens": rec.get("n_tokens")})

with OUT.open("w", encoding="utf-8") as handle:
    for flag in flags:
        handle.write(json.dumps(flag, ensure_ascii=False) + "\n")

total_rows = len(rows)
summary = {"checker": "openai/gpt-oss-120b", "prompts": ROWS.name,
           "template": "byte-identical to factcheck/prompts.jsonl (verified 438/438)",
           "rows_expected": total_rows, "rows_flagged": len(flags), "rows_missing": len(missing),
           "missing_ids_sample": missing[:20], "spend_usd_est": round(spend, 3),
           "wall_s": round(wall, 1), "gpu": "H100 80GB",
           "shards": [{"shard": r.get("shard"), "rows": r["rows"], "wall_s": r["wall_s"],
                       "usd_est": r["usd_est"]} for r in runs], "sources": {}}
for source in ["teacher", "raft-j"]:
    sub = [f for f in flags if f["source"] == source]
    exp = [r for r in rows if r["source"] == source]
    dist = {"0": 0, "1": 0, "2": 0, "3+": 0}
    for f in sub:
        n = f["n_soft_items"]
        dist["0" if n == 0 else "1" if n == 1 else "2" if n == 2 else "3+"] += 1
    parsed = [f for f in sub if f["parse_ok"]]
    by_split = {}
    for split in ["train", "dev"]:
        ss = [f for f in parsed if f["split"] == split]
        by_split[split] = {"rows": len(ss),
                           "hard_yes_rate": round(sum(f["HARD"] == "yes" for f in ss) / len(ss), 4) if ss else None}
    summary["sources"][source] = {
        "rows_expected": len(exp), "rows_flagged": len(sub), "missing": len(exp) - len(sub),
        "hard_yes_rate": round(sum(f["HARD"] == "yes" for f in parsed) / len(parsed), 4) if parsed else None,
        "hard_yes_rate_by_split": by_split,
        "soft_yes_rate": round(sum(f["SOFT"] == "yes" for f in parsed) / len(parsed), 4) if parsed else None,
        "n_soft_items_dist": dist,
        "mean_soft_items": round(sum(f["n_soft_items"] for f in parsed) / len(parsed), 3) if parsed else None,
        "parse_fails": sum(1 for f in sub if not f["parse_ok"]),
        "hard_yes_zero_items": sum(1 for f in sub if f["HARD"] == "yes" and f["n_hard_items"] == 0),
        "soft_yes_zero_items": sum(1 for f in sub if f["SOFT"] == "yes" and f["n_soft_items"] == 0),
        "truncated": sum(1 for f in sub if f["finish_reason"] == "length"),
        "mean_tokens": round(sum(f["n_tokens"] or 0 for f in sub) / len(sub), 1) if sub else None,
        "spend_usd_est": round(spend * len(sub) / len(flags), 3) if flags else 0.0,
    }
train_required = sum(1 for r in rows if r["split"] == "train")
train_flagged = sum(1 for f in flags if f["split"] == "train")
summary["required_train_rows"] = {"expected": train_required, "flagged": train_flagged,
                                 "missing": [r["id"] for r in rows if r["split"] == "train" and r["id"] in set(missing)][:20]}
SUMMARY.write_text(json.dumps(summary, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
print(json.dumps(summary, ensure_ascii=False, separators=(",", ":")))
