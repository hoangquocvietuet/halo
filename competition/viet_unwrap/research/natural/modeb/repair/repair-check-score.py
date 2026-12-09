"""Score the repair checker run, keep HARD=no, write pairs-repaired.jsonl + summary.json."""
import json
import re
import statistics
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROWS = HERE / "repair-check-rows.jsonl"
RAW = HERE / "repair-check-raw.jsonl"
LOG = HERE / "repair-check-run-log.jsonl"
PRE = HERE / "pairs-prerepair.jsonl"
FILTER = HERE / "repair-filter.json"
GEN = HERE / "gen.json"
OUT = HERE / "pairs-repaired.jsonl"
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


rows = {row["id"]: row for row in load(ROWS)}
pre = {row["id"]: row for row in load(PRE)}
raw = {row["id"]: row for row in load(RAW)}
runs = load(LOG) if LOG.exists() else []
filter_stats = json.loads(FILTER.read_text(encoding="utf-8"))
gen = json.loads(GEN.read_text(encoding="utf-8")) if GEN.exists() else {}

flags, missing = [], []
for pid, row in rows.items():
    rec = raw.get(pid)
    if rec is None:
        missing.append(pid)
        continue
    hard, soft, n_hard, n_soft = answer(rec["text"])
    flags.append({"id": pid, "register": row["register"], "style": row["style"],
                  "HARD": hard, "SOFT": soft, "n_hard_items": n_hard,
                  "n_soft_items": n_soft, "parse_ok": hard is not None})
with (HERE / "repair-check-flags.jsonl").open("w", encoding="utf-8") as handle:
    for flag in flags:
        handle.write(json.dumps(flag, ensure_ascii=False) + "\n")

survivors = []
for flag in flags:
    if flag["HARD"] != "no":
        continue
    pair = pre[flag["id"]]
    survivors.append(pair)
survivors.sort(key=lambda row: row["id"])
with OUT.open("w", encoding="utf-8") as handle:
    for pair in survivors:
        handle.write(json.dumps(pair, ensure_ascii=False) + "\n")


def med_ratio(pairs):
    import sys
    sys.path.insert(0, str(HERE.parents[3]))
    sys.path.insert(0, str(HERE.parents[1]))
    import common
    values = [len(common.syllables_in(p["draft"])) / max(len(common.syllables_in(p["target"])), 1)
              for p in pairs]
    return round(statistics.median(values), 4) if values else None


check_usd = round(sum(r.get("usd_est", 0) for r in runs), 4)
check_wall = round(sum(r.get("wall_s", 0) for r in runs), 1)
by_register = Counter(row["register"] for row in survivors)
by_style = Counter(row["style"] for row in survivors)
by_both = Counter(f"{row['register']}/{row['style']}" for row in survivors)
summary = {
    "pipeline": "repair HARD-flagged mode-B train pairs",
    "stages": {
        "flagged_train_pairs": 1160,
        "with_hard_items": filter_stats["input"]["candidates"],
        "without_hard_items": 1,
        "generated_rows": filter_stats["input"]["raw_rows"],
        "filter_kept": filter_stats["kept"]["total"],
        "checker_rows": len(rows),
        "checker_flagged": len(flags),
        "checker_missing": len(missing),
        "parse_ok": sum(1 for f in flags if f["parse_ok"]),
        "hard_yes": sum(1 for f in flags if f["HARD"] == "yes"),
        "repaired_kept": len(survivors),
    },
    "filter": {"drop_reasons": filter_stats["drop_reasons"],
               "dropped": filter_stats["dropped"],
               "kept_before_check": filter_stats["kept"],
               "median_ratio_before_check": filter_stats["median_ratio"]},
    "survivors": {"total": len(survivors),
                  "by_register": dict(sorted(by_register.items())),
                  "by_style": dict(sorted(by_style.items())),
                  "by_register_style": dict(sorted(by_both.items()))},
    "median_ratio": {"repaired": med_ratio(survivors),
                     "before_check": filter_stats["median_ratio"].get("all")},
    "spend_usd_est": round(gen.get("usd_est", 0) + check_usd, 4),
    "spend": {"generation": gen.get("usd_est", 0), "checker": check_usd},
    "wall_s": {"generation": gen.get("wall_s", 0), "checker": check_wall,
               "total": round(gen.get("wall_s", 0) + check_wall, 1)},
    "missing_ids": missing,
    "source": "skel-q32-repair",
    "generator": gen.get("model", "Qwen/Qwen3-32B"),
    "checker": "openai/gpt-oss-120b",
}
SUMMARY.write_text(json.dumps(summary, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
print(json.dumps(summary, ensure_ascii=False, separators=(",", ":")))
