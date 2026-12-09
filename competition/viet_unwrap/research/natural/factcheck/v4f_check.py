#!/usr/bin/env python3
"""Build the gpt-oss fact-check prompts for the v4f gens and summarize its raws.

    .venv-research/bin/python research/natural/factcheck/v4f_check.py prompts
    .venv-research/bin/python research/natural/factcheck/v4f_check.py summary
"""
import argparse
import json
import re
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
NATURAL = ROOT / "research/natural"
OUT = NATURAL / "modeb" / "check"
REF_PROMPTS = HERE / "prompts.jsonl"
SOURCES = [
    ("v4f-1024", NATURAL / "race/gens/v4f-1024.jsonl", NATURAL / "dev.jsonl"),
    ("v4f-B", NATURAL / "modeb/gens/v4f-B.jsonl", NATURAL / "modeb/dev.jsonl"),
]
THINK = re.compile(r"<think\b[^>]*>.*?</think\s*>", re.S)
OPEN_THINK = re.compile(r"<think\b[^>]*>.*$", re.S)
SPECIAL = re.compile(r"<\|[^|>]*\|>")
HARD_RE = re.compile(r"(?i)HARD:\s*(yes|no)")
SOFT_RE = re.compile(r"(?i)SOFT:\s*(yes|no)")
BULLET = re.compile(r"(?m)^\s*[-*\u2022]\s+\S")
SOFT_BLOCK = re.compile(r"(?ms)^SOFT_ITEMS:\s*\n(.*?)^(?:DROPPED_ITEMS:|HARD:)")


def load(path):
    with Path(path).open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def dump(rows, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def template():
    ref = load(REF_PROMPTS)[0]["messages"][0]["content"]
    head, rest = ref.split("SOURCE:\n<<<\n", 1)
    return head, "\n>>>\n\nREWRITE:\n<<<\n", "\n>>>\n"


def clean(text):
    text = THINK.sub("", text or "")
    text = OPEN_THINK.sub("", text)
    return SPECIAL.sub("", text).strip()


def parse(text):
    lines = [line.strip() for line in clean(text).splitlines() if line.strip()]
    if len(lines) >= 2 and HARD_RE.fullmatch(lines[-2]) and SOFT_RE.fullmatch(lines[-1]):
        return HARD_RE.match(lines[-2]).group(1).lower() == "yes", \
            SOFT_RE.match(lines[-1]).group(1).lower() == "yes"
    return None, None


def soft_items(text):
    match = SOFT_BLOCK.search(clean(text))
    return len(BULLET.findall(match.group(1))) if match else None


def build_prompts():
    head, mid, tail = template()
    rows, per_tag = [], {}
    for tag, gens_path, items_path in SOURCES:
        if not gens_path.is_file():
            per_tag[tag] = {"rows": 0, "missing_gen": str(gens_path)}
            continue
        items = {row["id"]: row["draft"] for row in load(items_path)}
        gens, unknown = load(gens_path), 0
        for row in gens:
            draft = items.get(row["id"])
            if draft is None:
                unknown += 1
                continue
            rows.append({"id": f"{tag}/{row['id']}",
                         "messages": [{"role": "user", "content": head + draft + mid + (row.get("output") or row["text"]) + tail}]})
        per_tag[tag] = {"rows": len(gens) - unknown, "gens": len(gens), "unknown_ids": unknown}
    dump(rows, OUT / "v4f-prompts.jsonl")
    print(json.dumps({"prompts": len(rows), "by_tag": per_tag}, indent=1))


def summarize(raw_path):
    raw = load(raw_path)
    summary = {"checker": "openai/gpt-oss-120b", "raw": str(raw_path),
               "settings": {"max_tokens": 4000, "temperature": 0.0, "model": "openai/gpt-oss-120b"},
               "files": {}}
    for tag, gens_path, _ in SOURCES:
        sub = [row for row in raw if row["id"].startswith(tag + "/")]
        out, hard, soft, counts, tokens = [], 0, 0, [], []
        fails = truncated = 0
        for row in sub:
            h, s = parse(row["text"])
            n_soft = soft_items(row["text"])
            if h is None:
                fails += 1
            else:
                hard += h
                soft += s
            if n_soft is not None:
                counts.append(n_soft)
            truncated += row.get("finish_reason") == "length"
            tokens.append(row.get("n_tokens") or 0)
            out.append({"id": row["id"].split("/", 1)[1], "HARD": h, "SOFT": s,
                        "SOFT_ITEMS": n_soft, "n_tokens": row.get("n_tokens"),
                        "finish_reason": row.get("finish_reason")})
        n, parsed = len(sub), len(sub) - fails
        summary["files"][tag] = {
            "n": n, "parse_fail": fails, "truncated": truncated,
            "mean_tokens": round(statistics.mean(tokens), 1) if tokens else None,
            "hard_yes": hard, "hard_rate": round(hard / parsed, 4) if parsed else None,
            "soft_yes": soft, "soft_rate": round(soft / parsed, 4) if parsed else None,
            "soft_items_rows": len(counts),
            "soft_items_mean": round(statistics.mean(counts), 3) if counts else None,
        }
        dump(out, OUT / f"{tag}.jsonl")
    (OUT / "v4f-summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, separators=(",", ":")))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["prompts", "summary"])
    ap.add_argument("--raw", default=str(OUT / "v4f-raw-gpt-oss-120b.jsonl"))
    args = ap.parse_args()
    build_prompts() if args.mode == "prompts" else summarize(Path(args.raw))
