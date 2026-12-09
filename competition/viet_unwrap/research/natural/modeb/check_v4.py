#!/usr/bin/env python3
"""Build the gpt-oss fact-check prompts for the v4 gens and summarize its raws.

    .venv-research/bin/python research/natural/modeb/check_v4.py prompts
    .venv-research/bin/python research/natural/modeb/check_v4.py summary

HARD/SOFT come from the checker's two closing lines; the SOFT_ITEMS count is the number of
bullets under SOFT_ITEMS. The prompt template is recovered verbatim from
research/natural/factcheck/prompts.jsonl, whose builder script is gone.
"""
import argparse
import json
import re
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
NATURAL = ROOT / "research/natural"
CHECK = HERE / "check"
REF_PROMPTS = NATURAL / "factcheck/prompts.jsonl"

SOURCES = [
    ("v3g-1024", NATURAL / "race/gens/v3g-1024.jsonl", NATURAL / "dev.jsonl"),
    ("v4-1024", NATURAL / "race/gens/v4-1024.jsonl", NATURAL / "dev.jsonl"),
    ("v3g-B", HERE / "gens/v3g-B.jsonl", HERE / "dev.jsonl"),
    ("v4-B", HERE / "gens/v4-B.jsonl", HERE / "dev.jsonl"),
    ("q32-B", HERE / "gens/q32-B.jsonl", HERE / "dev.jsonl"),
]

THINK = re.compile(r"<think\b[^>]*>.*?</think\s*>", re.S)
OPEN_THINK = re.compile(r"<think\b[^>]*>.*$", re.S)
SPECIAL = re.compile(r"<\|[^|>]*\|>")
HARD_RE = re.compile(r"(?i)HARD:\s*(yes|no)")
SOFT_RE = re.compile(r"(?i)SOFT:\s*(yes|no)")
BULLET = re.compile(r"(?m)^\s*[-*•]\s+\S")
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
    mid = "\n>>>\n\nREWRITE:\n<<<\n"
    tail = "\n>>>\n"
    if rest.count(mid) != 1:
        raise SystemExit("reference prompt does not contain the block separator once")
    return head, mid, tail


def prompt_content(head, mid, tail, draft, rewrite):
    return head + draft + mid + rewrite + tail


def clean(text):
    text = THINK.sub("", text or "")
    text = OPEN_THINK.sub("", text)
    return SPECIAL.sub("", text).strip()


def parse(text):
    lines = [line.strip() for line in clean(text).splitlines() if line.strip()]
    if len(lines) >= 2 and HARD_RE.fullmatch(lines[-2]) and SOFT_RE.fullmatch(lines[-1]):
        return HARD_RE.match(lines[-2]).group(1).lower() == "yes", \
            SOFT_RE.match(lines[-1]).group(1).lower() == "yes", True
    return None, None, False


def soft_items(text):
    match = SOFT_BLOCK.search(clean(text))
    return len(BULLET.findall(match.group(1))) if match else None


def build_prompts():
    head, mid, tail = template()
    rows = []
    per_tag = {}
    for tag, gens_path, items_path in SOURCES:
        if not gens_path.is_file():
            per_tag[tag] = {"rows": 0, "missing_gen": str(gens_path)}
            continue
        items = {row["id"]: row["draft"] for row in load(items_path)}
        gens = load(gens_path)
        unknown = 0
        for row in gens:
            draft = items.get(row["id"])
            if draft is None:
                unknown += 1
                continue
            rows.append({"id": f"{tag}/{row['id']}",
                         "messages": [{"role": "user",
                                       "content": prompt_content(head, mid, tail, draft,
                                                                 row["output"])}]})
        per_tag[tag] = {"rows": len(gens) - unknown, "gens": len(gens), "unknown_ids": unknown}
    dump(rows, CHECK / "prompts.jsonl")
    print(json.dumps({"prompts": len(rows), "by_tag": per_tag}, indent=1))


def summarize(raw_path):
    raw = {row["id"]: row for row in load(raw_path)}
    summary = {"checker": "openai/gpt-oss-120b", "raw": str(raw_path), "files": {}}
    for tag, gens_path, _ in SOURCES:
        prefix = tag + "/"
        rows = [row for key, row in raw.items() if key.startswith(prefix)]
        out, hard, soft, counts = [], 0, 0, []
        fails = offshape = truncated = 0
        tokens = []
        for row in rows:
            h, s, strict = parse(row["text"])
            n_soft = soft_items(row["text"])
            if h is None:
                fails += 1
            else:
                hard += h
                soft += s
                if not strict:
                    offshape += 1
            if n_soft is not None:
                counts.append(n_soft)
            truncated += row.get("finish_reason") == "length"
            tokens.append(row.get("n_tokens") or 0)
            out.append({"id": row["id"].split("/", 1)[1], "HARD": h, "SOFT": s,
                        "SOFT_ITEMS": n_soft, "n_tokens": row.get("n_tokens"),
                        "finish_reason": row.get("finish_reason")})
        n = len(rows)
        parsed = n - fails
        summary["files"][tag] = {
            "n": n, "parse_fail": fails, "format_offshape": offshape, "truncated": truncated,
            "mean_tokens": round(statistics.mean(tokens), 1) if tokens else None,
            "hard_yes": hard, "hard_rate": round(hard / parsed, 4) if parsed else None,
            "soft_yes": soft, "soft_rate": round(soft / parsed, 4) if parsed else None,
            "soft_items_rows": len(counts),
            "soft_items_mean": round(statistics.mean(counts), 3) if counts else None,
        }
        dump(out, CHECK / f"{tag}.jsonl")
    (CHECK / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
                                        encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("mode", choices=("prompts", "summary"))
    ap.add_argument("--raw", type=Path, default=CHECK / "raw-gpt-oss-120b.jsonl")
    args = ap.parse_args(argv)
    if args.mode == "prompts":
        build_prompts()
    else:
        summarize(args.raw)


if __name__ == "__main__":
    main()
