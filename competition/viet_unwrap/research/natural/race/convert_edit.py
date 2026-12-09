#!/usr/bin/env python3
"""Turn gen_llm_modal raw rows into the race gens format {id, output}.

  python3 research/natural/race/convert_edit.py \
      --raw research/natural/race/raw/qwen3-8b.jsonl --out research/natural/race/gens/prompted-qwen3-8b.jsonl

Strips a leading meta line such as "Đây là đoạn văn đã viết lại:" (and ``` fences) when the
model still wraps its answer, so the output is only the rewritten paragraph.
"""
import argparse
import json
import re
from pathlib import Path

WRAPPER = re.compile(
    r"^(đây là|dưới đây là|sau đây là)?\s*(đoạn văn|bài viết|bản tin|bình luận|bài đăng)?\s*"
    r"(đã\s+)?(được\s+)?(viết lại|chỉnh sửa|biên tập|viết)\s*[:：]\s*$",
    re.IGNORECASE,
)


def clean(text):
    text = (text or "").strip()
    fence = re.match(r"^```[a-zA-Z]*\n(.*?)\n?```$", text, re.S)
    if fence:
        text = fence.group(1).strip()
    lines = text.split("\n")
    if lines and len(lines[0]) <= 160 and WRAPPER.match(lines[0].strip()):
        text = "\n".join(lines[1:]).strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in "\"“'":
        text = text[1:-1].strip()
    return text


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    rows = []
    with args.raw.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            rows.append({"id": str(row["id"]), "output": clean(row.get("text"))})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    empty = sum(1 for row in rows if not row["output"])
    print(f"{len(rows)} rows -> {args.out} (empty {empty})")


if __name__ == "__main__":
    main()
