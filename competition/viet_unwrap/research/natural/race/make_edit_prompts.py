#!/usr/bin/env python3
"""Build zero-shot "make this AI text sound human" edit prompts from dev items.

  python3 research/natural/race/make_edit_prompts.py \
      --items research/natural/dev.jsonl --out research/natural/race/prompts-edit.jsonl

One row per item: {id, split: 'dev', register, task, messages: [{role: 'user', content}]}.
The prompt keeps every fact and returns only the rewritten paragraph, so the output can be
scored by the same gate as the fine-tuned adapters.
"""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent.parent
HINTS = {
    "social-post": "một bài đăng Facebook",
    "social-comment": "một bình luận trên mạng xã hội",
    "bao": "một bản tin báo chí",
    "blog": "một bài blog",
    "forum": "một bài viết trên diễn đàn",
    "ke": "một đoạn văn kể chuyện",
}
TEMPLATE = (
    "Đoạn văn dưới đây do AI viết nên đọc lên nghe máy móc, sáo rỗng. "
    "Hãy viết lại thành {hint} giống như một người Việt bình thường tự viết. "
    "Giữ nguyên mọi thông tin, con số, tên riêng; không thêm thông tin mới; "
    "không giải thích. Chỉ trả về đoạn văn đã viết lại.\n\n{draft}"
)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--items", type=Path, default=ROOT / "research/natural/dev.jsonl")
    ap.add_argument("--out", type=Path, default=ROOT / "research/natural/race/prompts-edit.jsonl")
    args = ap.parse_args()

    rows = []
    with args.items.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            item = json.loads(line)
            register = item.get("register") or ""
            if register not in HINTS:
                raise SystemExit(f"unknown register {register!r} for {item.get('id')}")
            content = TEMPLATE.format(hint=HINTS[register], draft=item.get("draft") or "")
            rows.append({
                "id": str(item["id"]),
                "split": "dev",
                "register": register,
                "task": item.get("task") or "",
                "messages": [{"role": "user", "content": content}],
            })

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"{len(rows)} prompts -> {args.out}")


if __name__ == "__main__":
    main()
