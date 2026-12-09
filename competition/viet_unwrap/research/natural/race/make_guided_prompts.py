#!/usr/bin/env python3
"""Guided zero-shot edit prompts: pattern guide + two fixed examples + the task.

  python3 research/natural/race/make_guided_prompts.py \
      --items research/natural/dev.jsonl --out research/natural/race/prompts-guided.jsonl

The two examples are the shortest engine/polish pairs (25-60 syllables) from llm-texts.jsonl,
one social-comment and one forum, picked deterministically and never from dev or holdout.
"""
import argparse
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent.parent
TEXTS = ROOT / "research/natural/llm-texts.jsonl"
HINTS = {
    "social-post": "một bài đăng Facebook",
    "social-comment": "một bình luận trên mạng xã hội",
    "bao": "một bản tin báo chí",
    "blog": "một bài blog",
    "forum": "một bài viết trên diễn đàn",
    "ke": "một đoạn văn kể chuyện",
}
GUIDE = (
    "Văn AI tiếng Việt hay có các dấu hiệu sau, hãy bỏ hoặc thay khi viết lại:\n"
    "- lạm dụng 'sự', 'việc' trước động từ/tính từ;\n"
    "- 'không chỉ ... mà còn', 'tuy nhiên,', 'điều này', 'là một', 'có thể', 'quan trọng', "
    "'rõ ràng', 'phù hợp', 'giúp', 'hãy', 'cần';\n"
    "- câu ngắn đều đặn, mỗi câu một ý, nhiều dấu phẩy liệt kê;\n"
    "- tiêu đề, gạch đầu dòng, in đậm, lời khuyên hay lời kêu gọi ở cuối.\n"
    "\n"
    "Người Việt viết thì: dùng tiểu từ và từ khẩu ngữ khi hợp văn cảnh (thì, mà, rồi, chứ, "
    "cái, mấy, lắm, cứ, vậy, đấy, thôi); câu dài nối bằng dấu phẩy; đi thẳng vào chuyện; "
    "không tóm tắt lại."
)
TEMPLATE = (
    "Đoạn văn dưới đây do AI viết nên đọc lên nghe máy móc, sáo rỗng. "
    "Hãy viết lại thành {hint} giống như một người Việt bình thường tự viết. "
    "Giữ nguyên mọi thông tin, con số, tên riêng; không thêm thông tin mới; "
    "không giải thích. Chỉ trả về đoạn văn đã viết lại.\n\n{draft}"
)
WORD = re.compile(r"[^\W\d_]+")


def syllables(text):
    return len(WORD.findall(text or ""))


def pick_examples(path):
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("split") != "engine" or row.get("task") != "polish":
                continue
            if row.get("register") not in ("social-comment", "forum"):
                continue
            n_human = syllables(row.get("human_text"))
            if not 25 <= n_human <= 60:
                continue
            rows.append((n_human, str(row["id"]), row))
    picked = []
    for register in ("social-comment", "forum"):
        candidates = sorted((r for r in rows if r[2].get("register") == register),
                            key=lambda r: (r[0], r[1]))
        if not candidates:
            raise SystemExit(f"no example found for register {register}")
        picked.append(candidates[0])
    return [row for _, _, row in picked]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--items", type=Path, default=ROOT / "research/natural/dev.jsonl")
    ap.add_argument("--texts", type=Path, default=TEXTS)
    ap.add_argument("--out", type=Path, default=ROOT / "research/natural/race/prompts-guided.jsonl")
    args = ap.parse_args()

    examples = pick_examples(args.texts)
    example_block = "\n\n".join(
        f"Ví dụ — Văn AI: {row['text']}\n→ Người viết: {row['human_text']}" for row in examples)
    for row in examples:
        print(f"example {row['register']} {row['id']} ({syllables(row['human_text'])} syl)")

    rows = []
    with args.items.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            item = json.loads(line)
            register = item.get("register") or ""
            if register not in HINTS:
                raise SystemExit(f"unknown register {register!r} for {item.get('id')}")
            task = TEMPLATE.format(hint=HINTS[register], draft=item.get("draft") or "")
            content = f"{GUIDE}\n\n{example_block}\n\n{task}"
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
