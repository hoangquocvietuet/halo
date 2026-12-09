"""Build repair items and Qwen3-32B prompts for HARD-flagged train pairs.

The new skeleton must state the hard facts the checker listed, so the human target adds only soft detail.
"""
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODE = HERE.parent
FLAGS = MODE / "flags"
PAIRS = MODE / "pairs.jsonl"

THINK = re.compile(r"<think\b[^>]*>.*?</think\s*>", re.S)
OPEN_THINK = re.compile(r"<think\b[^>]*>.*$", re.S)
SPECIAL = re.compile(r"<\|[^|>]*\|>")
LABELS = {"HARD_ITEMS": "hard", "SOFT_ITEMS": "soft", "DROPPED_ITEMS": "dropped"}
LABEL_RE = re.compile(r"(?i)(HARD_ITEMS|SOFT_ITEMS|DROPPED_ITEMS)[\s*]*:")
ITEM_RE = re.compile(r"^\s*(?:[-*\u2022]|\d+[.)])\s+(.+)$")
SYSTEM = "You are a meticulous Vietnamese editor."

OUTLINE = """Bạn đang dựng lại dàn ý cho bài viết dưới đây.

Yêu cầu:
- Viết bằng tiếng Việt, 3-6 dòng, mỗi dòng bắt đầu bằng "- " và tối đa 12 từ.
- Giữ nguyên chính xác mọi con số, ngày tháng, tên riêng, địa danh, sự kiện, quan hệ nhân quả và trích dẫn trực tiếp kèm người nói.
- Dàn ý BẮT BUỘC nêu đủ từng mục trong danh sách dữ kiện bắt buộc bên dưới.
- Cắt bỏ mọi cảm xúc, chi tiết cảnh, ví dụ, lời bình, tiếng lóng.
- Độ dài khoảng 40-60% bài gốc.
- Chỉ in ra các dòng gạch đầu dòng, không lời dẫn, không giải thích.

<van-ban>
{text}
</van-ban>

<du-kien-bat-buoc>
{items}
</du-kien-bat-buoc>
"""
DRAFT = """Bạn đang viết lại một bản nháp ngắn cho bài viết dưới đây.

Yêu cầu:
- Viết bằng tiếng Việt, một đoạn văn ngắn trung tính.
- Giữ nguyên chính xác mọi con số, ngày tháng, tên riêng, địa danh, sự kiện, quan hệ nhân quả và trích dẫn trực tiếp kèm người nói.
- Bản nháp BẮT BUỘC nêu đủ từng mục trong danh sách dữ kiện bắt buộc bên dưới.
- Cắt bỏ mọi cảm xúc, chi tiết cảnh, ví dụ, lời bình, tiếng lóng.
- Độ dài khoảng 40-60% bài gốc.
- Chỉ in ra đoạn văn, không lời dẫn, không giải thích.

<van-ban>
{text}
</van-ban>

<du-kien-bat-buoc>
{items}
</du-kien-bat-buoc>
"""


def clean(text):
    t = THINK.sub("", text or "")
    t = OPEN_THINK.sub("", t)
    return SPECIAL.sub("", t).strip()


def hard_items(text):
    """Bullet lines under the final HARD_ITEMS label, in order."""
    current, items = None, []
    for line in clean(text).splitlines():
        line = line.strip()
        label = LABEL_RE.search(line)
        if label:
            current = LABELS[label.group(1).upper()]
            continue
        if re.match(r"(?i)^(HARD|SOFT):\s*(yes|no)$", line):
            current = None
            continue
        match = ITEM_RE.match(line)
        if current == "hard" and match:
            item = match.group(1).strip()
            if item and item.lower() != "none":
                items.append(item)
    return items


def load(path):
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


flags = {row["id"]: row for row in load(FLAGS / "pairs-flags.jsonl")}
raw = {row["id"]: row for row in load(FLAGS / "pairs-flags-raw.jsonl")}
pairs = {row["id"]: row for row in load(PAIRS)}

targets = [pid for pid, flag in flags.items()
           if flag["HARD"] == "yes" and not flag["in_dev"] and pid in pairs]
items_rows, prompts, missing = [], [], []
for pid in sorted(targets):
    pair = pairs[pid]
    hard = hard_items(raw[pid]["text"])
    if not hard:
        missing.append(pid)
        continue
    items_rows.append({"id": pid, "register": pair["register"], "style": pair["style"],
                       "human_text": pair["target"]})
    body = (OUTLINE if pair["style"] == "outline" else DRAFT).format(
        text=pair["target"], items="\n".join("- " + item for item in hard))
    prompts.append({"id": pid, "split": "repair", "style": pair["style"],
                    "register": pair["register"],
                    "messages": [{"role": "system", "content": SYSTEM},
                                 {"role": "user", "content": body}]})
with (HERE / "repair-items.jsonl").open("w", encoding="utf-8") as handle:
    for row in items_rows:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")
with (HERE / "repair-prompts.jsonl").open("w", encoding="utf-8") as handle:
    for row in prompts:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")
print(f"flagged train pairs {len(targets)}; with items {len(prompts)}; without items {len(missing)}")
print("by style", {s: sum(1 for r in items_rows if r["style"] == s) for s in ("outline", "draft")})
print("missing ids sample", missing[:5])
