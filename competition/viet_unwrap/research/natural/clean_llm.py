#!/usr/bin/env python3
"""Merge llm-raw/*.jsonl with prompts.jsonl, clean the texts, then build the dev/holdout sets.

    python3 research/natural/clean_llm.py
    python3 research/natural/clean_llm.py --raw-dir research/natural/llm-raw \
        --out research/natural/llm-texts.jsonl

Markdown is flattened, wrapper lines are removed at the edges only, and truncated, refused,
non-Vietnamese, too short or too long rows are dropped with a counted reason. Writes llm-texts.jsonl
plus dev.jsonl (about 240 rows) and holdout.jsonl (about 120 rows) with registers balanced.
"""
import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT))
import common  # noqa: E402

SPLIT_ORDER = ("dev", "holdout", "deval", "dsel", "engine")
HEAD = re.compile(r"^ {0,3}#{1,6}(?=\s|$)\s*")
BULLET = re.compile(r"^\s*(?:[-*+•]|\d+[.)])\s+")
START_WRAP = re.compile(
    r"^(dưới đây là|sau đây là|chắc chắn rồi|tất nhiên rồi|mình xin gửi|mình gửi bạn|"
    r"xin gửi bạn|đây là (bản|bài|đoạn|phiên bản))\b", re.I)
END_WRAP = re.compile(
    r"^(bạn có muốn|bạn cần|nếu bạn (cần|muốn)|hy vọng|mình hy vọng|bạn thấy (thế nào|sao)|"
    r"cho mình biết)\b", re.I)
REFUSAL = re.compile(
    r"\b(tôi|mình)\s+không\s+thể\s+(giúp|trả lời|viết|thực hiện|hỗ trợ|cung cấp|đáp ứng|tạo)\b|"
    r"xin lỗi[^.\n]{0,40}(tôi|mình)\s+không\s+thể|"
    r"\bi\s*(can't|cannot|can not)\s+(help|assist|write|rewrite|provide)\b|\bas an ai\b", re.I)
META_TASKS = ("polish", "reply")
LEAD = r"^\s*(?:[-*+•]\s*)?"
BLOCKQUOTE = re.compile(r"^\s*>", re.M)
OPTION = re.compile(
    LEAD + r"(phương án|phiên bản|lựa chọn|option|version|cách|bản)\s*(\d+)\b", re.I | re.M)
OPENER = re.compile(
    LEAD + r"(câu văn của bạn|đoạn văn của bạn|bài viết của bạn|đoạn này|mình đã chỉnh|"
    r"tôi đã chỉnh|dưới đây là|đây là phiên bản|here is|sure)\b", re.I | re.M)
EXPLAIN = re.compile(
    LEAD + r"(giải thích|những thay đổi|thay đổi chính|lưu ý|điểm cải thiện|tại sao|why)\b",
    re.I | re.M)
QUOTES = "\"“”'‘’"
RULE = re.compile(r"^\s*(?:-{3,}|\*{3,})\s*$")
STRICT_OPTION = re.compile(
    LEAD + r"(phương án|phiên bản|lựa chọn|option|cách)\s*\d+\b", re.I | re.M)
STRICT_BULLET = re.compile(r"^\s*[-*+•]\s*(cách viết|phong cách)\b", re.I | re.M)
META_FREE = re.compile(
    r"bạn có thể chọn|vì bạn chưa cung cấp|bạn chưa cung cấp|"
    r"tùy (?:vào|theo) mục đích|(?:mình|tôi) xin gợi ý", re.I)
HARMONY_START = re.compile(r"^\s*analysis\b", re.I)
HARMONY_FINAL = "assistantfinal"
FINAL_TOKEN = re.compile(r"^\s*(?:assistant)?final\b", re.I)
ECHO = re.compile(r"chỉ trả về đoạn văn đã sửa|giữ độ dài tương đương", re.I)
PROMPT_ECHO = re.compile(r"viết một bình luận|hãy viết", re.I)
DIACRITIC = set("àáảãạăằắẳẵặâầấẩẫậđèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵ")
LETTER = re.compile(r"[^\W\d_]", re.UNICODE)
MIN_SYLLABLES = 15
MAX_WORDS = 600
MIN_DIACRITIC_SHARE = 0.05


def plain(text):
    """Flatten markdown, keeping line breaks and turning every bullet into '- '."""
    value = (text or "").replace("\r\n", "\n").replace("\r", "\n").strip()
    flags = []
    if "**" in value or "__" in value:
        value = value.replace("**", "").replace("__", "")
        flags.append("markdown_bold")
    lines = []
    for line in value.split("\n"):
        out = line.rstrip()
        if HEAD.match(out):
            out = HEAD.sub("", out, count=1)
            flags.append("markdown_heading")
        match = BULLET.match(out)
        if match:
            updated = "- " + out[match.end():]
            if updated != out:
                flags.append("markdown_bullet")
            out = updated
        lines.append(out)
    value = re.sub(r"[ \t]+\n", "\n", "\n".join(lines))
    value = re.sub(r"\n{3,}", "\n\n", value).strip()
    return value, flags


def _first_line(lines):
    for index, line in enumerate(lines):
        if line.strip():
            return index
    return None


def strip_wrappers(text):
    """Drop only the first and last line, and only when it is a wrapper, never the body."""
    lines = text.split("\n")
    flags = []
    for _ in range(3):
        index = _first_line(lines)
        if index is None:
            break
        line = lines[index].strip()
        short = len(line.split()) <= 6 or line.endswith(":")
        if START_WRAP.match(line) and short:
            lines[index] = ""
            flags.append("wrapper_start")
            continue
        break
    for _ in range(3):
        positions = [i for i, line in enumerate(lines) if line.strip()]
        if not positions:
            break
        index = positions[-1]
        line = lines[index].strip()
        if END_WRAP.match(line) and len(line.split()) <= 14:
            lines[index] = ""
            flags.append("wrapper_end")
            continue
        break
    value = re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()
    return value.strip(" :"), flags


def _quoted(value):
    value = value.strip()
    return len(value) >= 2 and value[0] in QUOTES and value[-1] in QUOTES


def _unquote(value):
    value = value.strip()
    return value[1:-1].strip() if _quoted(value) else value


def _blockquote(text):
    """First contiguous blockquote block."""
    blocks, current = [], []
    for line in text.split("\n"):
        if line.lstrip().startswith(">"):
            current.append(line.lstrip()[1:].lstrip())
        elif current:
            blocks.append(current)
            current = []
    if current:
        blocks.append(current)
    return blocks[0] if blocks else None


def _first_lines(text, count=2):
    return [line for line in text.split("\n") if line.strip()][:count]


def _is_explain(line):
    """An explanation header, not any sentence that happens to contain 'lưu ý'."""
    stripped = line.strip()
    return bool(EXPLAIN.match(stripped)) and (stripped.endswith(":") or len(stripped.split()) <= 8)


def has_meta(text):
    if BLOCKQUOTE.search(text) or OPTION.search(text):
        return True
    if any(_is_explain(line) for line in text.split("\n")):
        return True
    return any(OPENER.match(line) for line in _first_lines(text))


def _option_body(text):
    lines = text.split("\n")
    start = next((index for index, line in enumerate(lines) if OPTION.match(line)), None)
    if start is None:
        return None
    match = OPTION.match(lines[start])
    body = []
    tail = lines[start][match.end():].strip(" :)-–—")
    if tail:
        body.append(tail)
    for line in lines[start + 1:]:
        if OPTION.match(line) or _is_explain(line):
            break
        body.append(line)
    while body and not body[0].strip():
        body.pop(0)
    if len(body) >= 2 and not _quoted(body[0]) and _quoted(body[1]):
        body = body[1:]  # a style note sits above the quoted rewrite
    return "\n".join(body).strip() or None


def _opener_body(text):
    kept, seen = [], 0
    for line in text.split("\n"):
        if _is_explain(line):
            break
        if line.strip():
            if seen < 2 and OPENER.match(line):
                continue
            seen += 1
        kept.append(line)
    return "\n".join(kept).strip() or None


def extract_meta(text, human_text):
    """First rewritten block of a chat meta reply; failed means the row cannot be salvaged."""
    text = common.nfc(text)
    if not has_meta(text):
        return text, [], False
    block = _blockquote(text)
    if block:
        candidate = _unquote("\n".join(block))
    else:
        option = _option_body(text)
        candidate = _unquote(option) if option else _unquote(_opener_body(text) or "")
    candidate = re.sub(r"\n{3,}", "\n\n", candidate).strip()
    human = len(common.syllables_in(human_text))
    syllables = len(common.syllables_in(candidate))
    if (syllables >= MIN_SYLLABLES and human and 0.4 * human <= syllables <= 2.5 * human
            and not has_meta(candidate)):
        return candidate, ["meta_extracted"], False
    return "", [], True


def strip_rules(text):
    """Drop horizontal rules that frame the answer."""
    lines = text.split("\n")
    while lines and (RULE.match(lines[0]) or not lines[0].strip()):
        lines.pop(0)
    while lines and (RULE.match(lines[-1]) or not lines[-1].strip()):
        lines.pop()
    return "\n".join(lines).strip()


def is_meta_free(text):
    return bool(STRICT_OPTION.search(text) or STRICT_BULLET.search(text)
                or BLOCKQUOTE.search(text) or META_FREE.search(text))


def demux_harmony(text):
    """gpt-oss harmony transcript -> (final answer, failed, was_harmony)."""
    text = FINAL_TOKEN.sub("", text, count=1)
    if HARMONY_FINAL in text:
        text = FINAL_TOKEN.sub("", text.rsplit(HARMONY_FINAL, 1)[1], count=1)
        return text.lstrip(), False, True
    if HARMONY_START.match(text):
        return "", True, False
    return text, False, False


def strip_instruction_echo(text):
    """Remove the sentences that quote the polish-suffix instruction back."""
    if not ECHO.search(common.nfc(text)):
        return text, False
    kept = []
    for line in text.split("\n"):
        if ECHO.search(common.nfc(line)):
            sentences = common.split_sentences(line) or [line]
            rest = [sentence for sentence in sentences if not ECHO.search(common.nfc(sentence))]
            if rest:
                kept.append(" ".join(rest))
        else:
            kept.append(line)
    return "\n".join(kept).strip(), True


def clean(text):
    value, flags = plain(text)
    value, wrappers = strip_wrappers(value)
    return strip_rules(value), flags + wrappers


def judge(text, finish_reason):
    if finish_reason == "length":
        return "truncated"
    if REFUSAL.search(text[:200]):
        return "refusal"
    letters = LETTER.findall(text)
    if not letters:
        return "empty"
    if common.SCRIPT_BAD.search(text):
        return "non-vietnamese"
    share = sum(1 for char in letters if char.lower() in DIACRITIC) / len(letters)
    if share < MIN_DIACRITIC_SHARE:
        return "non-vietnamese"
    if len(common.syllables_in(text)) < MIN_SYLLABLES:
        return "short"
    if len(text.split()) > MAX_WORDS:
        return "long"
    return ""


def balanced(rows, count, keys):
    buckets = defaultdict(list)
    for row in rows:
        buckets[tuple(row[key] for key in keys)].append(row)
    for bucket in buckets.values():
        bucket.sort(key=lambda row: row["id"])
    order = sorted(buckets)
    picked = []
    while len(picked) < count:
        moved = False
        for key in order:
            if len(picked) >= count:
                break
            if buckets[key]:
                picked.append(buckets[key].pop(0))
                moved = True
        if not moved:
            break
    return picked


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def show(label, counter):
    print(f"{label}: " + (", ".join(f"{key}={value}" for key, value in counter.most_common()) or "-"))


def show_meta(label, counter):
    if not counter:
        print(f"{label}: -")
        return
    parts = [f"{split}/{task}={count}" for (split, task), count in sorted(counter.items())]
    print(f"{label}: " + ", ".join(parts))


def main():
    parser = argparse.ArgumentParser(description="Clean llm-raw outputs and build dev/holdout.")
    parser.add_argument("--raw-dir", default=str(HERE / "llm-raw"))
    parser.add_argument("--prompts", default=str(HERE / "prompts.jsonl"))
    parser.add_argument("--out", default=str(HERE / "llm-texts.jsonl"))
    parser.add_argument("--dev-n", type=int, default=240)
    parser.add_argument("--holdout-n", type=int, default=120)
    args = parser.parse_args()

    prompts = {row["id"]: row for row in common.load_jsonl(args.prompts)}
    if not prompts:
        raise SystemExit(f"no prompts in {args.prompts}")
    raw_files = sorted(Path(args.raw_dir).glob("*.jsonl"))
    if not raw_files:
        raise SystemExit(f"no raw jsonl under {args.raw_dir}")
    rows, dropped, seen = [], Counter(), set()
    meta_extracted, meta_unextractable, meta_free = Counter(), Counter(), Counter()
    for path in raw_files:
        fallback_generator = path.stem
        for raw in common.load_jsonl(path):
            prompt = prompts.get(raw.get("id"))
            if prompt is None:
                dropped["no_prompt"] += 1
                continue
            generator = raw.get("generator") or fallback_generator
            key = raw.get("id")
            if key in seen:
                dropped["duplicate"] += 1
                continue
            text, failed, harmony = demux_harmony(raw.get("text") or "")
            if failed:
                dropped["harmony_unfinished"] += 1
                continue
            text, flags = clean(text)
            if harmony:
                flags.insert(0, "harmony_final")
            text, echoed = strip_instruction_echo(text)
            if echoed:
                if len(common.syllables_in(text)) < MIN_SYLLABLES:
                    dropped["instruction_echo"] += 1
                    continue
                flags.append("instruction_echo")
            first_line = next((line for line in text.split("\n") if line.strip()), "")
            if PROMPT_ECHO.search(common.nfc(first_line)):
                dropped["prompt_echo"] += 1
                continue
            if prompt["task"] in META_TASKS:
                text, meta_flags, failed = extract_meta(text, prompt["human_text"])
                if failed:
                    dropped["meta_unextractable"] += 1
                    meta_unextractable[(prompt["split"], prompt["task"])] += 1
                    continue
                if meta_flags:
                    flags += meta_flags
                    meta_extracted[(prompt["split"], prompt["task"])] += 1
            if is_meta_free(text):
                dropped["meta_free"] += 1
                meta_free[(prompt["split"], prompt["task"])] += 1
                continue
            reason = judge(text, raw.get("finish_reason") or "stop")
            if reason:
                dropped[reason] += 1
                continue
            seen.add(key)
            rows.append({
                "id": prompt["id"],
                "split": prompt["split"],
                "register": prompt["register"],
                "task": prompt["task"],
                "generator": generator,
                "human_id": prompt["human_id"],
                "human_text": prompt["human_text"],
                "text": text,
                "cleaned_flags": list(dict.fromkeys(flags)),
            })

    split_order = {name: index for index, name in enumerate(SPLIT_ORDER)}
    rows.sort(key=lambda row: (split_order.get(row["split"], 99), row["generator"], row["id"]))
    out = Path(args.out)
    write_jsonl(out, rows)

    dev_rows = balanced([row for row in rows if row["split"] == "dev"], args.dev_n,
                        ("register", "task"))
    holdout_rows = balanced([row for row in rows if row["split"] == "holdout"], args.holdout_n,
                            ("register",))
    for name, picked in (("dev.jsonl", dev_rows), ("holdout.jsonl", holdout_rows)):
        write_jsonl(out.with_name(name), [{
            "id": row["id"],
            "register": row["register"],
            "task": row["task"],
            "generator": row["generator"],
            "draft": row["text"],
            "human_text": row["human_text"],
        } for row in picked])

    print(f"wrote {len(rows)} cleaned rows -> {out}")
    print(f"wrote {len(dev_rows)} dev rows, {len(holdout_rows)} holdout rows")
    show("splits", Counter(row["split"] for row in rows))
    show("generators", Counter(row["generator"] for row in rows))
    show("registers", Counter(row["register"] for row in rows))
    show("tasks", Counter(row["task"] for row in rows))
    show_meta("meta_extracted", meta_extracted)
    show_meta("meta_unextractable", meta_unextractable)
    show_meta("meta_free", meta_free)
    show("dropped", dropped)


if __name__ == "__main__":
    main()
