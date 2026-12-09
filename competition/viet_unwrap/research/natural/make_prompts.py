#!/usr/bin/env python3
"""Build realistic Vietnamese user prompts from the human corpora.

    python3 research/natural/make_prompts.py --seed 13 --out research/natural/prompts.jsonl

Reads data/social/clean.jsonl, data/reuse-pairs.jsonl and data/keep-pairs.jsonl, drops every item
whose article or near-duplicate text sits in data/eval-pool.jsonl, then writes one prompt per human
item. Split and task come from stable hashes of the item id, so a rerun with the same seed is
byte-identical. Prompts carry no system message and no style words: they are what a Vietnamese user
actually types, so the generators answer in their own voice.
"""
import argparse
import hashlib
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT))
import common  # noqa: E402

DATA = ROOT / "data"
DEFAULT_OUT = HERE / "prompts.jsonl"
REGISTERS = ("social-post", "social-comment", "bao", "blog", "forum", "ke")
# ke is scarce archival prose, so it carries a fifth of the weight of the other registers.
REG_WEIGHT = {name: 1.0 for name in REGISTERS}
REG_WEIGHT["ke"] = 0.3
SPLIT_SHARES = (("dev", 0.08), ("holdout", 0.05), ("deval", 0.25), ("dsel", 0.25), ("engine", 0.37))
SPLIT_TARGETS = {"dev": 320, "holdout": 170, "deval": 3000, "dsel": 3000, "engine": 4000}

POLISH = (
    "Viết lại đoạn này cho hay hơn.",
    "Sửa lại cho mượt và chuyên nghiệp hơn giúp mình.",
    "Viết lại thành bài đăng Facebook.",
    "Diễn đạt lại cho rõ ràng hơn.",
    "Viết lại đoạn văn này cho liền mạch hơn.",
    "Viết lại giúp mình cho gọn và dễ đọc hơn.",
    "Chỉnh lại câu chữ cho xuôi hơn.",
    "Viết lại cho dễ hiểu, giữ nguyên ý.",
    "Làm ơn viết lại đoạn này bằng tiếng Việt cho dễ hiểu hơn.",
    "Viết lại cho ngắn gọn mà vẫn đủ ý.",
    "Rewrite this in Vietnamese so it reads better:",
    "Rewrite this more naturally in Vietnamese:",
)
REG_POLISH = {
    "social-post": "Viết lại thành một bài đăng Facebook.",
    "social-comment": "Viết lại thành một bình luận ngắn.",
    "bao": "Viết lại thành bản tin ngắn gọn.",
    "blog": "Viết lại thành một đoạn blog.",
    "forum": "Viết lại thành một bài đăng trên diễn đàn.",
    "ke": "Viết lại cho trong sáng hơn.",
}
FREE = {
    "social-post": (
        "Viết một bài đăng Facebook khoảng {n} từ về {topic}.",
        "Viết một status ngắn khoảng {n} từ về {topic}.",
        "Lên Facebook viết khoảng {n} từ về {topic}.",
    ),
    "social-comment": (
        "Viết một bình luận khoảng {n} từ về {topic}.",
        "Bình luận khoảng {n} từ về chuyện {topic}.",
        "Để lại một bình luận khoảng {n} từ về {topic}.",
    ),
    "bao": (
        "Viết một bản tin ngắn khoảng {n} từ về {topic}.",
        "Tóm tắt thành bản tin khoảng {n} từ về {topic}.",
        "Đưa tin ngắn khoảng {n} từ về {topic}.",
    ),
    "blog": (
        "Viết một đoạn blog khoảng {n} từ về {topic}.",
        "Viết một bài blog ngắn khoảng {n} từ về {topic}.",
        "Chia sẻ khoảng {n} từ trên blog về {topic}.",
    ),
    "forum": (
        "Trả lời câu hỏi trên diễn đàn sau bằng khoảng {n} từ: {topic}",
        "Viết khoảng {n} từ để trả lời thắc mắc này trên diễn đàn: {topic}",
    ),
    "ke": (
        "Viết một đoạn truyện ngắn khoảng {n} từ về {topic}.",
        "Viết một cảnh truyện khoảng {n} từ về {topic}.",
    ),
}
REPLY = "Viết một bình luận trả lời bài đăng sau:"
DANGLING = {
    "và", "với", "của", "về", "là", "thì", "nhưng", "khi", "để", "cho", "trong", "ở", "có", "mà",
    "nên", "do", "từ", "tới", "đến", "như", "rằng", "vì", "nếu", "còn", "đã", "đang", "sẽ",
}


def stable01(*parts):
    """Stable uniform float in [0, 1) from the given parts."""
    raw = "|".join(str(part) for part in parts).encode("utf-8")
    return int.from_bytes(hashlib.blake2b(raw, digest_size=8).digest(), "big") / 2 ** 64


def _bigrams(tokens):
    return {tokens[i] + " " + tokens[i + 1] for i in range(len(tokens) - 1)}


class PoolGuard:
    """Eval-pool base ids plus a bigram index for near-duplicate text lookups."""

    def __init__(self, path):
        self.bases = set()
        self.token_sets = []
        self.index = defaultdict(list)
        for row in common.load_jsonl(path):
            rid = str(row.get("id") or "")
            self.bases.add(rid.split("#")[0])
            for field in ("draft", "reference"):
                text = (row.get(field) or "").strip()
                if not text:
                    continue
                tokens = common.syllables_in(text)
                if len(tokens) < 4:
                    continue
                position = len(self.token_sets)
                self.token_sets.append(set(tokens))
                for bigram in _bigrams(tokens):
                    self.index[bigram].append(position)

    def near(self, text, threshold=0.5):
        tokens = common.syllables_in(text)
        if len(tokens) < 4:
            return False
        own = set(tokens)
        candidates = set()
        for bigram in _bigrams(tokens):
            hits = self.index.get(bigram)
            if hits and len(hits) < 400:
                candidates.update(hits)
        for position in candidates:
            other = self.token_sets[position]
            inter = len(own & other)
            if inter and inter / len(own | other) >= threshold:
                return True
        return False


def _clean(text):
    text = (text or "").replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def gather(guard):
    items, seen, dropped = [], set(), Counter()

    def add(register, human_id, text):
        text = _clean(text)
        if register not in REGISTERS or not text:
            dropped["empty"] += 1
            return
        base = str(human_id or "").split("#")[0]
        if not base:
            dropped["empty"] += 1
            return
        if base in guard.bases:
            dropped["eval_pool_base"] += 1
            return
        if len(common.syllables_in(text)) < 15:
            dropped["short"] += 1
            return
        if len(text.split()) > 600:
            dropped["long"] += 1
            return
        if common.SCRIPT_BAD.search(text):
            dropped["script"] += 1
            return
        key = hashlib.sha1(common.norm(text).encode("utf-8")).hexdigest()
        if key in seen:
            dropped["duplicate"] += 1
            return
        if guard.near(text):
            dropped["near_pool"] += 1
            return
        seen.add(key)
        items.append({"id": str(human_id), "base": base, "register": register, "text": text})

    for row in common.load_jsonl(DATA / "social" / "clean.jsonl"):
        add(row.get("register"), row.get("id"), row.get("text"))
    for name in ("reuse-pairs.jsonl", "keep-pairs.jsonl"):
        for row in common.load_jsonl(DATA / name):
            add(row.get("register"), row.get("id"), row.get("target"))
    return items, dropped


def split_of(base, seed):
    point = stable01("split", seed, base)
    total = 0.0
    for name, share in SPLIT_SHARES:
        total += share
        if point < total:
            return name
    return SPLIT_SHARES[-1][0]


def topic_of(text):
    sentences = common.split_sentences(text) or [text]
    words, syllables = [], 0
    for token in sentences[0].split():
        count = len(common.syllables_in(token))
        if words and syllables + count > 25:
            break
        words.append(token)
        syllables += count
    while words and re.sub(r"\W+$", "", words[-1].lower()) in DANGLING:
        words.pop()
    if len(words) < 4:
        words = text.split()[:18]
    brief = " ".join(words).replace("{", "").replace("}", "")
    brief = re.sub(r"[\s,;:\-–—\"“”'`]+$", "", brief)
    return brief or text[:80]


def task_of(item, seed, has_reply_source):
    point = stable01("task", seed, item["id"])
    if point < 0.40:
        return "polish"
    if point < 0.85:
        return "free"
    if item["register"] == "social-comment" and has_reply_source:
        return "reply"
    return "free"


def reply_source(item, posts, seed):
    if not posts:
        return None
    start = int(stable01("post", seed, item["id"]) * len(posts))
    for step in range(len(posts)):
        post = posts[(start + step) % len(posts)]
        if post["base"] != item["base"]:
            return post
    return None


def build_prompt(item, seed, posts, rng, forced_task=None, id_prefix="", polish_suffix=""):
    target_words = max(30, min(300, len(item["text"].split())))
    post = reply_source(item, posts, seed) if item["register"] == "social-comment" else None
    task = forced_task or task_of(item, seed, post is not None)
    if task == "reply" and post is None:
        task = "free"
    if task == "polish":
        choices = POLISH + (REG_POLISH[item["register"]],)
        instruction = rng.choice(choices).rstrip() + "\n\n" + item["text"]
        if polish_suffix:
            instruction += polish_suffix
    elif task == "reply":
        instruction = REPLY + "\n\n" + post["text"]
    else:
        template = rng.choice(FREE[item["register"]])
        instruction = template.format(n=target_words, topic=topic_of(item["text"]))
    return {
        "id": id_prefix + item["id"],
        "split": item["split"],
        "register": item["register"],
        "task": task,
        "human_id": item["id"],
        "human_text": item["text"],
        "instruction": instruction,
        "messages": [{"role": "user", "content": instruction}],
        "length_words": target_words,
    }


def pick_register(groups, target, seed, split):
    """Weighted per-register quotas for one split, topped up or trimmed to target."""
    registers = [name for name in REGISTERS if groups.get(name)]
    if not registers:
        return []
    rng = random.Random(f"{seed}:{split}")
    weight = sum(REG_WEIGHT[name] for name in registers)
    picked = {}
    for name in registers:
        rng.shuffle(groups[name])
        quota = int(round(target * REG_WEIGHT[name] / weight))
        picked[name] = groups[name][:quota]
    total = sum(len(rows) for rows in picked.values())
    while total < target:
        grew = False
        for name in registers:
            if len(picked[name]) < len(groups[name]):
                picked[name].append(groups[name][len(picked[name])])
                total += 1
                grew = True
                if total >= target:
                    break
        if not grew:
            break
    while total > target:
        name = max(picked, key=lambda key: len(picked[key]))
        if not picked[name]:
            break
        picked[name].pop()
        total -= 1
    return [item for name in registers for item in picked[name]]


def plan_tasks(picked, allowed, posts):
    """Cycle the requested tasks over the picked items, skipping reply where it cannot work."""
    plan, cursor = {}, 0
    for item in picked:
        chosen = None
        for step in range(len(allowed)):
            task = allowed[(cursor + step) % len(allowed)]
            if task != "reply" or (item["register"] == "social-comment" and posts):
                chosen = task
                cursor = (cursor + step + 1) % len(allowed)
                break
        plan[item["id"]] = chosen or "free"
    return plan


def sample(items, targets, seed):
    by_split = defaultdict(lambda: defaultdict(list))
    for item in items:
        by_split[item["split"]][item["register"]].append(item)
    chosen = []
    for split, target in targets.items():
        chosen.extend(pick_register(by_split[split], target, seed, split))
    return chosen


def main():
    parser = argparse.ArgumentParser(description="Build prompts.jsonl from the human corpora.")
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    parser.add_argument("--only-split", default="", help="keep only this hash split")
    parser.add_argument("--tasks", default="", help="comma list: polish,free,reply")
    parser.add_argument("--n", type=int, default=0, help="prompt count, default the split target")
    parser.add_argument("--exclude-used", default="", help="skip human ids already in this jsonl")
    parser.add_argument("--id-prefix", default="", help="prefix for prompt ids")
    parser.add_argument("--polish-suffix", default="", help="text appended to polish instructions")
    args = parser.parse_args()

    custom = bool(args.only_split or args.tasks or args.n or args.exclude_used
                  or args.id_prefix or args.polish_suffix)
    if custom and args.only_split not in SPLIT_TARGETS:
        raise SystemExit("--only-split must name a split when scaling flags are used")
    allowed = [part.strip() for part in args.tasks.split(",") if part.strip()]
    unknown = set(allowed) - {"polish", "free", "reply"}
    if unknown:
        raise SystemExit(f"unknown tasks: {', '.join(sorted(unknown))}")

    guard = PoolGuard(DATA / "eval-pool.jsonl")
    items, dropped = gather(guard)
    for item in items:
        item["split"] = split_of(item["base"], args.seed)
    if custom:
        items = [item for item in items if item["split"] == args.only_split]
    if args.exclude_used:
        used_ids = {row.get("human_id") or row.get("id")
                    for row in common.load_jsonl(args.exclude_used)}
        items = [item for item in items if item["id"] not in used_ids]

    if custom:
        split = args.only_split
        target = args.n or SPLIT_TARGETS[split]
        groups = defaultdict(list)
        for item in items:
            groups[item["register"]].append(item)
        available = {name: len(groups[name]) for name in REGISTERS if groups.get(name)}
        picked = pick_register(groups, target, args.seed, split)
        posts_by_split = defaultdict(list)
        for item in items:
            if item["register"] == "social-post" and 6 <= len(item["text"].split()) <= 250:
                posts_by_split[item["split"]].append(item)
        posts = posts_by_split[split]
        plan = plan_tasks(picked, allowed, posts) if allowed else {}
        rng = random.Random(args.seed)
        rows = [build_prompt(item, args.seed, posts, rng, plan.get(item["id"]),
                             args.id_prefix, args.polish_suffix) for item in picked]
    else:
        picked = sample(items, SPLIT_TARGETS, args.seed)
        posts = defaultdict(list)
        for item in items:
            if item["register"] == "social-post" and 6 <= len(item["text"].split()) <= 250:
                posts[item["split"]].append(item)
        rng = random.Random(args.seed)
        rows = [build_prompt(item, args.seed, posts[item["split"]], rng) for item in picked]

    split_order = {name: index for index, name in enumerate(SPLIT_TARGETS)}
    register_order = {name: index for index, name in enumerate(REGISTERS)}
    rows.sort(key=lambda row: (split_order[row["split"]], register_order[row["register"]], row["id"]))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    by_split = Counter(row["split"] for row in rows)
    print(f"wrote {len(rows)} prompts -> {out}")
    if custom:
        used = Counter(row["register"] for row in rows)
        print(f"available human items: {len(items)}")
        for name in REGISTERS:
            if available.get(name) or used.get(name):
                print(f"  {name}: available {available.get(name, 0)}, used {used.get(name, 0)}")
        print(f"used human items: {len(rows)} of {len(items)} available")
        if len(rows) < target:
            print(f"warning: short by {target - len(rows)} prompts")
    else:
        for split, target in SPLIT_TARGETS.items():
            print(f"  {split}: {by_split[split]} (target {target})")
            if by_split[split] < target:
                print(f"warning: {split} short by {target - by_split[split]}")
        print("registers:", dict(Counter(row["register"] for row in rows)))
    print("tasks:", dict(Counter(row["task"] for row in rows)))
    print("dropped human rows:", dict(dropped))


if __name__ == "__main__":
    main()
