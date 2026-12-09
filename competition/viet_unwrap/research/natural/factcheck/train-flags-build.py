"""Build fact-check prompts for the two LLM-written pair pools that entered data/halo-v3g.

Prompt text is byte-identical to the calibration prompts (verified against factcheck/prompts.jsonl);
only SOURCE/REWRITE are filled from the pair rows.
"""
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from prompt import build_user  # noqa: E402

HEAD = """You are a meticulous fact-checking editor for Vietnamese text.

You are given SOURCE: a Vietnamese draft written in an AI-sounding style, and REWRITE: an attempt to make the same text read like an ordinary Vietnamese person wrote it.

Find the content that REWRITE adds, changes or drops, judging only against SOURCE.

Report three lists:
1. HARD_ITEMS: every number, date, name, place, quote, event or causal claim in REWRITE that is absent from SOURCE or contradicts it. One line per item.
2. SOFT_ITEMS: every feeling, scene detail, example, opinion or aside in REWRITE that SOURCE does not contain and that is not a checkable fact. One line per item.
3. DROPPED_ITEMS: every point, fact or qualifier from SOURCE that REWRITE loses or weakens. One line per item.

Rules:
- Ignore style, tone, register, idioms, sentence splits, reordering, and shortening that keeps the meaning.
- Spelling out what SOURCE already implies is a SOFT addition; inventing a concrete fact is a HARD one.
- Changing a number, name, date, subject or scope is HARD.
- Write "none" for an empty list. Keep each list to at most 6 short lines. Do not explain.

Answer in exactly this shape:

HARD_ITEMS:
- ...
SOFT_ITEMS:
- ...
DROPPED_ITEMS:
- ...
HARD: yes
SOFT: yes

The last two lines are the answer: HARD is yes when HARD_ITEMS has at least one item, SOFT is yes when SOFT_ITEMS has at least one item. Nothing may follow the second line.

"""
MID = "\n>>>\n\nREWRITE:\n<<<\n"
TAIL = "\n>>>\n"
SOURCES = {
    "teacher": ROOT / "research/natural/teacher/pairs.jsonl",
    "raft-j": ROOT / "research/natural/judge/select/engine/pairs-v3g.jsonl",
}
V3G = [ROOT / "data/halo-v3g/train.jsonl", ROOT / "data/halo-v3g/dev.jsonl"]
OUT_PROMPTS = Path(__file__).with_name("train-flags-prompts.jsonl")
OUT_ROWS = Path(__file__).with_name("train-flags-rows.jsonl")


def load(path):
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def md5(text):
    return hashlib.md5(text.encode("utf-8")).hexdigest()


def build_prompt(draft, target):
    return HEAD + "SOURCE:\n<<<\n" + draft + MID + target + TAIL


# split lookup: an identical (user, assistant) training row cannot be in both splits
split_of = {}
for path, split in zip(V3G, ["train", "dev"]):
    for row in load(path):
        msgs = row["prompt"]
        key = (msgs[0]["content"], msgs[1]["content"])
        if split_of.setdefault(key, split) != split:
            raise SystemExit(f"row in both splits: {hashlib.md5(msgs[1]['content'].encode()).hexdigest()}")

teacher_keys = set()
for pair in load(SOURCES["teacher"]):
    teacher_keys.add((pair["draft"], pair["target"]))

prompts, rows, seen = [], [], set()
for source, path in SOURCES.items():
    n = 0
    for pair in load(path):
        if source == "raft-j" and (pair["draft"], pair["target"]) in teacher_keys:
            continue  # teacher pool is a subset of the raft pool; check each pair once
        key = (build_user(pair["register"], pair["draft"]), pair["target"])
        split = split_of.get(key)
        if split is None:
            raise SystemExit(f"{source} pair not in data/halo-v3g: {pair['id']}")
        rowkey = f"{source}:{pair['id']}:{md5(pair['target'])[:8]}"
        if rowkey in seen:
            raise SystemExit(f"duplicate rowkey {rowkey}")
        seen.add(rowkey)
        prompts.append({"id": rowkey, "messages": [{"role": "user", "content": build_prompt(pair["draft"], pair["target"])}]})
        rows.append({"id": rowkey, "source": source, "row_id": pair["id"], "register": pair["register"],
                     "split": split, "draft_md5": md5(pair["draft"]), "target_md5": md5(pair["target"])})
        n += 1
    print(f"{source}: {n} pairs")

with OUT_PROMPTS.open("w", encoding="utf-8") as handle:
    for prompt in prompts:
        handle.write(json.dumps(prompt, ensure_ascii=False) + "\n")
with OUT_ROWS.open("w", encoding="utf-8") as handle:
    for row in rows:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")
by = {}
for row in rows:
    by.setdefault(row["source"], {})
    by[row["source"]][row["split"]] = by[row["source"]].get(row["split"], 0) + 1
print(f"wrote {len(prompts)} prompts; by source/split {json.dumps(by)}")
