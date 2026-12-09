"""Build fact-check prompts for the modeb pairs (SOURCE=draft skeleton, REWRITE=target human text).

Prompt text is byte-identical to the calibration prompts in factcheck/train-flags-build.py.
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
PAIRS = HERE.parent / "pairs.jsonl"
DEV = HERE.parent / "dev.jsonl"
OUT_PROMPTS = HERE / "pairs-flags-prompts.jsonl"
OUT_ROWS = HERE / "pairs-flags-rows.jsonl"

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


def load(path):
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def build_prompt(draft, target):
    return HEAD + "SOURCE:\n<<<\n" + draft + MID + target + TAIL


dev_ids = {row["id"] for row in load(DEV)}
prompts, rows = [], []
for pair in load(PAIRS):
    prompts.append({"id": pair["id"],
                    "messages": [{"role": "user", "content": build_prompt(pair["draft"], pair["target"])}]})
    rows.append({"id": pair["id"], "register": pair["register"], "style": pair["style"],
                 "source": pair["source"], "in_dev": pair["id"] in dev_ids})

with OUT_PROMPTS.open("w", encoding="utf-8") as handle:
    for prompt in prompts:
        handle.write(json.dumps(prompt, ensure_ascii=False) + "\n")
with OUT_ROWS.open("w", encoding="utf-8") as handle:
    for row in rows:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")
print(f"wrote {len(prompts)} prompts, {sum(r['in_dev'] for r in rows)} in dev")
