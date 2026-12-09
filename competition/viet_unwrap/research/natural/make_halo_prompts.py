#!/usr/bin/env python3
"""Build vLLM prompts whose messages equal the Halo SFT rows, minus the assistant turn.

    python research/natural/make_halo_prompts.py --items research/natural/dev.jsonl \
        --text-field draft --out research/natural/halo-prompts-dev.jsonl
    python research/natural/make_halo_prompts.py --items research/natural/llm-texts.jsonl \
        --text-field text --splits engine --out research/natural/halo-prompts-engine.jsonl

The user turn comes from prompt.build_messages, the call to_halo.package writes into every
training row; eval/run_eval.py renders that same call with add_generation_prompt=True.
"""
import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT))
import common  # noqa: E402
import prompt  # noqa: E402


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--items", type=Path, required=True, help="jsonl with the draft text and register")
    ap.add_argument("--text-field", choices=("draft", "text"), default="draft",
                    help="field holding the draft: draft for dev.jsonl, text for llm-texts.jsonl")
    ap.add_argument("--splits", default="", help="comma list of split values to keep (default: all)")
    ap.add_argument("--out", type=Path, required=True, help="prompts jsonl for gen_llm_modal.py")
    return ap.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if not args.items.is_file():
        raise SystemExit(f"items file missing: {args.items}")
    wanted = {part.strip() for part in args.splits.split(",") if part.strip()}
    rows, dropped = [], 0
    for item in common.load_jsonl(args.items):
        rid = str(item.get("id") or "")
        if not rid:
            dropped += 1
            continue
        if wanted and (item.get("split") or "") not in wanted:
            continue
        draft = str(item.get(args.text_field) or "")
        if not draft.strip():
            dropped += 1
            continue
        rows.append({
            "id": rid,
            "split": item.get("split") or "",
            "register": item.get("register") or "",
            "task": item.get("task") or "",
            "messages": prompt.build_messages(item.get("register") or "", draft),
        })
    if not rows:
        raise SystemExit(f"no prompts built from {args.items}")
    with common.JsonlWriter(args.out) as writer:
        for row in rows:
            writer.write(row)
    print(f"wrote {len(rows)} prompts -> {args.out} (dropped {dropped} empty/id-less rows)")
    first = rows[0]
    sizes = ", ".join(f"{m['role']}={len(m['content'])} chars" for m in first["messages"])
    print(f"example {first['id']}: {sizes}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
