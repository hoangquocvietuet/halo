#!/usr/bin/env python3
"""Build pairwise naturalness judge prompts from an items file and two gens files.

    python3 research/natural/judge/make_pair_prompts.py --items research/natural/dev.jsonl \
        --a research/natural/race/gens/v3b.jsonl --b research/natural/race/gens/best8-dselx.jsonl \
        --both-orders --out research/natural/judge/prompts/judge-ab.jsonl
"""
import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
DEFAULT_ITEMS = ROOT / "research" / "natural" / "dev.jsonl"
DEFAULT_A = ROOT / "research" / "natural" / "race" / "gens" / "v3b.jsonl"
DEFAULT_B = ROOT / "research" / "natural" / "race" / "gens" / "best8-dselx.jsonl"
DEFAULT_OUT = HERE / "prompts" / "judge-ab.jsonl"

REGISTER_WORDS = {
    "bao": "a news article",
    "blog": "a blog post",
    "forum": "a forum post",
    "social-post": "a Facebook post",
    "social-comment": "a social-media comment",
    "ke": "a personal narrative",
}

CRITERIA = (
    "Naturalness: would an ordinary Vietnamese person write this in this register? AI tells include "
    "formal connectors, sự/việc nominalisations, tidy one-idea sentences, a summarising or advice "
    "ending, chatbot preambles, and bookish words in a casual register; archaic or odd word choices "
    "and slang forced into a formal register are also unnatural. Facts: a changed or invented number, "
    "name, date or claim is a serious defect. Do not reward length; a rewrite that barely changes an "
    "AI-sounding text is not more natural."
)


def load_jsonl(path):
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def load_ids(path):
    raw = Path(path).read_text(encoding="utf-8").strip()
    if raw.startswith("["):
        return [str(x) for x in json.loads(raw)]
    return [line.strip() for line in raw.splitlines() if line.strip()]


def user_turn(register, original, first, second):
    words = REGISTER_WORDS.get(register)
    if words is None:
        raise SystemExit(f"unknown register {register!r}; known: {sorted(REGISTER_WORDS)}")
    return (
        "You are a native-level Vietnamese editor.\n\n"
        f"ORIGINAL is an AI-written draft. Rewrite 1 and Rewrite 2 are two attempts to make it read "
        f"as if an ordinary Vietnamese person wrote it in this register: {words}. Each rewrite keeps "
        "every fact.\n\n"
        f"Criteria: {CRITERIA}\n\n"
        f"ORIGINAL:\n{original}\n\n"
        f"Rewrite 1:\n{first}\n\n"
        f"Rewrite 2:\n{second}\n\n"
        "Answer with exactly one final line: `VERDICT: 1` or `VERDICT: 2` "
        "(the one you would actually post)."
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--items", default=str(DEFAULT_ITEMS))
    ap.add_argument("--a", default=str(DEFAULT_A))
    ap.add_argument("--b", default=str(DEFAULT_B))
    ap.add_argument("--ids", default="")
    ap.add_argument("--both-orders", action="store_true")
    ap.add_argument("--tag", default="", help="suffix prompt ids and tag rows with this candidate")
    ap.add_argument("--skip-identical", action="store_true")
    ap.add_argument("--name-a", default="")
    ap.add_argument("--name-b", default="")
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    args = ap.parse_args()

    items = load_jsonl(args.items)
    text_a = {row["id"]: row["output"] for row in load_jsonl(args.a)}
    text_b = {row["id"]: row["output"] for row in load_jsonl(args.b)}
    name_a = args.name_a or Path(args.a).stem
    name_b = args.name_b or Path(args.b).stem
    if args.ids:
        wanted = set(load_ids(args.ids))
        items = [row for row in items if row["id"] in wanted]
        missing = wanted - {row["id"] for row in items}
        if missing:
            raise SystemExit(f"{len(missing)} ids absent from {args.items}: {sorted(missing)[:5]}")
    missing = [row["id"] for row in items
               if row["id"] not in text_a or row["id"] not in text_b]
    if missing:
        raise SystemExit(f"{len(missing)} items have no rewrite: {missing[:5]}")

    orders = ["ab", "ba"] if args.both_orders else ["ab"]
    rows = []
    skipped = 0
    for item in items:
        original = item["draft"]
        if args.skip_identical and " ".join(text_a[item["id"]].split()) == " ".join(text_b[item["id"]].split()):
            skipped += 1
            continue
        for order in orders:
            if order == "ab":
                texts, systems = (text_a[item["id"]], text_b[item["id"]]), [name_a, name_b]
            else:
                texts, systems = (text_b[item["id"]], text_a[item["id"]]), [name_b, name_a]
            rows.append({
                "id": f"{item['id']}|{order}" + (f"|{args.tag}" if args.tag else ""),
                "candidate": args.tag or name_b,
                "split": "judge",
                "register": item["register"],
                "task": "judge",
                "order": order,
                "item": item["id"],
                "systems": systems,
                "messages": [{"role": "user", "content": user_turn(
                    item["register"], original, texts[0], texts[1])}],
            })
    if len({row["id"] for row in rows}) != len(rows):
        raise SystemExit("duplicate prompt ids")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    sizes = [len(row["messages"][0]["content"]) for row in rows]
    if args.skip_identical:
        print(f"skipped identical: {skipped}")
    print(f"items {len(items)} x {len(orders)} order(s) -> {len(rows)} prompts")
    print(f"prompt chars: min {min(sizes)} mean {sum(sizes) // len(sizes)} max {max(sizes)}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
