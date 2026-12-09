#!/usr/bin/env python3
"""Clean and filter teacher rewrites into build_v3c --raft-pairs rows."""
import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "research/natural"))
sys.path.insert(0, str(ROOT / "research/natural/race"))
import common  # noqa: E402
from convert_edit import clean  # noqa: E402
from select_best import gate, load_tau  # noqa: E402
from score_natural import names_ok as names_ok_fn  # noqa: E402

META_START = re.compile(
    r"^\s*(đây là|dưới đây là|sau đây là|bản (viết lại|chỉnh sửa|dịch)|"
    r"đoạn văn (đã )?(viết lại|chỉnh sửa)|tôi đã|mình đã|theo yêu cầu)", re.I)
META_ANY = re.compile(
    r"<think\b|thinking process|^\s*(hmm+|để (tôi|mình) (viết|chỉnh|sửa)|tôi sẽ viết|"
    r"mình sẽ viết|phân tích|bước \d)\b", re.I | re.M)
OPTION_LINE = re.compile(r"^\s*(\*\*)?(phương án|cách|lựa chọn|option)\s*\d*\s*[:.)]", re.I | re.M)
TRAILING_OFFER = re.compile(
    r"(nếu bạn (cần|có|muốn)|bạn có muốn|cho (tôi|mình) biết|tôi có thể giúp|"
    r"cần thêm thông tin|hy vọng (bạn|rằng)|mong bạn (hài lòng|thấy hài lòng))", re.I)


def has_meta(text):
    if META_START.match(text) or META_ANY.search(text):
        return True
    if OPTION_LINE.search(text):
        return True
    return bool(TRAILING_OFFER.search(text[-240:]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, default=HERE / "raw-guided-qwen3-32b.jsonl")
    ap.add_argument("--items", type=Path, default=HERE / "items.jsonl")
    ap.add_argument("--out", type=Path, default=HERE / "pairs.jsonl")
    ap.add_argument("--scorer", type=Path, default=ROOT / "research/natural/scorer.json")
    ap.add_argument("--no-gate", action="store_true")
    ap.add_argument("--no-cos", action="store_true",
                    help="skip the bge cosine gate (numbers and names still checked)")
    args = ap.parse_args()

    items = {str(row["id"]): row for row in common.load_jsonl(args.items)}
    raw = list(common.load_jsonl(args.raw))
    drops = Counter()
    by_gen = defaultdict(Counter)
    pairs, gate_rows = [], []
    for row in raw:
        rid = str(row.get("id") or "")
        item = items.get(rid)
        gen = (item or {}).get("generator") or row.get("generator") or "?"
        def drop(reason):
            drops[reason] += 1
            by_gen[gen][reason] += 1
        if item is None:
            drop("unknown_id")
            continue
        target = clean(row.get("text"))
        draft = str(item.get("draft") or "")
        if not target:
            drop("empty")
            continue
        if has_meta(target):
            drop("meta")
            continue
        if common.norm(draft) == common.norm(target):
            drop("identical")
            continue
        d_syl = len(common.syllables_in(draft))
        ratio = len(common.syllables_in(target)) / d_syl if d_syl else 0.0
        if not 0.5 <= ratio <= 2.0:
            drop("length_ratio")
            continue
        pairs.append({"id": rid, "draft": draft.strip(), "target": target,
                      "register": item.get("register") or "", "task": item.get("task") or "",
                      "split": item.get("split") or "", "generator": gen,
                      "source": "teacher-q32"})
    if pairs and not args.no_gate:
        if args.no_cos:
            checks = [(common.numbers(p["target"]) == common.numbers(p["draft"]),
                       names_ok_fn(p["draft"], p["target"]), True) for p in pairs]
        else:
            tau = load_tau(args.scorer)
            checks = gate([p["draft"] for p in pairs], [p["target"] for p in pairs], tau)
        kept = []
        for pair, (numbers_ok, names_ok, cos_ok) in zip(pairs, checks):
            gen = pair["generator"]
            if not numbers_ok:
                drops["gate_numbers"] += 1
                by_gen[gen]["gate_numbers"] += 1
            if not names_ok:
                drops["gate_names"] += 1
                by_gen[gen]["gate_names"] += 1
            if not cos_ok:
                drops["gate_cos"] += 1
                by_gen[gen]["gate_cos"] += 1
            if numbers_ok and names_ok and cos_ok:
                kept.append(pair)
        pairs = kept
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as handle:
        for pair in pairs:
            handle.write(json.dumps(pair, ensure_ascii=False) + "\n")
    side = {"raw_rows": len(raw), "kept": len(pairs), "drops": dict(sorted(drops.items())),
            "by_generator": {name: dict(sorted(c.items())) for name, c in sorted(by_gen.items())}}
    (HERE / "drops.json").write_text(json.dumps(side, ensure_ascii=False, indent=2) + "\n",
                                     encoding="utf-8")
    print(f"raw {len(raw)} -> pairs {len(pairs)}")
    print("drops: " + (", ".join(f"{k}={v}" for k, v in sorted(drops.items())) or "-"))
    for name, counter in sorted(by_gen.items()):
        print(f"  {name}: " + (", ".join(f"{k}={v}" for k, v in sorted(counter.items())) or "-"))


if __name__ == "__main__":
    main()
