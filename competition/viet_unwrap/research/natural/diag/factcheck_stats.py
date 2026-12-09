#!/usr/bin/env python3
"""Target-side addition stats for the v3g mix, the dev race outputs and the mode-B pool.

Writes stats.json next to this file. Prints counts only, never row text.
"""
import json
import re
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "research" / "natural"))
import common  # noqa: E402

NATURAL = ROOT / "research" / "natural"
DATA = ROOT / "data"

# Digit groups joined by . , / or a dash: 1.200, 6,5, 12/3, 4-2, 2019-2020.
NUMBER = re.compile(r"\d+(?:[.,/\-\u2013\u2014]\d+)+|\d+")
THOUSANDS = re.compile(r"\d{1,3}(?:\.\d{3})+")
# Straight and curly double quotes plus guillemets, one line at a time.
QUOTE = re.compile(r'"([^"\n]{2,})"|\u201c([^\u201d\n]{2,})\u201d|\u00ab([^\u00bb\n]{2,})\u00bb')
NON_ALNUM = re.compile(r"[^0-9a-z\u00c0-\u1ef9\s]+")
# 4 - 2, 12 / 3 and 2019 - 2020 are one number token however the spaces fall.
JOIN_SEPARATORS = re.compile(r"(?<=\d)\s*([.,/\-\u2013\u2014])\s*(?=\d)")

# Capitalised function words, pronouns and time nouns that are not names.
STOP_NAMES = frozenset("""
tôi tao tớ mình bạn anh chị em ông bà cô chú bác họ chúng và nhưng nếu thì vì do để cho khi còn
với hoặc tuy mặc song sau trước hôm nay ngày tháng năm lúc sáng chiều tối đêm trưa trong ngoài
trên dưới giữa theo có không chưa đây đó kia ấy vậy thế rồi một hai ba bốn năm sáu bảy tám chín
mười các những mỗi mọi cả chỉ cũng đã đang sẽ phải nên vẫn cứ rất quá lắm hơi nhất nhiều ít vài
mấy ai gì sao nào đâu ở tại bởi nhờ dù giá hình kiểu chắc thật đúng sai tốt xấu mới cũ thêm bớt
""".split())


def number_variants(tok):
    """Raw form, the decimal-comma/dot swaps, and the 1.200 -> 1200 reading."""
    variants = {tok}
    if "." in tok or "," in tok:
        variants.add(tok.replace(".", ","))
        variants.add(tok.replace(",", "."))
    variants.add(THOUSANDS.sub(lambda m: m.group(0).replace(".", ""), tok))
    return variants


def number_tokens(text):
    """Raw readings with and without joining separators that spaces split (4 - 2, 12 / 3)."""
    text = common.nfc(text)
    return set(NUMBER.findall(text)) | set(NUMBER.findall(JOIN_SEPARATORS.sub(r"\1", text)))


def number_index(text):
    """Every number a reader would accept as present: tokens, their variants and digit groups."""
    index = set()
    for tok in number_tokens(text):
        index |= number_variants(tok)
        index |= set(re.findall(r"\d+", tok))
    return index


def number_extra(target, draft_index):
    extras = []
    for tok in number_tokens(target):
        if number_variants(tok) & draft_index:
            continue
        groups = re.findall(r"\d+", tok)
        # A range or a date is one fact even when the draft spaces it out; a decimal is not.
        if any(sep in tok for sep in "-\u2013\u2014/") and groups \
                and all(group in draft_index for group in groups):
            continue
        extras.append(tok)
    return extras


def quote_spans(text):
    spans = []
    for match in QUOTE.finditer(common.nfc(text)):
        spans.extend(group for group in match.groups() if group)
    return spans


def quote_key(text):
    """Letters, digits and spaces only: a re-punctuated quote still matches."""
    return NON_ALNUM.sub("", common.nfc(text).lower()).strip()


def _sentence_starts(line):
    starts = {0}
    for match in common.BREAK.finditer(line):
        pos = match.end()
        while pos < len(line) and line[pos].isspace():
            pos += 1
        starts.add(pos)
    return starts


def name_tokens(text):
    """Capitalised syllables that are not sentence-initial, minus the function-word stoplist."""
    out = []
    for line in common.nfc(text).split("\n"):
        starts = _sentence_starts(line)
        first = True
        for match in common.WORD.finditer(line):
            if first:
                first = False
                continue
            if match.start() in starts:
                continue
            tok = match.group(0)
            if tok[0].isupper() and tok.lower() not in STOP_NAMES:
                out.append(tok.lower())
    return out


def pair_stats(draft, target):
    number_extras = number_extra(target, number_index(draft))
    draft_names = set(name_tokens(draft))
    name_extra = [tok for tok in name_tokens(target) if tok not in draft_names]
    draft_quotes = quote_key(draft)
    quote_extra = [span for span in quote_spans(target) if quote_key(span) not in draft_quotes]
    draft_syllables = len(common.syllables_in(draft))
    target_syllables = len(common.syllables_in(target))
    return {
        "number_extra": len(number_extras),
        "name_extra": len(name_extra),
        "quote_extra": len(quote_extra),
        "ratio": (target_syllables / draft_syllables) if draft_syllables else None,
        "draft_syllables": draft_syllables,
        "target_syllables": target_syllables,
    }


def quantile(values, q):
    if not values:
        return None
    ordered = sorted(values)
    pos = (len(ordered) - 1) * q
    low = int(pos)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (pos - low)


def aggregate(rows):
    n = len(rows)
    ratios = [row["ratio"] for row in rows if row["ratio"] is not None]

    def share(key, threshold=0):
        hits = sum(1 for row in rows if row[key] > threshold)
        return {"pairs": hits, "share": round(hits / n, 4) if n else 0.0}

    def median(key):
        values = [row[key] for row in rows if row.get(key) is not None]
        return round(statistics.median(values), 2) if values else None

    return {
        "pairs": n,
        "number_added": share("number_extra"),
        "name_added": share("name_extra"),
        "quote_added": share("quote_extra"),
        "ratio_gt_1_3": {"pairs": sum(1 for value in ratios if value > 1.3),
                         "share": round(sum(1 for value in ratios if value > 1.3) / len(ratios), 4)
                         if ratios else 0.0},
        "median_ratio": round(statistics.median(ratios), 4) if ratios else None,
        "ratio_p10": round(quantile(ratios, 0.1), 4) if ratios else None,
        "ratio_p90": round(quantile(ratios, 0.9), 4) if ratios else None,
        "median_source_syllables": median("draft_syllables"),
        "median_target_syllables": median("target_syllables"),
    }


def row_parts(row):
    user = row["prompt"][0]["content"]
    draft = user.split("<doan-van>\n", 1)[1].rsplit("\n</doan-van>", 1)[0]
    return draft, row["prompt"][-1]["content"]


def load(path):
    return list(common.load_jsonl(path))


def match_index(pairs):
    index = defaultdict(set)
    for row in pairs:
        index[common.norm(row["draft"])].add(common.norm(row["target"]))
    return index


def v3g_train():
    v3_rows = load(DATA / "halo" / "train.jsonl")
    meta = load(DATA / "halo" / "train-meta.jsonl")
    mix = load(DATA / "halo-v3g" / "train.jsonl")
    assert len(v3_rows) == len(meta), "v3 train/meta length mismatch"
    identical = 0
    for left, right in zip(v3_rows, mix):
        if row_parts(left) == row_parts(right):
            identical += 1
    if identical != len(v3_rows):
        raise SystemExit(f"v3 block not copied verbatim: {identical}/{len(v3_rows)}")

    teacher_index = match_index(load(NATURAL / "teacher" / "pairs.jsonl"))
    judge_index = match_index(load(NATURAL / "judge" / "select" / "engine" / "pairs.jsonl"))
    groups = defaultdict(list)
    counts = Counter()
    identity = Counter()
    for row, info in zip(v3_rows, meta):
        draft, target = row_parts(row)
        kind = info["kind"]
        groups[kind].append(pair_stats(draft, target))
        counts[kind] += 1
        identity[kind] += common.norm(draft) == common.norm(target)
    unmatched = 0
    for row in mix[len(v3_rows):]:
        draft, target = row_parts(row)
        draft_key, target_key = common.norm(draft), common.norm(target)
        if target_key in teacher_index.get(draft_key, ()):
            label = "teacher"
        elif target_key in judge_index.get(draft_key, ()):
            label = "raft-j"
        else:
            label = "unknown"
            unmatched += 1
        groups[label].append(pair_stats(draft, target))
        counts[label] += 1
        identity[label] += common.norm(draft) == common.norm(target)
    order = ["gold", "reuse", "keep", "soc", "t1", "t2", "teacher", "raft-j", "unknown"]
    out = {"rows": len(mix), "v3_rows": len(v3_rows), "added_rows": len(mix) - len(v3_rows),
           "v3_block_verbatim": identical, "unmatched_added": unmatched,
           "counts": {name: counts[name] for name in order if counts[name]},
           "norm_identical": {name: identity[name] for name in order if counts[name]},
           "by_source": {name: aggregate(groups[name]) for name in order if groups[name]},
           "all": aggregate([row for rows in groups.values() for row in rows]),
           "all_excluding_keep": aggregate([row for name, rows in groups.items() if name != "keep"
                                            for row in rows])}
    return out


def race_dev():
    dev = load(NATURAL / "dev.jsonl")
    drafts = {row["id"]: row["draft"] for row in dev}
    out = {"dev_rows": len(dev), "by_model": {}}
    for model in ("v3b", "v3e", "v3g"):
        rows = load(NATURAL / "race" / "gens" / f"{model}-1024.jsonl")
        stats = []
        missing = 0
        for row in rows:
            draft = drafts.get(row["id"])
            if draft is None or not (row.get("output") or "").strip():
                missing += 1
                continue
            stats.append(pair_stats(draft, row["output"]))
        block = aggregate(stats)
        block["missing"] = missing
        out["by_model"][model] = block
    return out


def mode_b():
    llm_files = ["llm-texts.jsonl", "llm-texts-polish2.jsonl"]
    prompt_files = ["prompts.jsonl", "prompts-polish2.jsonl"]
    excluded_ids, excluded_bases = set(), set()
    for name in prompt_files + llm_files:
        for row in common.load_jsonl(NATURAL / name):
            if row.get("split") in ("dev", "holdout"):
                human_id = str(row.get("human_id") or "")
                excluded_ids.add(human_id)
                excluded_bases.add(human_id.split("#")[0])
    for name in ("dev.jsonl", "holdout.jsonl"):
        for row in common.load_jsonl(NATURAL / name):
            rid = str(row.get("id") or "")
            excluded_ids.add(rid)
            excluded_bases.add(rid.split("#")[0])

    kept = []
    identity_rows = 0
    identity_violations = 0
    excluded = Counter()
    per_file = Counter()
    for name in llm_files:
        for row in common.load_jsonl(NATURAL / name):
            per_file[name] += 1
            human_id = str(row.get("human_id") or "")
            if row.get("split") in ("dev", "holdout"):
                excluded["split"] += 1
                continue
            if human_id in excluded_ids or human_id.split("#")[0] in excluded_bases:
                excluded["human_id"] += 1
                continue
            human = (row.get("human_text") or "").strip()
            llm = (row.get("text") or "").strip()
            if not human or not llm:
                excluded["empty"] += 1
                continue
            stats = pair_stats(llm, human)
            if common.norm(llm) == common.norm(human):
                identity_rows += 1
                if stats["number_extra"] or stats["name_extra"] or stats["quote_extra"]:
                    identity_violations += 1
            kept.append({"file": name, "split": row.get("split"), "task": row.get("task"), **stats})

    def group(key):
        buckets = defaultdict(list)
        for row in kept:
            buckets[row[key]].append(row)
        return buckets

    by_task = group("task")
    by_file = group("file")
    by_split_task = defaultdict(list)
    for row in kept:
        by_split_task[f"{row['split']}/{row['task']}"].append(row)
    split_counts = Counter(f"{row['split']}/{row['task']}" for row in kept)
    return {
        "input_rows": dict(per_file),
        "excluded": dict(excluded),
        "excluded_id_count": len(excluded_ids),
        "kept_rows": len(kept),
        "identity_rows": identity_rows,
        "identity_violations": identity_violations,
        "rows_by_split_task": dict(sorted(split_counts.items())),
        "by_task": {name: aggregate(rows) for name, rows in sorted(by_task.items())},
        "by_file": {name: aggregate(rows) for name, rows in sorted(by_file.items())},
        "by_split_task": {name: aggregate(rows) for name, rows in sorted(by_split_task.items())},
        "all": aggregate(kept),
    }


def validation():
    """Synthetic cases plus identity rows: a matcher must never flag an unchanged text."""
    cases = [
        ("Giá 6.5 triệu đồng", "Giá 6,5 triệu đồng", False),
        ("1.200 người tham gia", "1200 người tham gia", False),
        ("thắng 4 - 2", "thắng 4-2", False),
        ("ngày 12/3/2024", "ngày 12 tháng 3 năm 2024", False),
        ("không có số liệu", "năm 2025 có 37 ca", True),
        ("Hà Nội đông người", "Hà Nội rất đông người", False),
        ("Anh nói \"tôi về\"", "Anh nói \u201cTôi về!\u201d", False),
        ("Anh không nói gì", "Anh nói \"tôi về\"", True),
    ]
    out = []
    for draft, target, expected in cases:
        stats = pair_stats(draft, target)
        got = bool(stats["number_extra"] or stats["name_extra"] or stats["quote_extra"])
        out.append({"draft": draft, "target": target, "expect_added": expected,
                    "got_added": got, "number_extra": stats["number_extra"],
                    "name_extra": stats["name_extra"], "quote_extra": stats["quote_extra"],
                    "pass": got == expected})
    return out


def main():
    stats = {
        "tool": "research/natural/diag/factcheck_stats.py",
        "notes": {
            "unit": "syllables (common.syllables_in) for every length ratio",
            "number_token": "digit groups joined by . , / or dash; 6,5 matches 6.5; 1.200 matches 1200",
            "name_proxy": "capitalised syllables, not sentence-initial, minus a function-word stoplist",
            "quote_span": "text inside straight/curly double quotes or guillemets; matched on letters+digits only",
            "share_denominator": "pairs in the group",
            "direction": "v3g/race: target vs draft; mode_b: human_text vs llm text",
        },
        "v3g_train": v3g_train(),
        "race_dev": race_dev(),
        "mode_b": mode_b(),
    }
    stats["validation"] = {"cases": validation(),
                           "synthetic_passed": sum(1 for case in validation() if case["pass"]),
                           "synthetic_total": len(validation())}
    out = HERE / "stats.json"
    out.write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out}")
    for name, block in stats["v3g_train"]["by_source"].items():
        print(f"  v3g {name}: n={block['pairs']} num={block['number_added']['share']} "
              f"name={block['name_added']['share']} quote={block['quote_added']['share']} "
              f"r>1.3={block['ratio_gt_1_3']['share']} med={block['median_ratio']}")
    for name, block in stats["race_dev"]["by_model"].items():
        print(f"  race {name}: n={block['pairs']} num={block['number_added']['share']} "
              f"name={block['name_added']['share']} quote={block['quote_added']['share']} "
              f"r>1.3={block['ratio_gt_1_3']['share']} med={block['median_ratio']}")
    for name, block in stats["mode_b"]["by_task"].items():
        print(f"  modeB {name}: n={block['pairs']} num={block['number_added']['share']} "
              f"name={block['name_added']['share']} quote={block['quote_added']['share']} "
              f"med={block['median_ratio']}")
    print("  modeB rows:", stats["mode_b"]["rows_by_split_task"])
    print("  modeB excluded:", stats["mode_b"]["excluded"], "kept", stats["mode_b"]["kept_rows"])
    print("  v3g identity:", stats["v3g_train"]["norm_identical"])
    print("  v3g all_excluding_keep:", stats["v3g_train"]["all_excluding_keep"])
    print("  validation:", stats["validation"]["synthetic_passed"], "/",
          stats["validation"]["synthetic_total"], "identity violations",
          stats["mode_b"]["identity_violations"], "of", stats["mode_b"]["identity_rows"])


if __name__ == "__main__":
    main()
