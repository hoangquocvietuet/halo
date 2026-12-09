#!/usr/bin/env python3
"""Gate candidates, then let a pairwise LLM judge choose against greedy.

Two phases so a judge run sits between them:

    python3 research/natural/judge/judge_select.py prompts \
        --items research/natural/dev.jsonl --greedy research/natural/race/gens/v3b.jsonl \
        --samples research/natural/race/raw/v3b-k8-dev.jsonl \
        --extra gptoss=research/natural/race/gens/guided-gptoss-120b.jsonl \
        --out-dir research/natural/judge/select/jbest
    modal run research/natural/judge/modal_judge.py::rerank --prompts <dir>/round1.jsonl \
        --tag jbest-r1 --out <dir>/round1.out.jsonl
    python3 research/natural/judge/judge_select.py pick --out-dir <dir> \
        --judged <dir>/round1.out.jsonl --out-gens .../jbest.jsonl

`prompts` keeps at most --max-alts samples per item; named extras are always kept. An alternative
wins a round-1 pair by being preferred in both orders; two or more winners start a round robin,
which `pick` writes and a second `pick --judged2` resolves on consistent wins.
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
NAT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[2]))
sys.path.insert(0, str(NAT))

import common  # noqa: E402
import make_pair_prompts as mpp  # noqa: E402
import parse_pair  # noqa: E402
import select_best  # noqa: E402

KINDS = ("sample", "extra")


def norm(text):
    return " ".join((text or "").split())


def load_items(path, text_field):
    items = []
    for row in common.load_jsonl(path):
        rid = str(row.get("id") or "")
        if not rid:
            continue
        items.append({
            "id": rid,
            "draft": common.nfc(str(row.get(text_field) or "")).strip(),
            "register": row.get("register") or "",
            "task": row.get("task") or "",
        })
    return items


def load_outputs(path):
    return {str(row["id"]): common.nfc(str(row.get("output") or "")).strip()
            for row in common.load_jsonl(path) if str(row.get("id") or "")}


def load_samples(paths):
    grouped = {}
    for path in paths:
        for row in common.load_jsonl(path):
            rid = str(row.get("id") or "")
            if not rid:
                continue
            try:
                index = int(row.get("sample") or 0)
            except (TypeError, ValueError):
                index = 0
            grouped.setdefault(rid, []).append((index, common.nfc(str(row.get("text") or "")).strip()))
    for rows in grouped.values():
        rows.sort(key=lambda pair: pair[0])
    return grouped


def parse_extras(pairs):
    extras = []
    for spec in pairs or []:
        name, _, path = spec.partition("=")
        if not name or not path:
            raise SystemExit(f"--extra wants name=path, got {spec!r}")
        extras.append((name, load_outputs(path)))
    return extras


def build_candidates(item, greedy_text, samples, extras, max_alts):
    """Greedy first, then deduped samples (capped), then named extras."""
    seen = {norm(item["draft"]), norm(greedy_text)}
    alts = []
    for index, text in samples.get(item["id"], []):
        if len(alts) >= max_alts:
            break
        key = norm(text)
        if not key or key in seen:
            continue
        seen.add(key)
        alts.append({"alt": f"s{index}", "kind": "sample", "text": text})
    for name, by_id in extras:
        text = by_id.get(item["id"])
        if text is None:
            continue
        key = norm(text)
        if not key or key in seen:
            continue
        seen.add(key)
        alts.append({"alt": name, "kind": "extra", "text": text})
    return [{"alt": "greedy", "kind": "greedy", "text": greedy_text}] + alts


def gate_all(items, candidates, tau):
    drafts, texts = [], []
    for item in items:
        for cand in candidates[item["id"]]:
            drafts.append(item["draft"])
            texts.append(cand["text"])
    results = select_best.gate(drafts, texts, tau)
    at = 0
    for item in items:
        for cand in candidates[item["id"]]:
            numbers_ok, names_ok, cos_ok = results[at]
            at += 1
            cand["numbers_ok"] = bool(numbers_ok)
            cand["names_ok"] = bool(names_ok)
            cand["cos_ok"] = bool(cos_ok)
            cand["pass"] = bool(numbers_ok and names_ok and cos_ok)


def prompt_row(item, alt, order, first, second):
    return {
        "id": f"{item['id']}|{alt}|{order}",
        "item": item["id"],
        "alt": alt,
        "order": order,
        "register": item["register"],
        "task": "judge",
        "messages": [{"role": "user", "content": mpp.user_turn(
            item["register"], item["draft"], first, second)}],
    }


def write_jsonl(path, rows):
    with common.JsonlWriter(path) as writer:
        for row in rows:
            writer.write(row)


def round2_pairs(winners):
    return [(winners[i]["alt"], winners[j]["alt"]) for i in range(len(winners))
            for j in range(i + 1, len(winners))]


def round2_prompts(item, winners):
    rows = []
    by_alt = {cand["alt"]: cand["text"] for cand in winners}
    for left, right in round2_pairs(winners):
        rows.append({
            "id": f"{item['id']}|r2:{left}:{right}|ab",
            "item": item["id"], "alt": f"r2:{left}:{right}", "order": "ab",
            "register": item["register"], "task": "judge", "pair": [left, right],
            "messages": [{"role": "user", "content": mpp.user_turn(
                item["register"], item["draft"], by_alt[left], by_alt[right])}],
        })
        rows.append({
            "id": f"{item['id']}|r2:{right}:{left}|ba",
            "item": item["id"], "alt": f"r2:{right}:{left}", "order": "ba",
            "register": item["register"], "task": "judge", "pair": [right, left],
            "messages": [{"role": "user", "content": mpp.user_turn(
                item["register"], item["draft"], by_alt[right], by_alt[left])}],
        })
    return rows


def side(verdict, first, second):
    """Which of the two rewrites the verdict line picked."""
    if verdict not in (1, 2):
        return None
    return first if verdict == 1 else second


def fmt_counter(counter):
    return ", ".join(f"{key}={counter[key]}" for key in sorted(counter)) or "-"


def cmd_prompts(args):
    items = load_items(args.items, args.text_field)
    if not items:
        raise SystemExit(f"no items in {args.items}")
    greedy = load_outputs(args.greedy)
    missing = [item["id"] for item in items if item["id"] not in greedy]
    if missing:
        raise SystemExit(f"{len(missing)} items lack a greedy output: {missing[:5]}")
    samples = load_samples(args.samples or [])
    extras = parse_extras(args.extra)
    tau = select_best.load_tau(select_best.SCORER)

    candidates = {item["id"]: build_candidates(item, greedy[item["id"]], samples, extras,
                                               args.max_alts) for item in items}
    gate_all(items, candidates, tau)

    fails = {kind: Counter() for kind in ("greedy", "sample", "extra")}
    totals = Counter()
    for item in items:
        for cand in candidates[item["id"]]:
            totals[cand["kind"]] += 1
            if cand["pass"]:
                continue
            fails[cand["kind"]]["fail"] += 1
            for check in ("numbers", "names", "cos"):
                if not cand[f"{check}_ok"]:
                    fails[cand["kind"]][check] += 1

    prompts = []
    alt_passes = 0
    for item in items:
        cands = candidates[item["id"]]
        greedy_text = cands[0]["text"]
        for cand in cands[1:]:
            if not cand["pass"]:
                continue
            alt_passes += 1
            prompts.append(prompt_row(item, cand["alt"], "ab", greedy_text, cand["text"]))
            prompts.append(prompt_row(item, cand["alt"], "ba", cand["text"], greedy_text))

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(out_dir / "round1.jsonl", prompts)
    manifest = [{
        "id": item["id"], "draft": item["draft"], "register": item["register"],
        "task": item["task"], "greedy": candidates[item["id"]][0],
        "alternatives": candidates[item["id"]][1:],
    } for item in items]
    write_jsonl(out_dir / "candidates.jsonl", manifest)

    print(f"items {len(items)} | greedy {totals['greedy']} | sample {totals['sample']} "
          f"| extra {totals['extra']} | max_alts {args.max_alts}")
    for kind in ("greedy", "sample", "extra"):
        print(f"gate {kind}: {fmt_counter(fails[kind])} (of {totals[kind]})")
    sizes = [len(row["messages"][0]["content"]) for row in prompts] or [0]
    print(f"gate-passing alternatives {alt_passes} -> {len(prompts)} round-1 prompts "
          f"(chars mean {sum(sizes) // len(sizes)}, max {max(sizes)})")
    print(f"wrote {out_dir / 'round1.jsonl'} and {out_dir / 'candidates.jsonl'}")
    return 0


def load_verdicts(paths):
    out = {}
    for path in paths:
        for row in common.load_jsonl(path):
            rid = str(row.get("id") or "")
            if not rid:
                continue
            out[rid] = parse_pair.verdict_of(str(row.get("text") or ""))
    return out


def cmd_pick(args):
    out_dir = Path(args.out_dir)
    manifest_path = out_dir / "candidates.jsonl"
    if not manifest_path.is_file():
        raise SystemExit(f"missing {manifest_path}; run the prompts phase first")
    manifest = list(common.load_jsonl(manifest_path))
    kinds = set(args.kinds.split(","))
    unknown = kinds - set(KINDS)
    if unknown:
        raise SystemExit(f"unknown --kinds {sorted(unknown)}")
    verdicts = load_verdicts(args.judged)
    verdicts2 = load_verdicts(args.judged2 or [])

    stats = Counter()
    winner_hist = Counter()
    gate_greedy_fail = 0
    judged = 0
    pending = []
    resolved = {}

    for row in manifest:
        item = {"id": row["id"], "draft": row["draft"], "register": row["register"],
                "task": row["task"]}
        greedy = row["greedy"]
        if not greedy["pass"]:
            gate_greedy_fail += 1
        alts = [cand for cand in row["alternatives"] if cand["kind"] in kinds]
        winners = []
        for cand in alts:
            if not cand["pass"]:
                continue
            ab = verdicts.get(f"{item['id']}|{cand['alt']}|ab")
            if ab is None:
                continue
            judged += 1
            # a rewrite that loses the first order cannot win in both, so ba is only needed there
            if side(ab, greedy["alt"], cand["alt"]) == greedy["alt"]:
                continue
            ba = verdicts.get(f"{item['id']}|{cand['alt']}|ba")
            if ba is None:
                continue
            if side(ba, cand["alt"], greedy["alt"]) == cand["alt"]:
                winners.append(cand)
        winner_hist[len(winners)] += 1

        if len(winners) == 1:
            resolved[item["id"]] = (winners[0], 1)
            continue
        if winners and args.first_winner:
            resolved[item["id"]] = (winners[0], 1)
            continue
        if not winners:
            resolved[item["id"]] = (None, 0)
            continue
        pairs = round2_pairs(winners)
        missing2 = not all(
            f"{item['id']}|r2:{left}:{right}|ab" in verdicts2 and
            f"{item['id']}|r2:{right}:{left}|ba" in verdicts2
            for left, right in pairs)
        if missing2:
            pending.append((item, winners))
            continue
        wins = Counter()
        for left, right in pairs:
            ab = verdicts2.get(f"{item['id']}|r2:{left}:{right}|ab")
            ba = verdicts2.get(f"{item['id']}|r2:{right}:{left}|ba")
            ab_side = side(ab, left, right)
            ba_side = side(ba, right, left)
            if ab_side == left and ba_side == left:
                wins[left] += 1
            elif ab_side == right and ba_side == right:
                wins[right] += 1
        best = sorted(winners, key=lambda cand: (-wins[cand["alt"]],
                                                 [c["alt"] for c in row["alternatives"]].index(cand["alt"])))
        resolved[item["id"]] = (best[0], 1 + wins[best[0]["alt"]])

    if pending:
        prompts = []
        for item, winners in pending:
            prompts.extend(round2_prompts(item, winners))
        path = out_dir / f"round2-{'-'.join(sorted(kinds))}.jsonl"
        write_jsonl(path, prompts)
        winner_hist[0] += 0
        print(f"round 2 needed: {len(pending)} items -> {len(prompts)} prompts at {path}")
        print(f"winners histogram: {dict(sorted(winner_hist.items()))}")
        print("rerun pick with --judged2")
        return 0

    gens, pairs = [], []
    switched = 0
    for row in manifest:
        item_id = row["id"]
        pick, n_wins = resolved[item_id]
        if pick is None:
            text = row["greedy"]["text"]
        else:
            text = pick["text"]
            if pick["alt"] != "greedy":
                switched += 1
                pairs.append({"id": item_id, "draft": row["draft"], "target": pick["text"],
                              "register": row["register"], "task": row["task"],
                              "source": "raft-j", "winner": pick["alt"], "n_wins": n_wins})
        gens.append({"id": item_id, "output": text})

    write_jsonl(args.out_gens, gens)
    if args.out_pairs:
        write_jsonl(args.out_pairs, pairs)
    print(f"items {len(gens)} | judged alternatives {judged} | winners histogram "
          f"{dict(sorted(winner_hist.items()))}")
    print(f"switched {switched} ({100.0 * switched / max(len(gens), 1):.1f}%) "
          f"| greedy gate fail {gate_greedy_fail}")
    print(f"wrote {args.out_gens}" + (f" and {args.out_pairs}" if args.out_pairs else ""))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="phase", required=True)

    p = sub.add_parser("prompts", help="gate candidates and write round-1 judge prompts")
    p.add_argument("--items", type=Path, required=True)
    p.add_argument("--text-field", choices=("draft", "text"), default="draft")
    p.add_argument("--greedy", type=Path, required=True, help="jsonl {id, output}")
    p.add_argument("--samples", type=Path, action="append", help="jsonl {id, sample, text}")
    p.add_argument("--extra", action="append", help="name=jsonl {id, output}")
    p.add_argument("--max-alts", type=int, default=8)
    p.add_argument("--out-dir", type=Path, required=True)
    p.set_defaults(func=cmd_prompts)

    p = sub.add_parser("pick", help="resolve verdicts into gens and raft-j pairs")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--judged", type=Path, action="append", required=True,
                   help="judge output jsonl {id, text}")
    p.add_argument("--judged2", type=Path, action="append", help="round-2 judge output")
    p.add_argument("--kinds", default=",".join(KINDS))
    p.add_argument("--first-winner", action="store_true",
                   help="with 2+ round-1 winners take the lowest-index one instead of a round robin")
    p.add_argument("--out-gens", type=Path, required=True)
    p.add_argument("--out-pairs", type=Path)
    p.set_defaults(func=cmd_pick)

    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
