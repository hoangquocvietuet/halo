#!/usr/bin/env python3
"""Pick the least LLM-like gated sample per item and write gens and/or RAFT pairs.

    python research/natural/select_best.py --samples research/natural/llm-raw/v3b-dev.jsonl \
        --items research/natural/dev.jsonl --text-field draft --out-gens /tmp/v3b-dev.jsonl
    python research/natural/select_best.py --samples research/natural/llm-raw/v3b-engine.jsonl \
        --items research/natural/llm-texts.jsonl --text-field text \
        --out-pairs research/natural/raft-pairs.jsonl

Samples must pass score_natural's gate (numbers, relaxed names, bge-m3 cos >= scorer tau); the
survivor with the lowest P(LLM) wins, and only if it beats the draft by --min-gain. Cheap checks
run first and cos is computed in P order until the first pass, batched as draft/candidate rounds.
The deval criterion is a diagnostic; dselx is the neural selector trained on the dsel split; dsel is the default selector.
"""
import argparse
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
import common  # noqa: E402
import detectors  # noqa: E402
import score_natural  # noqa: E402

SCORER = HERE / "scorer.json"


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--samples", type=Path, required=True, help="jsonl {id, sample, text}")
    ap.add_argument("--items", type=Path, required=True, help="jsonl with the draft field")
    ap.add_argument("--text-field", choices=("draft", "text"), default="draft",
                    help="field holding the draft: draft for dev.jsonl, text for llm-texts.jsonl")
    ap.add_argument("--criterion", choices=("dsel", "dselx", "deval"), default="dsel")
    ap.add_argument("--min-gain", type=float, default=0.0,
                    help="required P(LLM) drop below the draft (0 keeps ties)")
    ap.add_argument("--scorer", type=Path, default=SCORER)
    ap.add_argument("--out-gens", type=Path, help="jsonl {id, output}, draft fallback included")
    ap.add_argument("--out-pairs", type=Path, help="jsonl {id, draft, target, ...} for kept items")
    args = ap.parse_args(argv)
    if args.out_gens is None and args.out_pairs is None:
        ap.error("give --out-gens, --out-pairs, or both")
    return args


def load_tau(path):
    path = Path(path)
    if not path.is_file():
        raise SystemExit(f"scorer file missing: {path}; run score_natural.py --calibrate first")
    return float(json.loads(path.read_text(encoding="utf-8"))["tau"])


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


def load_samples(path):
    grouped = defaultdict(list)
    total = 0
    for row in common.load_jsonl(path):
        rid = str(row.get("id") or "")
        if not rid:
            continue
        total += 1
        try:
            index = int(row.get("sample") or 0)
        except (TypeError, ValueError):
            index = 0
        grouped[rid].append((index, common.nfc(str(row.get("text") or "")).strip()))
    for rows in grouped.values():
        rows.sort(key=lambda pair: pair[0])
    return grouped, total


def gate(drafts, texts, tau):
    """score_natural's gate: number set, relaxed names, bge-m3 cos against the draft."""
    drafts = [common.nfc(draft) for draft in drafts]
    texts = [common.nfc(text) for text in texts]
    scores = detectors.cos_sim(texts, drafts)
    out = []
    for draft, text, score in zip(drafts, texts, scores):
        value = float(score) if score is not None else float("nan")
        cos_ok = (value if math.isfinite(value) else 0.0) >= tau
        out.append((common.numbers(text) == common.numbers(draft),
                    score_natural.names_ok(draft, text), cos_ok))
    return out


class CosWalk:
    """bge-m3 cosine per aligned pair, with draft vectors kept across rounds.

    detectors.cos_sim re-embeds every text of a call, so the lazy walk embeds all drafts once
    and then batches the r-th best candidate of every unresolved item.
    """

    def __init__(self):
        self.drafts = {}

    def embed_drafts(self, texts):
        todo = list(dict.fromkeys(text for text in texts if text not in self.drafts))
        if not todo:
            return
        vectors = detectors._bge().encode(todo, batch_size=16, normalize_embeddings=True,
                                          convert_to_numpy=True, show_progress_bar=False)
        for text, vector in zip(todo, vectors):
            self.drafts[text] = vector

    def scores(self, drafts, candidates):
        import numpy as np

        unique = list(dict.fromkeys(candidates))
        vectors = detectors._bge().encode(unique, batch_size=16, normalize_embeddings=True,
                                          convert_to_numpy=True, show_progress_bar=False)
        by_text = dict(zip(unique, vectors))
        out = []
        for draft, candidate in zip(drafts, candidates):
            value = float(by_text[candidate] @ self.drafts[draft])
            out.append(float(np.clip(value, -1.0, 1.0)))
        return out


def probabilities(texts, criterion):
    if criterion == "deval":
        return [float(p) for p in detectors.deval_p_llm(list(texts))]
    if criterion == "dselx":
        return [float(p) for p in detectors.dselx_p_llm(list(texts))]
    return [float(p) for p in detectors.dsel_p_llm(list(texts))]


def main(argv=None):
    args = parse_args(argv)
    tau = load_tau(args.scorer)
    items = load_items(args.items, args.text_field)
    if not items:
        raise SystemExit(f"no items in {args.items}")
    if not args.samples.is_file():
        raise SystemExit(f"samples file missing: {args.samples}")
    samples, n_samples = load_samples(args.samples)
    if not n_samples:
        raise SystemExit(f"no samples in {args.samples}")
    drops = Counter()
    entries = []
    for item in items:
        raw = samples.get(item["id"], [])
        if not raw:
            drops["missing"] += 1
        candidates = []
        for sample_index, text in raw:
            if not text:
                drops["empty"] += 1
                continue
            if text == item["draft"]:
                drops["identical"] += 1
                continue
            candidates.append((sample_index, text))
        entries.append({"item": item, "candidates": candidates, "survivors": []})

    for entry in entries:
        draft = entry["item"]["draft"]
        for sample_index, text in entry["candidates"]:
            numbers_ok = common.numbers(text) == common.numbers(draft)
            names_ok = score_natural.names_ok(draft, text)
            if numbers_ok and names_ok:
                entry["survivors"].append((sample_index, text))
                continue
            if not numbers_ok:
                drops["numbers"] += 1
            if not names_ok:
                drops["names"] += 1

    scored = [(i, entry) for i, entry in enumerate(entries) if entry["survivors"]]
    inputs = [entry["item"]["draft"] for _, entry in scored]
    inputs += [text for _, entry in scored for _, text in entry["survivors"]]
    probs = probabilities(inputs, args.criterion) if inputs else []
    p_draft = {i: probs[pos] for pos, (i, _) in enumerate(scored)}
    ordered = {}
    at = len(scored)
    for i, entry in scored:
        rows = []
        for sample_index, text in entry["survivors"]:
            rows.append((probs[at], sample_index, text))
            at += 1
        rows.sort(key=lambda row: (row[0], row[1]))
        ordered[i] = rows

    walk = CosWalk()
    walk.embed_drafts([entry["item"]["draft"] for _, entry in scored])
    pending = {i: 0 for i, _ in scored}
    chosen = {}
    while pending:
        active = [i for i, step in pending.items() if step < len(ordered[i])]
        if not active:
            break
        scores = walk.scores([entries[i]["item"]["draft"] for i in active],
                             [ordered[i][pending[i]][2] for i in active])
        for i, score in zip(active, scores):
            value = float(score) if score is not None else float("nan")
            if (value if math.isfinite(value) else 0.0) >= tau:
                chosen[i] = ordered[i][pending[i]]
                del pending[i]
            else:
                drops["cos"] += 1
                pending[i] += 1
        for i in [i for i, step in pending.items() if step >= len(ordered[i])]:
            del pending[i]

    gens, pairs, kept = [], [], 0
    for i, entry in enumerate(entries):
        item = entry["item"]
        pick = chosen.get(i)
        keep = bool(pick) and pick[0] <= p_draft[i] - args.min_gain
        kept += int(keep)
        if pick and not keep:
            drops["no_gain"] += 1
        gens.append({"id": item["id"], "output": pick[2] if keep else item["draft"]})
        if keep:
            pairs.append({"id": item["id"], "draft": item["draft"], "target": pick[2],
                          "register": item["register"], "task": item["task"],
                          "source": "raft", "p_draft": float(p_draft[i]),
                          "p_out": float(pick[0])})
    if args.out_gens:
        with common.JsonlWriter(args.out_gens) as writer:
            for row in gens:
                writer.write(row)
    if args.out_pairs:
        with common.JsonlWriter(args.out_pairs) as writer:
            for row in pairs:
                writer.write(row)
    print(f"items {len(items)}, samples {n_samples}, kept {kept} ({args.criterion})")
    print("drops: " + (", ".join(f"{key}={value}" for key, value in sorted(drops.items())) or "-"))
    if args.out_gens:
        print(f"wrote {len(gens)} gens -> {args.out_gens}")
    if args.out_pairs:
        print(f"wrote {len(pairs)} pairs -> {args.out_pairs}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
