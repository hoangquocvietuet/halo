#!/usr/bin/env python3
"""Build data/halo-v6: v5's train rows plus the repaired clean mode-B pairs, reshuffled.

Every repaired pair was HARD=yes with its old skeleton (so none is in v5's train) and HARD=no
after the regeneration; the 7 that landed in v5's held-out val split stay out of train.
"""
import argparse
import hashlib
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))
from prompt_b import build_messages_expand  # noqa: E402

V5 = ROOT / "data/halo-v5"
PAIRS = HERE / "pairs.jsonl"
FLAGS = HERE / "flags" / "pairs-flags.jsonl"
REPAIRED = HERE / "repair" / "pairs-repaired.jsonl"


def load(path):
    with Path(path).open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def dump(rows, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def md5(path):
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out-dir", type=Path, default=ROOT / "data/halo-v6")
    ap.add_argument("--v5", type=Path, default=V5)
    ap.add_argument("--repaired", type=Path, default=REPAIRED)
    ap.add_argument("--pairs", type=Path, default=PAIRS)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dev-n", type=int, default=100)
    ap.add_argument("--val-n", type=int, default=40)
    args = ap.parse_args(argv)

    pairs = load(args.pairs)
    repaired = load(args.repaired)
    rids = {row["id"] for row in repaired}

    sys.path.insert(0, str(HERE))
    from build_v5 import load as _load, stratified_sample, strat_key  # noqa: F401,E402
    dev_rows, _ = stratified_sample(pairs, args.dev_n, random.Random(args.seed))
    dev_ids = {row["id"] for row in dev_rows}
    rest = [row for row in pairs if row["id"] not in dev_ids]
    val_rows, _ = stratified_sample(rest, args.val_n, random.Random(args.seed))
    val_ids = {row["id"] for row in val_rows}

    excluded_dev = rids & dev_ids
    excluded_val = rids & val_ids
    added = [row for row in repaired if row["id"] not in excluded_dev | excluded_val]
    expand = lambda row: {"prompt": build_messages_expand(row["register"], row["draft"], row["target"])}

    v5_train = load(args.v5 / "train.jsonl")
    added_rows = [expand(row) for row in added]
    train = v5_train + added_rows
    random.Random(args.seed).shuffle(train)

    out = args.out_dir
    dump(train, out / "train.jsonl")
    dump(load(args.v5 / "dev.jsonl"), out / "dev.jsonl")

    table = defaultdict(Counter)
    for row in added:
        table[row["register"]][row["style"]] += 1
    report = {
        "tool": "build_v6.py",
        "params": {"seed": args.seed, "modeb_dev": args.dev_n, "modeb_val": args.val_n},
        "inputs": {
            "v5_train": {"rows": len(v5_train), "md5": md5(args.v5 / "train.jsonl")},
            "v5_dev": {"md5": md5(args.v5 / "dev.jsonl")},
            "repaired": {"path": str(args.repaired), "rows": len(repaired),
                         "md5": md5(args.repaired),
                         "source": sorted({r["source"] for r in repaired})},
        },
        "splits": {
            "modeb_repaired": {
                "rows": len(added),
                "excluded_dev": len(excluded_dev), "excluded_val": len(excluded_val),
                "by_register": dict(sorted(Counter(r["register"] for r in added).items())),
                "by_style": dict(sorted(Counter(r["style"] for r in added).items())),
                "by_register_style": {k: dict(sorted(v.items())) for k, v in sorted(table.items())},
            },
        },
        "train_rows": len(train), "train_v5_rows": len(v5_train),
        "train_repaired_rows": len(added_rows),
        "dev_rows": len(load(out / "dev.jsonl")),
        "md5": {"train.jsonl": md5(out / "train.jsonl"), "dev.jsonl": md5(out / "dev.jsonl")},
        "checks": {"dev_equals_v5": md5(out / "dev.jsonl") == md5(args.v5 / "dev.jsonl")},
    }
    (out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                                     encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("train_rows", "train_repaired_rows", "dev_rows",
                                             "md5", "checks")}, indent=1))
    print(json.dumps(report["splits"]["modeb_repaired"], ensure_ascii=False))


if __name__ == "__main__":
    main()
