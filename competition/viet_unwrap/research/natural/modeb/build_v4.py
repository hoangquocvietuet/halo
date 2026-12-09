#!/usr/bin/env python3
"""Build data/halo-v4: the v3g rows plus the mode-B expansion pairs.

    .venv-research/bin/python research/natural/modeb/build_v4.py
"""
import argparse
import hashlib
import json
import math
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))
from prompt_b import build_messages_expand  # noqa: E402

PAIRS = HERE / "pairs.jsonl"
V3G = ROOT / "data/halo-v3g"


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


def strat_key(row):
    return row["register"], row["style"]


def stratified_sample(rows, n, rng):
    """Proportional allocation over (register, style), largest remainder, then a seeded pick."""
    groups = defaultdict(list)
    for row in rows:
        groups[strat_key(row)].append(row)
    total = len(rows)
    exact = {k: n * len(v) / total for k, v in groups.items()}
    quota = {k: int(math.floor(x)) for k, x in exact.items()}
    left = n - sum(quota.values())
    for k in sorted(groups, key=lambda k: (-(exact[k] - quota[k]), k))[:left]:
        quota[k] += 1
    picked = []
    for k in sorted(groups):
        bucket = sorted(groups[k], key=lambda row: row["id"])
        rng.shuffle(bucket)
        picked.extend(bucket[:quota[k]])
    return picked, {f"{k[0]}/{k[1]}": quota[k] for k in sorted(groups)}


def counts(rows, field):
    return dict(sorted(Counter(row[field] for row in rows).items()))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out-dir", type=Path, default=ROOT / "data/halo-v4")
    ap.add_argument("--pairs", type=Path, default=PAIRS)
    ap.add_argument("--v3g", type=Path, default=V3G)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dev-n", type=int, default=100)
    ap.add_argument("--val-n", type=int, default=40)
    args = ap.parse_args(argv)

    pairs = load(args.pairs)
    v3g_train = load(args.v3g / "train.jsonl")
    v3g_dev = load(args.v3g / "dev.jsonl")

    dev_rows, dev_quota = stratified_sample(pairs, args.dev_n, random.Random(args.seed))
    dev_ids = {row["id"] for row in dev_rows}
    rest = [row for row in pairs if row["id"] not in dev_ids]
    val_rows, val_quota = stratified_sample(rest, args.val_n, random.Random(args.seed))
    val_ids = {row["id"] for row in val_rows}
    modeb_train = [row for row in rest if row["id"] not in val_ids]

    expand = lambda row: {"prompt": build_messages_expand(row["register"], row["draft"], row["target"])}
    train = v3g_train + [expand(row) for row in modeb_train]
    random.Random(args.seed).shuffle(train)
    dev = v3g_dev + [expand(row) for row in val_rows]

    out = args.out_dir
    dump(train, out / "train.jsonl")
    dump(dev, out / "dev.jsonl")
    dump(dev_rows, HERE / "dev.jsonl")

    report = {
        "tool": "build_v4.py",
        "params": {"seed": args.seed, "modeb_dev": args.dev_n, "modeb_val": args.val_n},
        "inputs": {
            "pairs": {"path": str(args.pairs), "rows": len(pairs), "md5": md5(args.pairs)},
            "v3g_train": {"rows": len(v3g_train), "md5": md5(args.v3g / "train.jsonl")},
            "v3g_dev": {"rows": len(v3g_dev), "md5": md5(args.v3g / "dev.jsonl")},
        },
        "splits": {
            "modeb_dev": {"rows": len(dev_rows), "quota": dev_quota,
                          "by_register": counts(dev_rows, "register"),
                          "by_style": counts(dev_rows, "style")},
            "modeb_val": {"rows": len(val_rows), "quota": val_quota,
                          "by_register": counts(val_rows, "register"),
                          "by_style": counts(val_rows, "style")},
            "modeb_train": {"rows": len(modeb_train),
                            "by_register": counts(modeb_train, "register"),
                            "by_style": counts(modeb_train, "style")},
        },
        "train_rows": len(train), "train_modeb_rows": len(modeb_train),
        "dev_rows": len(dev), "dev_modeb_rows": len(val_rows),
        "md5": {"train.jsonl": md5(out / "train.jsonl"), "dev.jsonl": md5(out / "dev.jsonl"),
                "modeb_dev.jsonl": md5(HERE / "dev.jsonl")},
    }
    (out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                                     encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("train_rows", "train_modeb_rows", "dev_rows",
                                             "dev_modeb_rows", "md5")}, indent=1))


if __name__ == "__main__":
    main()
