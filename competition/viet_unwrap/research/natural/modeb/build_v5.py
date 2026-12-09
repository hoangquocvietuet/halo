#!/usr/bin/env python3
"""Build data/halo-v5: v4's rows minus every mode-B pair the checker flagged HARD=yes.

The mode-B training targets are the only change: a kept pair must be HARD=no in
modeb/flags/pairs-flags.jsonl and out of the dev split. The dev and val splits are drawn with
build_v4's sampler and seed, so data/halo-v5/dev.jsonl is data/halo-v4/dev.jsonl byte for byte
and the train rows are v4's train rows with the flagged ones cut out, order preserved.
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
FLAGS = HERE / "flags" / "pairs-flags.jsonl"
V4 = ROOT / "data/halo-v4"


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


def crosstab(rows):
    table = defaultdict(Counter)
    for row in rows:
        table[row["register"]][row["style"]] += 1
    return {reg: dict(sorted(styles.items())) for reg, styles in sorted(table.items())}


def is_subsequence(small, big):
    it = iter(big)
    return all(line in it for line in small)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out-dir", type=Path, default=ROOT / "data/halo-v5")
    ap.add_argument("--pairs", type=Path, default=PAIRS)
    ap.add_argument("--v3g", type=Path, default=V3G)
    ap.add_argument("--flags", type=Path, default=FLAGS)
    ap.add_argument("--v4", type=Path, default=V4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dev-n", type=int, default=100)
    ap.add_argument("--val-n", type=int, default=40)
    args = ap.parse_args(argv)

    pairs = load(args.pairs)
    v3g_train = load(args.v3g / "train.jsonl")
    v3g_dev = load(args.v3g / "dev.jsonl")
    flags = {row["id"]: row for row in load(args.flags)}

    # Same draws as build_v4.py: dev and val keep their rows, so only the train tail moves.
    dev_rows, dev_quota = stratified_sample(pairs, args.dev_n, random.Random(args.seed))
    dev_ids = {row["id"] for row in dev_rows}
    rest = [row for row in pairs if row["id"] not in dev_ids]
    val_rows, val_quota = stratified_sample(rest, args.val_n, random.Random(args.seed))
    val_ids = {row["id"] for row in val_rows}
    modeb_train_full = [row for row in rest if row["id"] not in val_ids]

    def clean(row):
        flag = flags[row["id"]]
        return flag["HARD"] == "no" and not flag["in_dev"]

    modeb_train = [row for row in modeb_train_full if clean(row)]
    dropped = [row for row in modeb_train_full if not clean(row)]
    clean_total = sum(1 for flag in flags.values() if flag["HARD"] == "no" and not flag["in_dev"])
    if clean_total != 603:
        raise SystemExit(f"expected 603 clean pairs, got {clean_total}")
    clean_in_val = sum(1 for row in val_rows if clean(row))
    if len(modeb_train) != clean_total - clean_in_val:
        raise SystemExit(f"kept {len(modeb_train)} != {clean_total} clean minus {clean_in_val} val")

    # v4 shuffled v3g rows and all 1723 mode-B rows as one list; shuffle the tagged twin so the
    # surviving rows keep v4's positions relative to each other.
    kept_ids = {row["id"] for row in modeb_train}
    expand = lambda row: {"prompt": build_messages_expand(row["register"], row["draft"], row["target"])}
    tagged = [("v3g", row) for row in v3g_train] + [("modeb", row) for row in modeb_train_full]
    random.Random(args.seed).shuffle(tagged)
    train = [row if kind == "v3g" else expand(row) for kind, row in tagged
             if kind == "v3g" or row["id"] in kept_ids]
    dev = v3g_dev + [expand(row) for row in val_rows]

    out = args.out_dir
    dump(train, out / "train.jsonl")
    dump(dev, out / "dev.jsonl")

    v5_lines = (out / "train.jsonl").read_text(encoding="utf-8").splitlines()
    v4_lines = (args.v4 / "train.jsonl").read_text(encoding="utf-8").splitlines()
    report = {
        "tool": "build_v5.py",
        "params": {"seed": args.seed, "modeb_dev": args.dev_n, "modeb_val": args.val_n},
        "inputs": {
            "pairs": {"path": str(args.pairs), "rows": len(pairs), "md5": md5(args.pairs)},
            "flags": {"path": str(args.flags), "rows": len(flags), "md5": md5(args.flags)},
            "v3g_train": {"rows": len(v3g_train), "md5": md5(args.v3g / "train.jsonl")},
            "v3g_dev": {"rows": len(v3g_dev), "md5": md5(args.v3g / "dev.jsonl")},
            "v4_train": {"rows": len(v4_lines), "md5": md5(args.v4 / "train.jsonl")},
        },
        "filter": {"require": "HARD=no and in_dev=false",
                   "pairs_hard": counts(pairs, "HARD") if "HARD" in pairs[0] else None,
                   "flags_HARD": dict(sorted(Counter(r["HARD"] for r in flags.values()).items())),
                   "flags_in_dev": dict(sorted(Counter(str(r["in_dev"]).lower()
                                                       for r in flags.values()).items()))},
        "splits": {
            "modeb_dev": {"rows": len(dev_rows), "quota": dev_quota,
                          "by_register": counts(dev_rows, "register"),
                          "by_style": counts(dev_rows, "style")},
            "modeb_val": {"rows": len(val_rows), "quota": val_quota,
                          "by_register": counts(val_rows, "register"),
                          "by_style": counts(val_rows, "style"),
                          "note": "kept from v4 even where HARD=yes; eval loss only"},
            "modeb_train": {"rows": len(modeb_train),
                            "by_register": counts(modeb_train, "register"),
                            "by_style": counts(modeb_train, "style"),
                            "by_register_style": crosstab(modeb_train)},
            "modeb_dropped": {"rows": len(dropped),
                              "by_register": counts(dropped, "register"),
                              "by_style": counts(dropped, "style")},
        },
        "clean_pairs": {"total": clean_total, "in_modeb_dev": clean_total - sum(
            1 for row in rest if clean(row)), "in_modeb_val": clean_in_val,
            "in_modeb_train": len(modeb_train)},
        "train_rows": len(train), "train_modeb_rows": len(modeb_train),
        "dev_rows": len(dev), "dev_modeb_rows": len(val_rows),
        "md5": {"train.jsonl": md5(out / "train.jsonl"), "dev.jsonl": md5(out / "dev.jsonl")},
        "checks": {
            "dev_equals_v4": md5(out / "dev.jsonl") == md5(args.v4 / "dev.jsonl"),
            "train_rows_dropped": len(v4_lines) - len(v5_lines),
            "train_rows_subsequence_of_v4": is_subsequence(v5_lines, v4_lines),
        },
    }
    (out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                                     encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("train_rows", "train_modeb_rows", "dev_rows",
                                             "dev_modeb_rows", "md5", "checks")}, indent=1))


if __name__ == "__main__":
    main()
