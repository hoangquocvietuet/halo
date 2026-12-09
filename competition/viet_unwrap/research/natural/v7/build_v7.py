#!/usr/bin/env python3
"""Build data/halo-v7: v5's rows and targets, some re-prompted with the rewrite instruction.

teacher and raft-j rows get build_messages_rewrite; 30% of reuse/soc rows do (stable md5 of the
row id); everything else keeps its v5 prompt. Sparse rows without a recoverable source id (115 of
the 1,497-row v3 dev block) stay unchanged.
"""
import argparse
import hashlib
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
NAT = ROOT / "research/natural"
for path in (ROOT, NAT, NAT / "modeb"):
    sys.path.insert(0, str(path))
import common  # noqa: E402
import build_v5  # noqa: E402
from prompt import build_messages  # noqa: E402
from prompt_rewrite import build_messages_rewrite  # noqa: E402
from prompt_b import build_messages_expand  # noqa: E402

V5 = ROOT / "data/halo-v5"
V3G = ROOT / "data/halo-v3g"
HALO = ROOT / "data/halo"
TEACHER = NAT / "teacher" / "pairs.jsonl"
JUDGE = NAT / "judge" / "select" / "engine" / "pairs.jsonl"
POOLS = {
    "reuse": [ROOT / "data/reuse-pairs.jsonl"],
    "t1": [ROOT / "data/t1-pairs.jsonl"],
    "t2": [ROOT / "data/t2-pairs.jsonl"],
    "soc": [ROOT / "data/soc-pairs.verified.jsonl", ROOT / "data/soc-pairs.verified2.jsonl"],
    "keep": [ROOT / "data/keep-pairs.jsonl"],
}
DRE = re.compile(r"<doan-van>\n(.*)\n</doan-van>", re.S)
REWRITE_SOURCES = ("teacher", "raft-j")
HASH_SOURCES = ("reuse", "soc")
ORDER = ["gold", "reuse", "keep", "soc", "t1", "t2", "teacher", "raft-j", "unknown", "modeb"]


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


def draft_of(user):
    hit = DRE.search(user)
    if not hit:
        raise SystemExit("prompt without <doan-van> block")
    return hit.group(1)


def pick30(row_id):
    return int(hashlib.md5(row_id.encode()).hexdigest()[:8], 16) % 10 < 3


def match_index(rows):
    index = defaultdict(set)
    for row in rows:
        index[common.norm(row["draft"])].add(common.norm(row["target"]))
    return index


def pool_index():
    """(draft, target) -> (kind, id) for the v3 pools, for rows without a meta line."""
    index = {}
    for kind, paths in POOLS.items():
        for path in paths:
            for row in load(path):
                draft = row.get("draft") or row.get("text") or ""
                target = (row.get("target") or row.get("human_text") or row.get("rewrite") or "")
                if draft and target:
                    index.setdefault((common.norm(draft), common.norm(target)), (kind, row["id"]))
    return index


def classify(rows, meta_rows, draft_teacher, draft_judge, pools):
    """One label per v3g row: (source, row_id, register, draft, target)."""
    out = []
    for pos, row in enumerate(rows):
        user, target = row["prompt"][0]["content"], row["prompt"][1]["content"]
        draft = draft_of(user)
        if pos < len(meta_rows):
            meta = meta_rows[pos]
            source, rid, register = meta["kind"], meta["id"], meta["register"]
            if build_messages(register, draft) != [row["prompt"][0]]:
                raise SystemExit(f"v3 row {pos} does not round-trip")
        else:
            dk, tk = common.norm(draft), common.norm(target)
            register = None
            if tk in draft_teacher.get(dk, ()):
                source = "teacher"
            elif tk in draft_judge.get(dk, ()):
                source = "raft-j"
            else:
                source = "unknown"
            hit = pools.get((dk, tk))
            if hit is None:
                rid = None
            else:
                if register is None:
                    register = None
                rid = hit[1]
                if source == "unknown":
                    source = hit[0]
            if register is None:
                name = user.split("thuộc thể loại ", 1)[1].split(". Hãy viết lại", 1)[0]
                from prompt import REGISTER_NAME
                register = {v: k for k, v in REGISTER_NAME.items()}[name]
        out.append({"source": source, "id": rid, "register": register,
                    "draft": draft, "target": target})
    return out


def retext(prompt, info):
    """Rewrite prompt when the rule says so; otherwise the original v5 prompt."""
    source, rid = info["source"], info["id"]
    want = source in REWRITE_SOURCES or (source in HASH_SOURCES and rid and pick30(rid))
    if not want:
        return {"prompt": prompt}, "default"
    return {"prompt": build_messages_rewrite(info["register"], info["draft"], info["target"])}, "rewrite"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out-dir", type=Path, default=ROOT / "data/halo-v7")
    ap.add_argument("--v5", type=Path, default=V5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dev-n", type=int, default=100)
    ap.add_argument("--val-n", type=int, default=40)
    args = ap.parse_args(argv)

    pools = pool_index()
    teacher_idx = match_index(load(TEACHER))
    judge_idx = match_index(load(JUDGE))

    v3g_train = load(V3G / "train.jsonl")
    meta = load(HALO / "train-meta.jsonl")
    info_train = classify(v3g_train, meta, teacher_idx, judge_idx, pools)

    v3g_dev = load(V3G / "dev.jsonl")
    v3_dev = load(HALO / "dev.jsonl")
    info_dev = classify(v3g_dev, [], teacher_idx, judge_idx, pools)
    # same positional split as the train block: the v3 dev rows carry no meta file, so the pool
    # lookup alone assigns reuse/soc/t1/t2/keep; teacher/raft-j come from the pair indexes.
    dev_v3_rows, dev_added_rows = v3g_dev[:len(v3_dev)], v3g_dev[len(v3_dev):]
    info_dev = (classify(dev_v3_rows, [], teacher_idx, judge_idx, pools)
                + classify(dev_added_rows, [], teacher_idx, judge_idx, pools))

    pairs = build_v5.load(build_v5.PAIRS)
    dev_rows, _ = build_v5.stratified_sample(pairs, args.dev_n, random.Random(args.seed))
    dev_ids = {row["id"] for row in dev_rows}
    rest = [row for row in pairs if row["id"] not in dev_ids]
    val_rows, _ = build_v5.stratified_sample(rest, args.val_n, random.Random(args.seed))
    val_ids = {row["id"] for row in val_rows}
    modeb_full = [row for row in rest if row["id"] not in val_ids]
    flags = {row["id"]: row for row in build_v5.load(build_v5.FLAGS)}
    kept_ids = {row["id"] for row in modeb_full
                if flags[row["id"]]["HARD"] == "no" and not flags[row["id"]]["in_dev"]}

    tagged = [("v3g", pos) for pos in range(len(v3g_train))] + [("modeb", row) for row in modeb_full]
    random.Random(args.seed).shuffle(tagged)

    v5_train = load(args.v5 / "train.jsonl")
    train, by_source = [], Counter()
    unchanged_ok = 0
    for kind, payload in tagged:
        if kind == "v3g":
            row, info = v3g_train[payload], info_train[payload]
            prompt, mode = retext(row["prompt"], info)
            if mode == "default":
                unchanged_ok += 1
        else:
            if payload["id"] not in kept_ids:
                continue
            info = {"source": "modeb", "id": payload["id"], "register": payload["register"],
                    "draft": payload["draft"], "target": payload["target"]}
            prompt, mode = {"prompt": build_messages_expand(payload["register"], payload["draft"],
                                                             payload["target"])}, "default"
            unchanged_ok += 1
        by_source[(info["source"], mode)] += 1
        train.append(prompt)
    if len(train) != len(v5_train):
        raise SystemExit(f"train_rows {len(train)} != v5 {len(v5_train)}")
    for got, want in zip(train, v5_train):
        if got != want and len(got["prompt"]) != 2:
            raise SystemExit("row shape drifted")

    dev_by_source = Counter()
    dev = []
    val_meta = {row["id"]: row for row in val_rows}
    for pos, row in enumerate(list(dev_v3_rows) + list(dev_added_rows)):
        prompt, mode = retext(row["prompt"], info_dev[pos])
        dev_by_source[(info_dev[pos]["source"], mode)] += 1
        dev.append(prompt)
    for row in val_rows:
        dev.append({"prompt": build_messages_expand(row["register"], row["draft"], row["target"])})
        dev_by_source[("modeb", "default")] += 1

    out = args.out_dir
    dump(train, out / "train.jsonl")
    dump(dev, out / "dev.jsonl")

    def table(counter):
        return {f"{source}/{mode}": counter[(source, mode)]
                for source in ORDER for mode in ("default", "rewrite")
                if counter[(source, mode)]}

    report = {
        "tool": "build_v7.py",
        "params": {"seed": args.seed, "modeb_dev": args.dev_n, "modeb_val": args.val_n,
                   "rewrite_sources": list(REWRITE_SOURCES), "hash_sources": list(HASH_SOURCES),
                   "hash_rule": "int(md5(id).hexdigest()[:8], 16) % 10 < 3"},
        "inputs": {
            "v5_train": {"rows": len(v5_train), "md5": md5(args.v5 / "train.jsonl")},
            "v5_dev": {"md5": md5(args.v5 / "dev.jsonl")},
            "v3g_train": {"rows": len(v3g_train), "md5": md5(V3G / "train.jsonl")},
            "teacher": {"rows": len(load(TEACHER)), "md5": md5(TEACHER)},
            "judge": {"rows": len(load(JUDGE)), "md5": md5(JUDGE)},
            "pairs": {"rows": len(pairs), "md5": md5(build_v5.PAIRS)},
        },
        "train": {"rows": len(train), "by_source_prompt": table(by_source),
                  "rewrite_rows": sum(n for (s, m), n in by_source.items() if m == "rewrite"),
                  "default_rows": sum(n for (s, m), n in by_source.items() if m == "default")},
        "dev": {"rows": len(dev), "by_source_prompt": table(dev_by_source)},
        "md5": {"train.jsonl": md5(out / "train.jsonl"), "dev.jsonl": md5(out / "dev.jsonl")},
        "checks": {"train_rows_equal_v5": len(train) == len(v5_train),
                   "dev_rows_equal_v5": len(dev) == len(load(args.v5 / "dev.jsonl")),
                   "default_rows_byte_equal_v5": sum(1 for a, b in zip(train, v5_train) if a == b)},
    }
    (out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                                     encoding="utf-8")
    print(json.dumps({"train": report["train"], "dev": report["dev"], "md5": report["md5"],
                      "checks": report["checks"]}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
