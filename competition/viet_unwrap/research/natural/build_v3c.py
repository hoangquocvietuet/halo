#!/usr/bin/env python3
"""Build the v3c Halo SFT mix: the v3 rows plus gated polish and RAFT pairs.

    python research/natural/build_v3c.py --raft-pairs research/natural/raft-pairs.jsonl
    python research/natural/build_v3c.py --no-raft --no-polish --v3-dir data/halo

Rows keep the Halo format to_halo.package emits ({"prompt": [...]}) and the v3 rows are copied
as is. Polish pairs are llm-texts engine rows (draft=text, target=human_text); RAFT pairs come
from select_best.py. Leakage is syllable 3-shingle Jaccard >= 0.5 against the eval sets.
"""
import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
import common  # noqa: E402
import prompt  # noqa: E402
from select_best import gate, load_tau  # noqa: E402

DATA = ROOT / "data"
V3_MD5 = "612154c211255925dcb5a5f134fddc3e"  # v3 train.jsonl, 14,242 rows: v3b's training set
SHINGLE = 3
LEAK_JACCARD = 0.5
DEV_MOD = 20
MIN_LEN_RATIO, MAX_LEN_RATIO = 0.5, 2.0


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--v3-dir", type=Path, default=None,
                    help="v3 Halo dir (default: data/* with the v3 train.jsonl md5)")
    ap.add_argument("--data-dir", type=Path, default=DATA, help="root for the v3 md5 auto-detect")
    ap.add_argument("--out-dir", type=Path, default=DATA / "halo-v3c")
    ap.add_argument("--llm-texts", type=Path, default=HERE / "llm-texts.jsonl")
    ap.add_argument("--raft-pairs", type=Path, default=HERE / "raft-pairs.jsonl")
    ap.add_argument("--eval-pool", type=Path, default=DATA / "eval-pool.jsonl")
    ap.add_argument("--dev", type=Path, default=HERE / "dev.jsonl")
    ap.add_argument("--holdout", type=Path, default=HERE / "holdout.jsonl")
    ap.add_argument("--scorer", type=Path, default=HERE / "scorer.json")
    ap.add_argument("--no-polish", action="store_true", help="skip the llm-texts polish pairs")
    ap.add_argument("--no-raft", action="store_true", help="skip the select_best RAFT pairs")
    return ap.parse_args(argv)


def md5_file(path):
    digest = hashlib.md5()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def find_v3_dir(data_dir):
    for train in sorted(Path(data_dir).glob("*/train.jsonl")):
        if md5_file(train) == V3_MD5:
            return train.parent
    raise SystemExit(f"no {data_dir}/*/train.jsonl has md5 {V3_MD5}; pass --v3-dir")


def read_lines(path):
    with Path(path).open(encoding="utf-8") as handle:
        return [line for line in handle if line.strip()]


def reference_texts(paths):
    texts = []
    for path in paths:
        if not Path(path).is_file():
            raise SystemExit(f"leakage reference missing: {path}")
        for row in common.load_jsonl(path):
            for field in ("draft", "reference", "human_text"):
                value = row.get(field)
                if value:
                    texts.append(str(value))
    return list(dict.fromkeys(texts))


def shingles(text):
    syllables = common.syllables_in(text)
    if len(syllables) < SHINGLE:
        return {" ".join(syllables)} if syllables else set()
    return {" ".join(syllables[i:i + SHINGLE]) for i in range(len(syllables) - SHINGLE + 1)}


class LeakIndex:
    """Syllable 3-shingle Jaccard against reference texts, counted through an inverted index."""

    def __init__(self, texts):
        self.sets = [grams for grams in (shingles(text) for text in texts) if grams]
        self.sizes = [len(grams) for grams in self.sets]
        self.index = defaultdict(list)
        for i, grams in enumerate(self.sets):
            for gram in grams:
                self.index[gram].append(i)

    def hits(self, text):
        grams = shingles(text)
        if not grams or not self.sets:
            return False
        counts = Counter()
        for gram in grams:
            posting = self.index.get(gram)
            if posting:
                counts.update(posting)
        size = len(grams)
        for i, shared in counts.items():
            union = size + self.sizes[i] - shared
            if union and shared / union >= LEAK_JACCARD:
                return True
        return False


def polish_candidates(path):
    rows = []
    for row in common.load_jsonl(path):
        if row.get("split") != "engine" or row.get("task") not in ("polish", "reply"):
            continue
        rows.append({"id": str(row.get("id") or ""),
                     "draft": str(row.get("text") or ""),
                     "target": str(row.get("human_text") or ""),
                     "register": row.get("register") or "",
                     "task": row.get("task") or "",
                     "source": "polish"})
    return rows


def raft_candidates(path):
    rows = []
    for row in common.load_jsonl(path):
        rows.append({"id": str(row.get("id") or ""),
                     "draft": str(row.get("draft") or ""),
                     "target": str(row.get("target") or ""),
                     "register": row.get("register") or "",
                     "task": row.get("task") or "",
                     "source": "raft"})
    return rows


def basic_filter(pairs, drops):
    out = []
    for pair in pairs:
        draft = pair["draft"].strip()
        target = pair["target"].strip()
        if not draft or not target:
            drops["empty"] += 1
            continue
        if not pair["id"]:
            drops["no_id"] += 1
            continue
        if common.norm(draft) == common.norm(target):
            drops["identical"] += 1
            continue
        pair["draft"], pair["target"] = draft, target
        out.append(pair)
    return out


def length_filter(pairs, drops):
    out = []
    for pair in pairs:
        draft = len(common.syllables_in(pair["draft"]))
        target = len(common.syllables_in(pair["target"]))
        ratio = target / draft if draft else 0.0
        if not MIN_LEN_RATIO <= ratio <= MAX_LEN_RATIO:
            drops["length_ratio"] += 1
            continue
        out.append(pair)
    return out


def gate_filter(pairs, tau, drops):
    if not pairs:
        return pairs
    checks = gate([pair["draft"] for pair in pairs], [pair["target"] for pair in pairs], tau)
    out = []
    for pair, (numbers_ok, names_ok, cos_ok) in zip(pairs, checks):
        if numbers_ok and names_ok and cos_ok:
            out.append(pair)
            continue
        if not numbers_ok:
            drops["gate_numbers"] += 1
        if not names_ok:
            drops["gate_names"] += 1
        if not cos_ok:
            drops["gate_cos"] += 1
    return out


def dedupe(pairs, drops):
    seen = set()
    out = []
    for pair in pairs:
        key = (common.norm(pair["draft"]), common.norm(pair["target"]))
        if key in seen:
            drops["duplicate"] += 1
            continue
        seen.add(key)
        out.append(pair)
    return out


def leak_filter(pairs, index, drops):
    out = []
    for pair in pairs:
        if index.hits(pair["draft"]) or index.hits(pair["target"]):
            drops["leak"] += 1
        else:
            out.append(pair)
    return out


def split_of(rid):
    # Python's hash() is salted per process, so mix the id stably.
    mixed = int(hashlib.md5(rid.encode("utf-8")).hexdigest(), 16)
    return "dev" if mixed % DEV_MOD == 0 else "train"


def halo_row(pair):
    return {"prompt": prompt.build_messages(pair["register"], pair["draft"], pair["target"])}


def write_split(path, base_lines, new_rows):
    with Path(path).open("w", encoding="utf-8") as handle:
        for line in base_lines:
            handle.write(line if line.endswith("\n") else line + "\n")
        for row in new_rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def main(argv=None):
    args = parse_args(argv)
    v3_dir = args.v3_dir or find_v3_dir(args.data_dir)
    train_path, dev_path = v3_dir / "train.jsonl", v3_dir / "dev.jsonl"
    if not train_path.is_file() or not dev_path.is_file():
        raise SystemExit(f"{v3_dir} needs train.jsonl and dev.jsonl")
    if args.out_dir.resolve() == v3_dir.resolve():
        raise SystemExit("--out-dir must differ from --v3-dir")
    v3_md5 = md5_file(train_path)
    drops = Counter()
    new = []
    if not args.no_polish:
        if not args.llm_texts.is_file():
            raise SystemExit(f"llm-texts missing: {args.llm_texts} (use --no-polish to skip)")
        pairs = basic_filter(polish_candidates(args.llm_texts), drops)
        new.extend(gate_filter(length_filter(pairs, drops), load_tau(args.scorer), drops))
    if not args.no_raft:
        if not args.raft_pairs.is_file():
            raise SystemExit(f"RAFT pairs missing: {args.raft_pairs} (use --no-raft to skip)")
        new.extend(basic_filter(raft_candidates(args.raft_pairs), drops))
    new.sort(key=lambda pair: pair["id"])
    new = dedupe(new, drops)
    if new:
        new = leak_filter(new, LeakIndex(reference_texts(
            [args.eval_pool, args.dev, args.holdout])), drops)

    train_lines, dev_lines = read_lines(train_path), read_lines(dev_path)
    sources = {name: {"train": 0, "dev": 0} for name in ("v3", "polish", "raft")}
    sources["v3"] = {"train": len(train_lines), "dev": len(dev_lines)}
    registers = {"polish": Counter(), "raft": Counter()}
    new_train, new_dev = [], []
    for pair in new:
        split = split_of(pair["id"])
        sources[pair["source"]][split] += 1
        registers[pair["source"]][pair["register"] or "?"] += 1
        (new_dev if split == "dev" else new_train).append(halo_row(pair))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_split(args.out_dir / "train.jsonl", train_lines, new_train)
    write_split(args.out_dir / "dev.jsonl", dev_lines, new_dev)
    report = {
        "tool": "build_v3c.py",
        "v3_dir": str(v3_dir),
        "v3_md5": v3_md5,
        "params": {"no_polish": args.no_polish, "no_raft": args.no_raft,
                   "leak_shingle": SHINGLE, "leak_jaccard": LEAK_JACCARD, "dev_mod": DEV_MOD,
                   "min_len_ratio": MIN_LEN_RATIO, "max_len_ratio": MAX_LEN_RATIO},
        "sources": sources,
        "by_register": {name: dict(sorted(counter.items()))
                        for name, counter in registers.items()},
        "drops": dict(sorted(drops.items())),
        "train_rows": len(train_lines) + len(new_train),
        "dev_rows": len(dev_lines) + len(new_dev),
        "md5": {"train.jsonl": md5_file(args.out_dir / "train.jsonl"),
                "dev.jsonl": md5_file(args.out_dir / "dev.jsonl")},
    }
    (args.out_dir / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"train {report['train_rows']} rows, dev {report['dev_rows']} rows -> {args.out_dir}")
    print("new: " + ", ".join(f"{name} train {block['train']} dev {block['dev']}"
                              for name, block in sources.items() if name != "v3"))
    print("drops: " + (", ".join(f"{key}={value}" for key, value in sorted(drops.items())) or "-"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
