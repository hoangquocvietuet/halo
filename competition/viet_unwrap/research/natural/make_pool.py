#!/usr/bin/env python3
"""Build eval pools and gens files for the naturalness track.

A pool row for eval/run_eval.sh treats the draft as its own reference, so an identity output passes
the competition scorer and the pool measures how the model rewrites the given real LLM text:

  python3 research/natural/make_pool.py to-pool --items research/natural/dev.jsonl --out research/natural/pool-dev.jsonl

Convert a run_eval output file (or a run directory of outputs-*.jsonl, first id wins) to the gens
format {id, output} that score_natural.py reads:

  python3 research/natural/make_pool.py from-gens --outputs results/gens-v3/v3b-main/outputs-0.jsonl --out research/natural/gens-v3b.jsonl
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
import common  # noqa: E402


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    pool = sub.add_parser('to-pool', help='items -> eval/run_eval.sh pool with reference=draft')
    pool.add_argument('--items', type=Path, required=True)
    pool.add_argument('--out', type=Path, required=True)
    gen = sub.add_parser('from-gens', help='run_eval outputs -> gens {id, output}')
    gen.add_argument('--outputs', type=Path, required=True,
                     help='outputs-N.jsonl file, or a run directory holding outputs-*.jsonl')
    gen.add_argument('--out', type=Path, required=True)
    return ap.parse_args(argv)


def _read(path):
    if not path.exists():
        raise SystemExit(f'missing input: {path}')
    return common.load_jsonl(path)


def _write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', encoding='utf-8') as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + '\n')


def to_pool(args):
    rows = []
    for item in _read(args.items):
        draft = item.get('draft') or ''
        rows.append({
            'id': str(item.get('id')),
            'kind': 'nat',
            'register': item.get('register') or '',
            'draft': draft,
            'reference': draft,
            'tells_in': [],
        })
    _write(args.out, rows)
    print(f'{len(rows)} pool rows -> {args.out}')


def from_gens(args):
    if args.outputs.is_dir():
        paths = sorted(args.outputs.glob('outputs-*.jsonl'))
        if not paths:
            raise SystemExit(f'no outputs-*.jsonl in {args.outputs}')
    else:
        paths = [args.outputs]
    rows, seen, dupes, skipped = [], set(), 0, 0
    for path in paths:
        for row in _read(path):
            rid = row.get('id')
            if rid is None or 'output' not in row:
                skipped += 1
                continue
            rid = str(rid)
            if rid in seen:
                dupes += 1
                continue
            seen.add(rid)
            rows.append({'id': rid, 'output': row.get('output') or ''})
    _write(args.out, rows)
    print(f'{len(rows)} gens rows from {len(paths)} file(s) -> {args.out} '
          f'(duplicates skipped {dupes}, malformed skipped {skipped})')


def main(argv=None):
    args = parse_args(argv)
    if args.cmd == 'to-pool':
        to_pool(args)
    else:
        from_gens(args)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
