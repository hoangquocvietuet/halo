#!/usr/bin/env python3
"""Trivial baselines in the gens format {id, output}: identity copy and regex tell deletion.

  python3 research/natural/baselines.py --items research/natural/dev.jsonl --method identity --out research/natural/gens-identity.jsonl
  python3 research/natural/baselines.py --items research/natural/dev.jsonl --method regex-deleter --out research/natural/gens-regex.jsonl

regex-deleter removes every span the competition scanner flags at the row register (the advisor's
`deleter`), then tidies the whitespace and punctuation the cuts leave behind.
"""
import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'eval'))
import common  # noqa: E402
import score  # noqa: E402
import viet_scan  # noqa: E402


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--items', type=Path, required=True)
    ap.add_argument('--method', choices=('identity', 'regex-deleter'), required=True)
    ap.add_argument('--out', type=Path, required=True)
    return ap.parse_args(argv)


def scan_spans(text, register):
    return [(f['start'], f['end']) for f in
            viet_scan.scan_text(text, register=score.scan_register(register))]


def _tidy(text):
    text = re.sub(r'[ \t]{2,}', ' ', text)
    text = re.sub(r'[ \t]+([,.;:!?…%)])', r'\1', text)
    text = re.sub(r'([(«“])\s+', r'\1', text)
    text = re.sub(r'\(\s*\)|\[\s*\]|"\s*"|“\s*”', '', text)
    text = re.sub(r'^[\s,;:–—-]+', '', text)
    return text.strip()


def delete_tells(text, register):
    out, last = [], 0
    for start, end in sorted(scan_spans(text, register)):
        if start < last:
            continue
        out.append(text[last:start])
        last = end
    out.append(text[last:])
    return _tidy(''.join(out))


def output_for(method, item):
    draft = item.get('draft')
    if draft is None:
        draft = item.get('text') or ''
    if method == 'identity':
        return draft
    return delete_tells(draft, item.get('register') or 'ke')


def main(argv=None):
    args = parse_args(argv)
    if not args.items.exists():
        raise SystemExit(f'items file missing: {args.items}')
    rows = []
    for item in common.load_jsonl(args.items):
        rows.append({'id': str(item.get('id')), 'output': output_for(args.method, item)})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, 'w', encoding='utf-8') as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + '\n')
    print(f'{len(rows)} {args.method} outputs -> {args.out}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
