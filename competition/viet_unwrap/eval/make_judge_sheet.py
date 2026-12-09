#!/usr/bin/env python3
"""Build a blind A/B sheet from eval generations: the tuned rewrite (output) against its draft.

Joins <gens>/items-<seed>.jsonl with <gens>/outputs-<seed>.jsonl by id, keeps gold/reuse/t1/t2
items that carry a tell and that the model changed, and writes <out>.md, <out>.key.json and
<out>.jsonl. Sampling is seeded (7), caps a first tell at three items per kind, and moves a
shortfall to kinds that still have candidates.
"""
import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from common import load_jsonl, script_ok  # noqa: E402

KINDS = ('gold', 'reuse', 't1', 't2')
WANT = 15
TOTAL = WANT * len(KINDS)
PID_CAP = 3  # a first tell appears at most this often in one kind
SAMPLE_SEED = 7


def warn(message):
    print(f'warning: {message}', file=sys.stderr)


def candidates(items_path, outputs_path):
    """kind -> eligible rows (output attached), in file order."""
    outputs = {row.get('id'): row.get('output') or '' for row in load_jsonl(outputs_path)}
    buckets = {kind: [] for kind in KINDS}
    for row in load_jsonl(items_path):
        kind, draft = row.get('kind') or '', row.get('draft') or ''
        output = outputs.get(row.get('id') or '')
        if kind not in buckets or not (row.get('tells_in') or []) or output is None:
            continue
        if not draft.strip() or not output.strip() or output.strip() == draft.strip():
            continue
        if script_ok(draft) and script_ok(output):
            buckets[kind].append(dict(row, output=output))
    return buckets


def next_row(bucket, pid_count):
    """Pop the next row whose first tell is still under PID_CAP, or None."""
    while bucket:
        row = bucket.pop()
        pid = (row['tells_in'] or [''])[0]
        if pid_count[pid] < PID_CAP:
            pid_count[pid] += 1
            return row
    return None


def sample(buckets, rng):
    """Fill WANT per kind, then spread the shortfall over kinds that still have rows."""
    picks, caps = {}, {}
    for kind in KINDS:
        rng.shuffle(buckets[kind])
        picks[kind], caps[kind] = [], Counter()
        for _ in range(WANT):
            row = next_row(buckets[kind], caps[kind])
            if row is None:
                break
            picks[kind].append(row)
    short = TOTAL - sum(len(rows) for rows in picks.values())
    while short > 0:
        moved = False
        for kind in KINDS:
            if short and (row := next_row(buckets[kind], caps[kind])) is not None:
                picks[kind].append(row)
                short -= 1
                moved = True
        if not moved:
            break
    return picks, short


def write_sheet(out, picks, rng):
    path = Path(out)
    path.parent.mkdir(parents=True, exist_ok=True)
    n_items = sum(len(rows) for rows in picks.values())
    lines = [
        '# Bản che mắt: so sánh hai bản văn',
        '',
        f'Có {n_items} mục. Mỗi mục có hai bản A và B, được xếp ngẫu nhiên và không bản nào được đánh dấu.',
        'Trả lời mỗi mục đúng một dòng, theo mẫu:',
        '`N: human=A|B|= infoA=yes|added|lost infoB=yes|added|lost defectA=yes|no defectB=yes|no`',
        '',
        '1. `human`: bản nào đọc giống người bản ngữ viết hơn; `=` khi hai bản ngang nhau.',
        '2. `infoX`: bản X so với bản kia — `yes` giữ nguyên thông tin (số liệu, tên riêng, sự kiện), '
        '`added` thêm ý không có ở bản kia, `lost` mất ý có ở bản kia.',
        '3. `defectX`: bản X có lỗi ngữ pháp hay chỗ diễn đạt lúng túng không (`yes` hoặc `no`).',
        '',
    ]
    key, rows, n = {}, [], 0
    for kind in KINDS:
        for row in picks[kind]:
            n += 1
            draft_side = 'A' if rng.random() < 0.5 else 'B'
            a, b = (row['draft'], row['output']) if draft_side == 'A' else (row['output'], row['draft'])
            lines += [f'## Mục {n}.', f'A: {a}', f'B: {b}', '']
            key[str(n)] = {'id': row['id'], 'kind': kind, 'draft_side': draft_side}
            rows.append({'n': n, 'id': row['id'], 'kind': kind, 'draft_side': draft_side,
                         'register': row.get('register') or '', 'tells_in': row['tells_in'],
                         'draft': row['draft'], 'output': row['output']})
    path.with_name(path.name + '.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    path.with_name(path.name + '.key.json').write_text(
        json.dumps(key, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
    with path.with_name(path.name + '.jsonl').open('w', encoding='utf-8') as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + '\n')
    return {'items': n, 'by_kind': dict(Counter(row['kind'] for row in rows))}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--gens', default='results/gens/checkpoint-472',
                    help='dir with items-<seed>.jsonl and outputs-<seed>.jsonl')
    ap.add_argument('--seed', type=int, default=0, help='generation seed to read')
    ap.add_argument('--out', default='results/judge/sheet',
                    help='output prefix; .md, .key.json and .jsonl are added')
    args = ap.parse_args(argv)

    items_path = Path(args.gens) / f'items-{args.seed}.jsonl'
    outputs_path = Path(args.gens) / f'outputs-{args.seed}.jsonl'
    if not items_path.is_file() or not outputs_path.is_file():
        sys.exit(f'missing {items_path} or {outputs_path}')
    rng = random.Random(SAMPLE_SEED)
    picks, short = sample(candidates(items_path, outputs_path), rng)
    if short:
        warn(f'sheet is {TOTAL - short}/{TOTAL} items: eligible rows ran out')
    empty = [f'{kind} {len(rows)}/{WANT}' for kind, rows in picks.items() if len(rows) < WANT]
    if empty:
        warn('quota not met, shortfall moved to other kinds: ' + ', '.join(empty))
    if not any(picks.values()):
        sys.exit(f'no eligible items in {items_path}')
    summary = write_sheet(args.out, picks, rng)  # sides follow the sampling draws, so reruns match
    print(f"{summary['items']} items -> {args.out}.md ({summary['by_kind']}); "
          f"judges answer: N: human=A|B|= infoA=yes|added|lost infoB=yes|added|lost "
          f"defectA=yes|no defectB=yes|no")
    return 0


if __name__ == '__main__':
    sys.exit(main())
