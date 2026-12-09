#!/usr/bin/env python3
"""Build a blind A/B audit sheet for unwrap pairs: sheet, answer key and judge rows.

Reads data/reuse-pairs.jsonl, data/t1-pairs.jsonl, data/t2-pairs.jsonl, data/keep-pairs.jsonl
(missing files are skipped and their quota moves to the other kinds) and writes <out>.md,
<out>.key.json and <out>.jsonl. Only train and dev rows are eligible; test rows never are.
"""
import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from common import script_ok  # noqa: E402

HERE = Path(__file__).resolve().parent
INPUTS = (('reuse', 'reuse-pairs.jsonl'), ('t1', 't1-pairs.jsonl'),
          ('t2', 't2-pairs.jsonl'), ('keep', 'keep-pairs.jsonl'))
REGISTER_ORDER = ('ke', 'bao', 'blog', 'forum', 'giai-thich')
SPLITS = ('train', 'dev')
PID_CAP = 3  # a pattern id (first tell) appears at most this often in one kind


def warn(message):
    print(f'warning: {message}', file=sys.stderr)


def parse_quota(spec):
    out = {}
    for part in spec.split(','):
        part = part.strip()
        if not part:
            continue
        kind, sep, n = part.partition('=')
        if not sep:
            raise SystemExit(f'bad --per-kind entry: {part!r}')
        out[kind.strip()] = int(n)
    return out


def load_rows(data_dir):
    """kind -> train/dev rows, for the pair files that exist."""
    available = {}
    for kind, name in INPUTS:
        path = Path(data_dir) / name
        if not path.exists():
            warn(f'missing {path}; its quota moves to the other kinds')
            continue
        rows = []
        with path.open(encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                if row.get('split') in SPLITS:
                    rows.append(row)
        available[kind] = rows
    return available


def redistribute(quota, available):
    """Move the quota of kinds with no usable rows onto the live kinds, one item at a time."""
    live = [kind for kind in quota if quota[kind] > 0 and available.get(kind)]
    dead = [kind for kind in quota if kind not in live]
    if not live:
        return {kind: 0 for kind in quota}
    i = 0
    for kind in dead:
        extra = quota[kind]
        for _ in range(extra):
            quota[live[i % len(live)]] += 1
            i += 1
        quota[kind] = 0
    return quota


def window_length(row):
    try:
        n = int(row.get('n_sent') or 1)
    except (TypeError, ValueError):
        n = 1
    return min(max(n, 1), 4)


def sample(rows, want, rng):
    """Round-robin over registers, cycling window lengths 1..4, capping a first tell at PID_CAP."""
    pools = defaultdict(list)
    for row in rows:
        if not (script_ok(row.get('draft') or '') and script_ok(row.get('target') or '')):
            continue
        pools[(row.get('register') or '', window_length(row))].append(row)
    for bucket in pools.values():
        rng.shuffle(bucket)
    registers = [reg for reg in REGISTER_ORDER if any(key[0] == reg for key in pools)]
    registers += sorted({key[0] for key in pools} - set(registers))
    picked, used_ids, pid_count = [], set(), Counter()
    length_turn = {reg: 0 for reg in registers}
    turn = 0
    while len(picked) < want and registers:
        register = registers[turn % len(registers)]
        turn += 1
        row = None
        for _ in range(4):
            length = (length_turn[register] % 4) + 1
            length_turn[register] += 1
            bucket = pools.get((register, length))
            while bucket:
                candidate = bucket.pop()
                if candidate.get('id') in used_ids:
                    continue
                pid = (candidate.get('tells') or [''])[0]
                if pid and pid_count[pid] >= PID_CAP:
                    continue
                row = candidate
                break
            if row is not None:
                break
        if row is None:
            registers = [reg for reg in registers if reg != register]
            continue
        picked.append(row)
        used_ids.add(row.get('id'))
        pid = (row.get('tells') or [''])[0]
        if pid:
            pid_count[pid] += 1
    return picked


def write_sheet(out, picked_by_kind, seed, rng):
    path = Path(str(out))
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = ['# Audit: máy viết hay người viết', '',
             'Mỗi mục có hai bản A và B. Trả lời mỗi mục đúng một dòng, theo mẫu `N: A|B|= , Có|Không`.',
             '`A` hoặc `B`: bản nghe giống người viết hơn; `=`: hai bản ngang nhau.',
             '`Có` hoặc `Không`: hai bản có cùng thông tin (số liệu, tên riêng, sự kiện) hay không.', '']
    key, judge, n = {}, [], 0
    for kind, rows in picked_by_kind:
        for row in rows:
            n += 1
            human_first = True if kind == 'keep' else rng.random() < 0.5
            draft = row.get('draft') or ''
            target = row.get('target') or ''
            a, b = (target, draft) if human_first else (draft, target)
            lines += [f'## Mục {n}.', f'A: {a}', f'B: {b}', '']
            key[str(n)] = {'id': row.get('id') or '', 'kind': kind,
                           'human': 'A' if human_first else 'B',
                           'tells': row.get('tells') or [],
                           'register': row.get('register') or '',
                           'source': row.get('source') or '',
                           'generator': row.get('generator') or ''}
            judge.append({'n': n, 'id': row.get('id') or '', 'kind': kind,
                          'register': row.get('register') or '',
                          'draft': draft, 'target': target, 'human_first': human_first})
    path.with_name(path.name + '.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    path.with_name(path.name + '.key.json').write_text(
        json.dumps({'seed': seed, 'items': key}, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
    with path.with_name(path.name + '.jsonl').open('w', encoding='utf-8') as f:
        for row in judge:
            f.write(json.dumps(row, ensure_ascii=False) + '\n')
    return {'items': len(judge), 'seed': seed,
            'by_kind': dict(Counter(row['kind'] for row in judge)),
            'by_register': dict(Counter(row['register'] for row in judge))}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--per-kind', default='reuse=20,t1=20,t2=20,keep=10',
                    help='quota per kind, e.g. "reuse=20,t1=20,t2=20,keep=10"')
    ap.add_argument('--seed', type=int, default=20261206)
    ap.add_argument('--out', default='audit/mixed', help='output prefix; .md, .key.json, .jsonl are added')
    ap.add_argument('--data-dir', default=str(HERE / 'data'))
    args = ap.parse_args(argv)

    available = load_rows(args.data_dir)
    quota = redistribute(parse_quota(args.per_kind), available)
    rng = random.Random(args.seed)
    picked, short = [], []
    for kind, want in quota.items():
        rows = sample(available.get(kind, []), want, rng) if want > 0 else []
        picked.append((kind, rows))
        if len(rows) < want:
            short.append(f'{kind} {len(rows)}/{want}')
    if short:
        warn('quota not met: ' + ', '.join(short))
    if not any(rows for _, rows in picked):
        sys.exit(f'no train/dev rows to audit under {args.data_dir}')
    summary = write_sheet(args.out, picked, args.seed, rng)
    print(f"{summary['items']} items -> {args.out}.md "
          f"({summary['by_kind']}); answers: N: A|B|= , Có|Không")
    return 0


if __name__ == '__main__':
    sys.exit(main())
