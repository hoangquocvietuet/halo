#!/usr/bin/env python3
"""Score a blind social-pair sheet: human pick, information match, AI tics and agreement.

Answers are one line per item:
`N: A|B, Có|Không, Có|Không`
The key says which side is the draft, so the human side is the other one. The gate passes when
the judge picks the human text at >= 0.80 and reports the same information at >= 0.85.
"""
import argparse
import itertools
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from common import load_jsonl  # noqa: E402

LINE_RE = re.compile(r'^\s*(\d+)\s*[:.)]\s*(.*)$')
FIELD_RE = re.compile(r'[,;|]+')
TRIM = ' .,;:`"\''
YES = {'có', 'co', 'yes', 'y', 'đúng', 'dung'}
NO = {'không', 'khong', 'no', 'n', 'sai'}


def warn(message):
    print(f'warning: {message}', file=sys.stderr)


def yes_no(value):
    token = value.strip(TRIM).lower()
    if token in YES:
        return True
    if token in NO:
        return False
    return None


def parse_answers(path):
    """n -> {'human': 'a'|'b', 'same': bool, 'tic': bool}; malformed lines as (lineno, text)."""
    answers, invalid = {}, []
    for lineno, line in enumerate(Path(path).read_text(encoding='utf-8').splitlines(), 1):
        if not line.strip():
            continue
        match = LINE_RE.match(line)
        if not match:
            invalid.append((lineno, line.strip()))
            continue
        fields = [field for field in FIELD_RE.split(match.group(2)) if field.strip()]
        human = fields[0].strip(TRIM).lower() if fields else ''
        same = yes_no(fields[1]) if len(fields) > 1 else None
        tic = yes_no(fields[2]) if len(fields) > 2 else None
        if human not in ('a', 'b') or same is None or tic is None:
            invalid.append((lineno, line.strip()))
            continue
        answers[int(match.group(1))] = {'human': human, 'same': same, 'tic': tic}
    return answers, invalid


def human_side(item):
    return 'b' if str(item.get('draft_side') or 'A').upper() == 'A' else 'a'


def verdict_for(item, answer):
    if answer is None:
        return None
    return {'human': answer['human'] == human_side(item),
            'same': answer['same'], 'tic': answer['tic']}


def new_acc():
    return {'n': 0, 'human': 0, 'same': 0, 'tic': 0, 'missing': []}


def add(acc, n, verdict):
    if verdict is None:
        acc['missing'].append(n)
        return
    acc['n'] += 1
    acc['human'] += verdict['human']
    acc['same'] += verdict['same']
    acc['tic'] += verdict['tic']


def rate(got, n):
    return round(got / n, 3) if n else 0.0


def finalize(acc):
    return {'n': acc['n'], 'human': rate(acc['human'], acc['n']),
            'same': rate(acc['same'], acc['n']), 'tic': rate(acc['tic'], acc['n'])}


def build_stats(key, meta, answers):
    overall = new_acc()
    groups = {'register': {}, 'source': {}, 'generator': {}}
    for n_str in sorted((k for k in key if k.isdigit()), key=int):
        n, item = int(n_str), key[n_str]
        row = meta.get(item.get('id') or '') or {}
        verdict = verdict_for(item, answers.get(n))
        add(overall, n, verdict)
        for bucket in groups:
            add(groups[bucket].setdefault(row.get(bucket) or '', new_acc()), n, verdict)
    return overall, {bucket: dict(sorted(rows.items())) for bucket, rows in groups.items()}


def print_table(title, table):
    print(title)
    print(f"{'':28} {'n':>4} {'human':>7} {'same':>7} {'tic':>7}")
    for label, acc in table.items():
        row = finalize(acc)
        print(f'{label[:28]:28} {row["n"]:4d} {row["human"]:7.3f} {row["same"]:7.3f} '
              f'{row["tic"]:7.3f}')


def agreement(key, first, second):
    """Per question: (same, total) over items both judges answered."""
    counts = {name: [0, 0] for name in ('human', 'same', 'tic')}
    for n_str in sorted((k for k in key if k.isdigit()), key=int):
        a, b = first.get(int(n_str)), second.get(int(n_str))
        if a is None or b is None:
            continue
        for name, count in counts.items():
            count[1] += 1
            count[0] += a[name] == b[name]
    return counts


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--key', default='results/judge/soc-sheet.key.json',
                    help='sheet key written by make_soc_sheet.py')
    ap.add_argument('--meta', default='results/judge/soc-sheet.jsonl',
                    help='item metadata written by make_soc_sheet.py')
    ap.add_argument('--answers', required=True, nargs='+', action='append',
                    help='answers file(s), one line per item; repeat or list several')
    args = ap.parse_args(argv)
    paths = [path for group in args.answers for path in group]

    key_path, meta_path = Path(args.key), Path(args.meta)
    for path in (key_path, meta_path):
        if not path.is_file():
            sys.exit(f'missing {path}')
    key = json.loads(key_path.read_text(encoding='utf-8'))
    meta = {row.get('id'): row for row in load_jsonl(meta_path)}

    parsed, malformed = [], []
    for path in paths:
        answers, invalid = parse_answers(path)
        parsed.append(answers)
        malformed += [f'{path}:{lineno}: {line[:80]}' for lineno, line in invalid]

    overall, groups = build_stats(key, meta, parsed[0])
    print_table('Overall', {'all': overall})
    for bucket in ('register', 'source', 'generator'):
        print()
        print_table(f'By {bucket}', groups[bucket])

    human_rate = overall['human'] / overall['n'] if overall['n'] else 0.0
    same_rate = overall['same'] / overall['n'] if overall['n'] else 0.0
    passed = overall['n'] > 0 and human_rate >= 0.80 and same_rate >= 0.85
    print()
    print(f"gate: {'PASS' if passed else 'FAIL'} "
          f'(human-pick={human_rate:.3f} >= 0.80, same={same_rate:.3f} >= 0.85)')
    if overall['missing']:
        warn(f"missing answers: {len(overall['missing'])} item(s), "
             f"n={overall['missing'][:10]}")

    if len(parsed) > 1:
        print()
        for i, j in itertools.combinations(range(len(parsed)), 2):
            counts = agreement(key, parsed[i], parsed[j])
            bits = [f'{label} {same}/{total} = {rate(same, total):.3f}'
                    for label, (same, total) in zip(('Q1', 'Q2', 'Q3'),
                                                    (counts['human'], counts['same'],
                                                     counts['tic']))]
            print(f'agreement {Path(paths[i]).name} vs {Path(paths[j]).name}: ' + ', '.join(bits))

    if malformed:
        print()
        print(f'Malformed lines ({len(malformed)}):')
        for line in malformed:
            print('  ' + line)
    return 0


if __name__ == '__main__':
    sys.exit(main())
