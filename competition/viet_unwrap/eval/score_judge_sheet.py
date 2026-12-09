#!/usr/bin/env python3
"""Score a blind draft-vs-output sheet: human-likeness, information and defects, per kind.

Answers are one line per item:
`N: human=A|B|= infoA=yes|added|lost infoB=yes|added|lost defectA=yes|no defectB=yes|no`
The key says which side is the draft, so only the output side's info and defect are scored.
With two answer files the script also prints pairwise agreement on the human question.
"""
import argparse
import json
import re
import sys
from pathlib import Path

LINE_RE = re.compile(r'^\s*(\d+)\s*[:.)]\s*(.*)$')
PAIR_RE = re.compile(r'([A-Za-z]+)\s*=\s*([^\s,;|]+)')
ALIASES = {'co': 'yes', 'có': 'yes', 'khong': 'no', 'không': 'no', 'them': 'added',
           'thêm': 'added', 'mat': 'lost', 'mất': 'lost', 'same': '='}
INFO = {'yes': 'keeps', 'added': 'added', 'lost': 'lost'}
COLS = ('n_items', 'n_human', 'output_human', 'equal', 'keeps', 'added', 'lost', 'defect')


def warn(message):
    print(f'warning: {message}', file=sys.stderr)


def parse_answers(path):
    """n -> lower-cased answer fields; every unparsed line is reported."""
    answers, invalid = {}, []
    for line in Path(path).read_text(encoding='utf-8').splitlines():
        if not line.strip():
            continue
        match = LINE_RE.match(line)
        if not match:
            invalid.append(line.strip())
            continue
        fields = {}
        for key, value in PAIR_RE.findall(match.group(2)):
            value = value.lower().rstrip('.,;:')
            fields[key.lower()] = ALIASES.get(value, value)
        answers[int(match.group(1))] = fields
    return answers, invalid


def judge(item, answer):
    """One item's verdict, or None when the line is missing."""
    if answer is None:
        return None
    human = answer.get('human')
    output = 'b' if (item.get('draft_side') or 'A').upper() == 'A' else 'a'
    info, defect = answer.get('info' + output), answer.get('defect' + output)
    return {'human': human if human in ('a', 'b', '=') else None,
            'output_human': human == output, 'equal': human == '=',
            'info': info if info in INFO else None,
            'defect': defect if defect in ('yes', 'no') else None}


def new_acc():
    return {'n_items': 0, 'n_human': 0, 'output_human': 0, 'equal': 0, 'n_info': 0,
            'keeps': 0, 'added': 0, 'lost': 0, 'n_defect': 0, 'defect': 0, 'missing': []}


def add(acc, n, verdict):
    acc['n_items'] += 1
    if verdict is None:
        acc['missing'].append(n)
        return
    if verdict['human'] is not None:
        acc['n_human'] += 1
        acc['output_human'] += verdict['output_human']
        acc['equal'] += verdict['equal']
    if verdict['info'] is not None:
        acc['n_info'] += 1
        acc[INFO[verdict['info']]] += 1
    if verdict['defect'] is not None:
        acc['n_defect'] += 1
        acc['defect'] += verdict['defect'] == 'yes'


def rate(got, n):
    return round(got / n, 3) if n else 0.0


def finalize(acc):
    out = dict(acc)
    for key in ('output_human', 'equal'):
        out[key] = rate(acc[key], acc['n_human'])
    for key in ('keeps', 'added', 'lost'):
        out[key] = rate(acc[key], acc['n_info'])
    out['defect'] = rate(acc['defect'], acc['n_defect'])
    return out


def build_stats(key, answers):
    per_kind, overall = {}, new_acc()
    for n_str in sorted((k for k in key if k.isdigit()), key=int):
        n, item = int(n_str), key[n_str]
        verdict = judge(item, answers.get(n))
        add(per_kind.setdefault(item.get('kind') or '', new_acc()), n, verdict)
        add(overall, n, verdict)
    return per_kind, overall


def print_table(title, table):
    print(title)
    print(f"{'':10} " + ' '.join(f'{col[:6]:>6}' for col in COLS))
    for label, row in table.items():
        cells = [f'{row[col]:6d}' if col in ('n_items', 'n_human') else f'{row[col]:6.3f}'
                 for col in COLS]
        print(f'{label[:10]:10} ' + ' '.join(cells))


def agreement(key, first, second):
    same = total = 0
    for n_str in key:
        if not n_str.isdigit():
            continue
        a = judge(key[n_str], first.get(int(n_str)))
        b = judge(key[n_str], second.get(int(n_str)))
        if a and b and a['human'] and b['human']:
            total += 1
            same += a['human'] == b['human']
    return same, total


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--key', required=True, help='sheet.key.json written by make_judge_sheet.py')
    ap.add_argument('--answers', required=True, action='append',
                    help='answers file, one line per item; repeat for a second judge')
    args = ap.parse_args(argv)

    key = json.loads(Path(args.key).read_text(encoding='utf-8'))
    parsed = []
    for path in args.answers:
        answers, invalid = parse_answers(path)
        if invalid:
            warn(f'{path}: {len(invalid)} unparsed line(s), e.g. {invalid[0][:60]!r}')
        parsed.append(answers)

    per_kind, overall = build_stats(key, parsed[0])
    print_table('Per kind', {label: finalize(acc) for label, acc in per_kind.items()})
    print()
    print_table('Overall', {'all': finalize(overall)})
    if overall['missing']:
        warn(f"{len(overall['missing'])} item(s) without an answer line, e.g. {overall['missing'][:3]}")
    if len(parsed) > 1:
        same, total = agreement(key, parsed[0], parsed[1])
        print()
        print(f'Q1 agreement: {same}/{total} = {rate(same, total):.3f}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
