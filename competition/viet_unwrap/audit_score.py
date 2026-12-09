#!/usr/bin/env python3
"""Score a blind A/B audit sheet and print the per-kind/per-register table plus the 85% gate.

Answers are one line per item: `N: A|B|= , Có|Không` (spacing, case, `co`/`khong` without
diacritics and missing lines are tolerated). Gate kinds are reuse, t1 and t2; keep rows must
answer `=` when both texts carry the same information.
"""
import argparse
import json
import re
import sys
from pathlib import Path

GATE_KINDS = ('reuse', 't1', 't2')
GATE = 0.85
LINE_RE = re.compile(r'^\s*(\d+)\s*[:.)]\s*([ab=])\s*(?:[,;|]\s*)?(c[oó]|kh[oô]ng)?\s*[.,;]?\s*$',
                     re.I)


def warn(message):
    print(f'warning: {message}', file=sys.stderr)


def parse_answers(path):
    """n -> {pick, facts}; any line that is not an answer is reported, never silently dropped."""
    answers, invalid = {}, []
    text = Path(path).read_text(encoding='utf-8')
    for line in text.splitlines():
        if not line.strip():
            continue
        m = LINE_RE.match(line)
        if not m:
            invalid.append(line.strip())
            continue
        facts = (m.group(3) or '').lower() in ('co', 'có')
        answers[int(m.group(1))] = {'pick': m.group(2).lower(), 'facts': facts}
    return answers, invalid


def judge(item, answer):
    """One item's verdict, or None when the line is missing."""
    if answer is None:
        return None
    kind = item.get('kind') or ''
    human = (item.get('human') or 'A').lower()
    pick = answer['pick']
    target_better = pick == human
    equal = pick == '='
    facts_ok = bool(answer['facts'])
    if kind == 'keep':
        passed = equal and facts_ok
    else:
        passed = (target_better or equal) and facts_ok
    return {'target_better': target_better, 'equal': equal, 'facts_ok': facts_ok, 'pass': passed}


def new_acc():
    return {'n_items': 0, 'n_answered': 0, 'target_better': 0, 'equal': 0,
            'facts_ok': 0, 'pass': 0, 'failed': [], 'missing': []}


def add(acc, n, outcome):
    acc['n_items'] += 1
    if outcome is None:
        acc['missing'].append(n)
        return
    acc['n_answered'] += 1
    for key in ('target_better', 'equal', 'facts_ok', 'pass'):
        acc[key] += 1 if outcome[key] else 0
    if not outcome['pass']:
        acc['failed'].append(n)


def finalize(acc):
    n = acc['n_answered']
    out = {'n_items': acc['n_items'], 'n_answered': n}
    for key in ('target_better', 'equal', 'facts_ok', 'pass'):
        out[key] = round(acc[key] / n, 3) if n else 0.0
    out['failed'] = acc['failed']
    out['missing'] = acc['missing']
    return out


def build_stats(key_items, answers):
    per_kind, per_register, overall = {}, {}, new_acc()
    gate = {'n_answered': 0, 'pass': 0}
    for n_str, item in sorted(key_items.items(), key=lambda kv: int(kv[0]) if kv[0].isdigit() else 0):
        n = int(n_str)
        outcome = judge(item, answers.get(n))
        for table, label in ((per_kind, item.get('kind') or ''), (per_register, item.get('register') or '')):
            add(table.setdefault(label, new_acc()), n, outcome)
        add(overall, n, outcome)
        if (item.get('kind') or '') in GATE_KINDS:
            if outcome is not None:
                gate['n_answered'] += 1
                gate['pass'] += 1 if outcome['pass'] else 0
    return per_kind, per_register, overall, gate


def print_table(title, table):
    print(title)
    print(f"{'':12} {'items':>5} {'ans':>4} {'target':>7} {'equal':>6} {'facts':>6} {'pass':>6}")
    for label, row in table.items():
        print(f'{label[:12]:12} {row["n_items"]:5d} {row["n_answered"]:4d} '
              f'{row["target_better"]:7.3f} {row["equal"]:6.3f} '
              f'{row["facts_ok"]:6.3f} {row["pass"]:6.3f}')


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--key', required=True, help='the .key.json the sheet was built with')
    ap.add_argument('--answers', required=True, help='answers.txt, one line per item')
    ap.add_argument('--json-out', default='', help='optional path for the JSON result')
    args = ap.parse_args(argv)

    key = json.loads(Path(args.key).read_text(encoding='utf-8'))
    key_items = key.get('items') or {}
    answers, invalid = parse_answers(args.answers)
    if invalid:
        warn(f'{len(invalid)} unparsed answer line(s), e.g. {invalid[0][:60]!r}')

    per_kind, per_register, overall, gate = build_stats(key_items, answers)
    kinds = {label: finalize(acc) for label, acc in per_kind.items()}
    registers = {label: finalize(acc) for label, acc in per_register.items()}
    all_rows = finalize(overall)
    answered = gate['n_answered']
    rate = round(gate['pass'] / answered, 3) if answered else 0.0
    verdict = 'PASS' if answered and rate >= GATE else 'FAIL'
    result = {
        'key': args.key,
        'answers': args.answers,
        'seed': key.get('seed'),
        'gate': {'kinds': list(GATE_KINDS), 'threshold': GATE, 'n_answered': answered,
                 'pass': gate['pass'], 'rate': rate, 'verdict': verdict},
        'overall': all_rows,
        'per_kind': kinds,
        'per_register': registers,
        'invalid_lines': invalid,
    }

    print_table('Per kind', kinds)
    print()
    print_table('Per register', registers)
    print()
    print_table('Overall', {'all': all_rows})
    print()
    print(f"gate ({'+'.join(GATE_KINDS)}): {gate['pass']}/{answered} = {rate:.3f} -> {verdict} "
          f'(>= {GATE:.2f})')
    for label, row in kinds.items():
        print(f'failing {label}: {row["failed"] or "-"}')
    print()
    print(json.dumps(result, ensure_ascii=False, indent=1))
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(result, ensure_ascii=False, indent=1) + '\n',
                                       encoding='utf-8')
    return 0


if __name__ == '__main__':
    sys.exit(main())
