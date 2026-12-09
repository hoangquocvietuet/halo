"""LLM fact verifier for rewrite pairs: strict same-information check.

filter      keep only rows whose draft and target carry the same facts.
calibrate   score the verifier against the blind judge sheet.

The teacher is configured exactly like gen_synthetic.py (LLM_BASE_URL, LLM_API_KEY,
LLM_MODEL, LLM_EXTRA_JSON); verdict calls are cached in data/verify-cache.jsonl.
"""
import argparse
import json
import re
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import common
import llm

HERE = Path(__file__).resolve().parent
VERIFY_CACHE = HERE / 'data' / 'verify-cache.jsonl'
MAX_TOKENS = 160

SYSTEM = (
    'You compare two Vietnamese texts. Decide whether they carry the same information.\n'
    'Numbers, names, events, causes, claims and relations must match. Count as a difference '
    'any fact, number, name, cause, claim, relation, speculation about facts, or extra detail '
    'present in one text and missing from the other.\n'
    'Do NOT count as a difference: rephrasing, word order, connectives, register, politeness '
    'particles, fillers, or hedges that assert nothing new.\n'
    'An extra clause that states a new claim, a cause, a speculation about facts, or a new '
    'detail DOES count as a difference.\n'
    'Return only one JSON object, with no prose and no code fences: '
    '{"same": true|false, "added": "at most 12 words naming a claim present in one text and '
    'not the other; empty when same is true"}.'
)
RETRY = ('Your previous reply was not valid JSON. Reply again with only this JSON object and '
         'nothing else: {"same": true or false, "added": "..."}')
ANSWER_RE = re.compile(r'^\s*(\d+)\s*:\s*[^,]*,\s*(Có|Không)\s*$', re.UNICODE)


def build_messages(draft, target):
    """English instructions around the two Vietnamese texts."""
    return [
        {'role': 'system', 'content': SYSTEM},
        {'role': 'user',
         'content': f'DRAFT:\n{str(draft or "").strip()}\n\nTARGET:\n{str(target or "").strip()}'},
    ]


def parse_verdict(text):
    """Strict JSON object with a boolean same; anything else is not a verdict."""
    try:
        obj = json.loads((text or '').strip())
    except (TypeError, ValueError):
        return None
    if not isinstance(obj, dict) or not isinstance(obj.get('same'), bool):
        return None
    added = obj.get('added')
    added = '' if added is None else str(added)
    return {'same': obj['same'], 'added': ' '.join(added.split())[:240]}


def verify_pair(client, draft, target):
    """One verdict, with a single corrective retry after a non-JSON reply."""
    base = build_messages(draft, target)
    messages = base
    for attempt in range(2):
        try:
            text, _usage = client.chat(messages, temperature=0.0, max_tokens=MAX_TOKENS)
        except llm.BudgetExceeded:
            return {'same': None, 'added': '', 'status': 'budget'}
        except llm.LLMError as exc:
            return {'same': None, 'added': '', 'status': 'error', 'error': str(exc)[:200]}
        verdict = parse_verdict(text)
        if verdict is not None:
            verdict['status'] = 'ok'
            return verdict
        if attempt == 0:
            messages = base + [{'role': 'user', 'content': RETRY}]
    return {'same': None, 'added': '', 'status': 'unparsed'}


def print_totals(client):
    print(f'totals: calls {client.calls}  cache-hits {client.hits}  '
          f'cost ${client.budget.spent_usd:.4f}')


def make_client(budget_usd=None):
    client = llm.Client(cache_path=VERIFY_CACHE, budget_usd=budget_usd)
    if not client.model:
        raise SystemExit('set LLM_MODEL (and LLM_BASE_URL/LLM_API_KEY for the teacher)')
    print(f'verifier: {client.generator()}')
    return client


def write_jsonl(path, rows):
    with common.JsonlWriter(path) as writer:
        for row in rows:
            writer.write(row)


def clip(text, limit=160):
    text = ' '.join(str(text or '').split())
    return text if len(text) <= limit else text[:limit - 3] + '...'


def cmd_filter(args):
    rows = list(common.load_jsonl(args.inp))
    if not rows:
        raise SystemExit(f'no rows in {args.inp}')
    client = make_client(args.budget_usd)

    def check(row):
        return row, verify_pair(client, row.get('draft', ''), row.get('target', ''))

    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        results = list(pool.map(check, rows))
    kept, rejected = [], []
    stats = Counter()
    for row, verdict in results:
        stats[verdict['status']] += 1
        if verdict['status'] != 'ok':
            continue
        if verdict['same']:
            kept.append(row)
        else:
            rejected.append(row)
    write_jsonl(args.out, kept)
    if args.rejected:
        write_jsonl(args.rejected, rejected)
    print(f'filter: rows {len(rows)}  kept {len(kept)}  changed {len(rejected)}  '
          f'unparsed {stats["unparsed"]}  budget {stats["budget"]}  errors {stats["error"]}')
    first_error = next((verdict.get('error', '') for _row, verdict in results
                        if verdict['status'] == 'error' and verdict.get('error')), '')
    if first_error:
        print(f'first error: {first_error}')
    print_totals(client)
    return 0


def load_labels(path):
    labels = {}
    with Path(path).open(encoding='utf-8') as handle:
        for line in handle:
            match = ANSWER_RE.match(line)
            if match:
                labels[int(match.group(1))] = match.group(2) == 'Có'
    return labels


def empty_matrix():
    return {'tp': 0, 'fp': 0, 'fn': 0, 'tn': 0}


def ratio(num, den):
    return num / den if den else None


def fmt(value):
    return 'n/a' if value is None else f'{value:.2f}'


def cmd_calibrate(args):
    labels = load_labels(args.labels)
    items = [row for row in list(common.load_jsonl(args.items))
             if row.get('kind') != 'keep']
    if not items:
        raise SystemExit(f'no non-keep items in {args.items}')
    client = make_client()

    def check(item):
        return item, verify_pair(client, item.get('draft', ''), item.get('target', ''))

    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        results = list(pool.map(check, items))
    kinds = sorted({str(item.get('kind') or 'unknown') for item in items})
    groups = {kind: empty_matrix() for kind in kinds}
    unparsed = Counter()
    missing = 0
    disagreements = []
    for item, verdict in results:
        kind = str(item.get('kind') or 'unknown')
        try:
            n = int(item.get('n'))
        except (TypeError, ValueError):
            missing += 1
            continue
        if n not in labels:
            missing += 1
            continue
        judge_same = labels[n]
        if verdict['status'] != 'ok':
            unparsed[(kind, verdict['status'])] += 1
            continue
        ver_changed = verdict['same'] is False
        judge_changed = not judge_same
        group = groups.setdefault(kind, empty_matrix())
        if judge_changed and ver_changed:
            group['tp'] += 1
        elif judge_changed:
            group['fn'] += 1
        elif ver_changed:
            group['fp'] += 1
        else:
            group['tn'] += 1
        if ver_changed != judge_changed:
            disagreements.append((n, kind, judge_same, verdict, item))
    print(f'calibrate: items {len(items)} (non-keep)  labels {len(labels)}  missing {missing}')
    print('positive = changed (judge Không); verifier changed = same:false')
    print(f'{"kind":8} {"TP":>4} {"FP":>4} {"FN":>4} {"TN":>4}  '
          f'{"prec":>5} {"rec":>5} {"agree":>5}  unparsed')
    total = empty_matrix()
    for kind in sorted(groups):
        group = groups[kind]
        tp, fp, fn, tn = group['tp'], group['fp'], group['fn'], group['tn']
        for key in group:
            total[key] += group[key]
        count = tp + fp + fn + tn
        bad = sum(value for (name, _status), value in unparsed.items() if name == kind)
        print(f'{kind:8} {tp:4d} {fp:4d} {fn:4d} {tn:4d}  '
              f'{fmt(ratio(tp, tp + fp)):>5} {fmt(ratio(tp, tp + fn)):>5} '
              f'{fmt(ratio(tp + tn, count)):>5}  {bad}')
    tp, fp, fn, tn = total['tp'], total['fp'], total['fn'], total['tn']
    count = tp + fp + fn + tn
    print(f'{"all":8} {tp:4d} {fp:4d} {fn:4d} {tn:4d}  '
          f'{fmt(ratio(tp, tp + fp)):>5} {fmt(ratio(tp, tp + fn)):>5} '
          f'{fmt(ratio(tp + tn, count)):>5}  {sum(unparsed.values())}')
    if unparsed:
        print(f'unparsed/errors: {dict(unparsed)}')
    if disagreements:
        print('disagreements (up to 10):')
        for n, kind, judge_same, verdict, item in disagreements[:10]:
            judge = 'Có' if judge_same else 'Không'
            verifier = 'same' if verdict['same'] else 'changed'
            print(f'  {n} {kind} judge={judge} verifier={verifier} '
                  f'added={verdict["added"]!r}')
            print(f'    draft:  {clip(item.get("draft", ""))}')
            print(f'    target: {clip(item.get("target", ""))}')
    else:
        print('disagreements: none')
    print_totals(client)
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='cmd', required=True)
    flt = sub.add_parser('filter', help='keep only same-information rows')
    flt.add_argument('--in', dest='inp', required=True, help='input jsonl pairs')
    flt.add_argument('--out', required=True, help='kept rows')
    flt.add_argument('--rejected', help='optional changed rows')
    flt.add_argument('--workers', type=int, default=8)
    flt.add_argument('--budget-usd', type=float, default=0.2)
    flt.set_defaults(func=cmd_filter)
    cal = sub.add_parser('calibrate', help='score against the blind judge sheet')
    cal.add_argument('--labels', required=True, help='judge330.answers.txt')
    cal.add_argument('--items', required=True, help='judge330.jsonl')
    cal.add_argument('--workers', type=int, default=8)
    cal.set_defaults(func=cmd_calibrate)
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == '__main__':
    sys.exit(main())
