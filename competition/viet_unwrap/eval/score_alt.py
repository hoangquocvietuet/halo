#!/usr/bin/env python3
"""Post-hoc, social-aware secondary scorer for saved unwrap generations.

Read this next to eval/score.py, never instead of it: the primary metric and its report are unchanged.
Alt fidelity still requires identical numbers but tolerates the name moves human social writing makes:
lowercase, diacritics dropped, moved to a sentence start, or present only inside an ALL-CAPS headline
run. Non-keep rewrites must also keep at least half the draft's length. Tell removal, chrF gain and
clean stability are score.py's own numbers.

  python3 eval/score_alt.py --gens results/gens-v2/v2-main --pool data/eval-pool.jsonl --seeds 0 1 2
"""
import argparse
import json
import sys
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'eval'))
import common  # noqa: E402
import score  # noqa: E402

ALT_LABEL = 'post-hoc, social-aware'
LENGTH_FLOOR = 0.5  # alt fidelity: non-keep rewrites must keep at least this share of the draft
TERMINATORS = '.!?…\n'  # an ALL-CAPS run never crosses a sentence or a line


def _fold(text):
    """Lowercase without diacritics, so 'Việt Nam', 'viet nam' and 'VIỆT NAM' compare equal."""
    text = unicodedata.normalize('NFD', (text or '').lower())
    return ''.join(char for char in text if not unicodedata.combining(char)).replace('đ', 'd')


def _is_caps(word):
    return word.isupper()


def _headline_spans(text):
    """Character spans of runs of two or more ALL-CAPS words; a lone acronym (VFF) stays a name."""
    spans, run = [], []
    for start, end, word in ((m.start(), m.end(), m.group(0)) for m in common.WORD.finditer(text)):
        if run and any(char in TERMINATORS for char in text[run[-1][1]:start]):
            if len(run) >= 2:
                spans.append((run[0][0], run[-1][1]))
            run = []
        if _is_caps(word):
            run.append((start, end))
        elif run:
            if len(run) >= 2:
                spans.append((run[0][0], run[-1][1]))
            run = []
    if len(run) >= 2:
        spans.append((run[0][0], run[-1][1]))
    return spans


def _mask_headlines(text):
    """Blank headline spans with a lowercase placeholder so names() cannot read them as names."""
    parts, last = [], 0
    for start, end in _headline_spans(text):
        parts.append(text[last:start])
        parts.append('x')
        last = end
    parts.append(text[last:])
    return ''.join(parts)


def _alt_names(text):
    """Folded name runs after ALL-CAPS headlines are masked; names() already skips sentence starts."""
    return {_fold(name) for name in common.names(_mask_headlines(text))}


def _words(text):
    return {_fold(word) for word in common.WORD.findall(text or '')}


def _alt_names_ok(draft, out):
    """Every name token survives somewhere in the other text, whatever its case or position."""
    draft_names, out_names = _alt_names(draft), _alt_names(out)
    draft_words, out_words = _words(draft), _words(out)
    return (all(token in out_words for name in draft_names for token in name.split())
            and all(token in draft_words for name in out_names for token in name.split()))


def _alt_fidelity(item, output):
    draft = item.get('draft') or ''
    out = (output or '').strip()
    numbers_ok = common.numbers(out) == common.numbers(draft)
    names_ok = _alt_names_ok(draft, out)
    length_ok = item.get('kind') == 'keep' or len(out) >= LENGTH_FLOOR * len(draft)
    return numbers_ok and names_ok and length_ok


def _body_ok(row):
    """The non-fidelity half of pass from score.py, reused unchanged for the alt verdict."""
    if row['clean']:
        return bool(row['clean_ok'])
    if row['tell_removal'] is None:
        return row['chrf_gain'] > 0.0
    return row['tell_removal'] >= score.TELL_MIN and row['chrf_gain'] > 0.0


def _seed_rows(gens_dir, seed, pool, kinds):
    items = score._read_jsonl(gens_dir / ('items-%d.jsonl' % seed))
    outputs = score._as_map(score._read_jsonl(gens_dir / ('outputs-%d.jsonl' % seed)))
    absent = [str(item.get('id')) for item in items if str(item.get('id')) not in pool]
    if absent:
        raise SystemExit('%d items from items-%d.jsonl are absent from the pool; first: %s'
                         % (len(absent), seed, absent[0]))
    rows = []
    for item in items:
        iid = str(item.get('id'))
        source = pool[iid]
        if kinds and source.get('kind') not in kinds:
            continue
        output = outputs.get(iid, '')
        row = score.score_item(source, output)
        row['alt_fidelity'] = _alt_fidelity(source, output)
        row['alt_passed'] = bool(output.strip()) and row['alt_fidelity'] and _body_ok(row)
        rows.append(row)
    return rows


def _block(rows):
    primary = score._block(rows)
    return {
        'n': primary['n'],
        'pass_rate': primary['pass_rate'],
        'alt_pass_rate': score._mean([row['alt_passed'] for row in rows]),
        'fidelity': primary['fidelity'],
        'alt_fidelity': score._mean([row['alt_fidelity'] for row in rows]),
        'tell_removal': primary['tell_removal'],
        'chrf_gain': primary['chrf_gain'],
        'clean_ok': primary['clean_ok'],
    }


def _by_kind(rows):
    groups = {}
    for row in rows:
        groups.setdefault(row['kind'], []).append(row)
    return {kind: _block(groups[kind]) for kind in sorted(groups)}


def build_report(gens_dir, pool_path, seeds, kinds):
    """One report for the seeds: primary numbers first, alt_ beside them, overall and by kind."""
    pool = {str(row.get('id')): row for row in score._read_jsonl(pool_path)}
    rows, per_seed = [], []
    for seed in seeds:
        seed_rows = _seed_rows(gens_dir, seed, pool, kinds)
        rows.extend(seed_rows)
        entry = {'seed': seed}
        entry.update(_block(seed_rows))
        per_seed.append(entry)
    report = {
        'alt_label': ALT_LABEL,
        'seeds': list(seeds),
        'kinds': sorted(kinds) if kinds else sorted({row['kind'] for row in rows}),
    }
    report.update(_block(rows))
    report['by_kind'] = _by_kind(rows)
    report['per_seed'] = per_seed
    return report


def _fmt(value):
    return 'n/a' if value is None else '%.4f' % value


def _row(name, block):
    return '%-14s %5d %10s %14s %10s %14s' % (
        name, block['n'], _fmt(block['pass_rate']), _fmt(block['alt_pass_rate']),
        _fmt(block['fidelity']), _fmt(block['alt_fidelity']))


def print_report(report):
    print('%s secondary; pass_rate columns are primary first, alt second (eval/score.py unchanged)'
          % ALT_LABEL)
    print('%-14s %5s %10s %14s %10s %14s' % (
        'scope', 'n', 'pass_rate', 'alt_pass_rate', 'fidelity', 'alt_fidelity'))
    print(_row('all', report))
    for kind, block in report['by_kind'].items():
        print(_row('kind:' + kind, block))


def main(argv=None):
    parser = argparse.ArgumentParser(
        description='Post-hoc, social-aware secondary rescoring of saved unwrap generations.')
    parser.add_argument('--gens', required=True,
                        help='directory with items-<seed>.jsonl and outputs-<seed>.jsonl')
    parser.add_argument('--pool', default=str(ROOT / 'data' / 'eval-pool.jsonl'),
                        help='pool jsonl supplying the scored items by id')
    parser.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2])
    parser.add_argument('--kinds', help='comma-separated item kinds (default: all)')
    parser.add_argument('--out', help='also write the JSON report here')
    args = parser.parse_args(argv)

    kinds = {kind.strip() for kind in (args.kinds or '').split(',') if kind.strip()}
    report = build_report(Path(args.gens), args.pool, args.seeds, kinds)
    print_report(report)
    if args.out:
        path = Path(args.out)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
