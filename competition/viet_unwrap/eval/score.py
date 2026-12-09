#!/usr/bin/env python3
"""Deterministic scorer for the unwrap eval: fidelity, tell removal, chrF gain, clean stability.

Scoring imports only the standard library plus this repo's common.py and viet_scan.py, so it runs on
a CPU box; generation (run_eval.py) imports torch/transformers/peft lazily.

  python3 eval/score.py --items eval/out/items-0.jsonl --outputs eval/out/outputs-0.jsonl
"""
import argparse
import json
import sys
import unicodedata
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import common  # noqa: E402
import viet_scan  # noqa: E402

MAX_ORDER = 6  # character n-grams 1..6
BETA = 2.0  # chrF2 weights recall higher than precision
CLEAN_EDIT_MAX = 0.05  # a clean item may be touched at most this much
TELL_MIN = 0.5  # a draft tell is "removed" once half the tell ids are gone
SCAN_REGISTER = {'ke': 'narration', 'bao': 'narration', 'blog': 'chat',
                 'forum': 'chat', 'giai-thich': 'doc',
                 'social-post': 'chat', 'social-comment': 'chat'}


def _ngrams(text, n):
    text = unicodedata.normalize('NFC', text or '')
    return Counter(text[i:i + n] for i in range(len(text) - n + 1))


def _pr(hyp, ref, n):
    """Precision and recall over one n-gram order; empty/vs-empty counts as a perfect order."""
    h, r = _ngrams(hyp, n), _ngrams(ref, n)
    if not h and not r:
        return 1.0, 1.0
    if not h or not r:
        return 0.0, 0.0
    overlap = sum((h & r).values())
    return overlap / sum(h.values()), overlap / sum(r.values())


def chrf(hyp, ref, max_order=MAX_ORDER, beta=BETA):
    """chrF with character n-grams 1..max_order: mean precision/recall over orders, then F_beta."""
    if not ref:
        return 1.0 if not hyp else 0.0
    if not hyp:
        return 0.0
    ps, rs = zip(*(_pr(hyp, ref, n) for n in range(1, max_order + 1)))
    prec, rec = sum(ps) / len(ps), sum(rs) / len(rs)
    if prec <= 0.0 and rec <= 0.0:
        return 0.0
    b2 = beta * beta
    denom = b2 * prec + rec
    return 0.0 if denom == 0.0 else (1.0 + b2) * prec * rec / denom


def scan_register(register):
    """viet_scan register for an eval row register; unknown registers read as narration."""
    return SCAN_REGISTER.get(register or '', 'narration')


def tell_hits(text, register='ke'):
    """Finding counts per tell id, scanned at the row register's mapping."""
    hits = Counter()
    for finding in viet_scan.scan_text(text or '', register=scan_register(register)):
        hits[finding['id']] += 1
    return hits


def removable_tells(draft, reference, register='ke'):
    """Tell ids the reference removes or repeats less: its finding count is strictly lower."""
    if draft == reference:
        return []
    draft_hits = tell_hits(draft, register)
    ref_hits = tell_hits(reference, register)
    return sorted(tell for tell, count in draft_hits.items() if ref_hits.get(tell, 0) < count)


def tells_of(text, register='ke'):
    """Scanner tell ids present in a text, at the row register's mapping."""
    return set(tell_hits(text, register))


def score_item(item, output):
    """One item's metrics; `output` is the model's rewrite of `item['draft']`."""
    draft = item.get('draft') or ''
    reference = item.get('reference')
    if reference is None:
        reference = draft
    out = (output or '').strip()

    fidelity = common.numbers(out) == common.numbers(draft) and common.names(out) == common.names(draft)
    tells_in = list(item.get('tells_in') or [])
    if tells_in:
        present = tells_of(out, item.get('register') or 'ke')
        tell_removal = sum(1 for tell in tells_in if tell not in present) / len(tells_in)
    else:
        tell_removal = None
    chrf_gain = chrf(out, reference) - chrf(draft, reference)
    clean = draft == reference
    clean_ok = common.edit_ratio(out, draft) <= CLEAN_EDIT_MAX if clean else None

    if clean:
        body_ok = bool(clean_ok)
    elif tell_removal is None:  # no removable tell in the draft: only the reference move counts
        body_ok = chrf_gain > 0.0
    else:
        body_ok = tell_removal >= TELL_MIN and chrf_gain > 0.0
    # An empty rewrite fails even when fidelity would pass vacuously on a draft with no number/name.
    passed = bool(out) and fidelity and body_ok

    return {
        'id': str(item.get('id')),
        'kind': item.get('kind') or '',
        'register': item.get('register') or '',
        'clean': clean,
        'fidelity': fidelity,
        'tell_removal': tell_removal,
        'chrf_gain': chrf_gain,
        'clean_ok': clean_ok,
        'passed': passed,
        'empty': not out,
        'length_ratio': (len(out) / len(draft)) if draft else 0.0,
    }


def _mean(values):
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None


def _stats(values):
    values = [v for v in values if v is not None]
    if not values:
        return {'mean': None, 'std': None, 'min': None, 'max': None}
    mean = sum(values) / len(values)
    var = sum((v - mean) ** 2 for v in values) / len(values)
    return {'mean': mean, 'std': var ** 0.5, 'min': min(values), 'max': max(values)}


def _block(rows):
    return {
        'n': len(rows),
        'pass_rate': _mean([r['passed'] for r in rows]),
        'fidelity': _mean([r['fidelity'] for r in rows]),
        'tell_removal': _mean([r['tell_removal'] for r in rows]),
        'chrf_gain': _mean([r['chrf_gain'] for r in rows]),
        'clean_ok': _mean([r['clean_ok'] for r in rows]),
    }


def _group(rows, field):
    groups = {}
    for row in rows:
        groups.setdefault(row[field], []).append(row)
    return {key: _block(groups[key]) for key in sorted(groups)}


def _as_map(outputs):
    if isinstance(outputs, dict):
        return {str(key): value for key, value in outputs.items()}
    return {str(row.get('id')): row.get('output', '') for row in outputs}


def score_outputs(items, outputs):
    """Aggregate item metrics plus per-register and per-kind breakdowns for one eval subset."""
    predicted = _as_map(outputs)
    rows, missing = [], 0
    for item in items:
        iid = str(item.get('id'))
        if iid not in predicted:
            missing += 1
        rows.append(score_item(item, predicted.get(iid, '')))

    report = _block(rows)
    report['items'] = len(items)
    report['missing_outputs'] = missing
    report['n_clean'] = sum(1 for r in rows if r['clean'])
    report['n_tell'] = sum(1 for r in rows if r['tell_removal'] is not None)
    report['empty_rate'] = _mean([r['empty'] for r in rows])
    report['length_ratio'] = _stats([r['length_ratio'] for r in rows])
    report['by_register'] = _group(rows, 'register')
    report['by_kind'] = _group(rows, 'kind')
    return report


def _read_jsonl(path):
    with open(path, encoding='utf-8') as handle:
        return [json.loads(line) for line in handle if line.strip()]


def main(argv=None):
    parser = argparse.ArgumentParser(description='Score saved unwrap generations against eval items.')
    parser.add_argument('--items', required=True, help='eval item jsonl (id, draft, reference, tells_in)')
    parser.add_argument('--outputs', required=True, help='generation jsonl (id, output)')
    parser.add_argument('--out', help='also write the JSON report here')
    args = parser.parse_args(argv)

    report = score_outputs(_read_jsonl(args.items), _read_jsonl(args.outputs))
    text = json.dumps(report, ensure_ascii=False, indent=2)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text + '\n', encoding='utf-8')
    print(text)


if __name__ == '__main__':
    main()
