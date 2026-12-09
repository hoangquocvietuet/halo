#!/usr/bin/env python3
"""Naturalness scorer for real-LLM Vietnamese rewrites: gate x detector, patterns, noise.

Calibrate the semantic gate once (writes research/natural/scorer.json; tau is the 5th percentile of
cos(draft, human_text) over polish rows of the deval split). Refuses to overwrite without --force:

  python3 research/natural/score_natural.py --calibrate [--force]

Score a gens file (jsonl of {id, output}); ids missing from gens are scored as identity outputs:

  python3 research/natural/score_natural.py --items research/natural/dev.jsonl --gens research/natural/gens-v3b.jsonl --name v3b --base research/natural/gens-identity.jsonl --out research/natural/reports/v3b.json

Print only one ledger row instead of the table:

  python3 research/natural/score_natural.py --items research/natural/dev.jsonl --gens research/natural/gens-v3b.jsonl --name v3b --ledger-row
"""
import argparse
import json
import math
import re
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
NAT = ROOT / 'research' / 'natural'
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(NAT))
import common  # noqa: E402

DEFAULT_DEVAL = 'research/natural/models/deval-seed0'
DEFAULT_DSEL = 'research/natural/models/dsel.joblib'
DEFAULT_PATTERNS = 'research/natural/patterns.json'
BGE_MODEL = 'BAAI/bge-m3'
BOOT_N = 1000
BOOT_SEED = 0
# Lowercase NFC syllables, digits and punctuation as separate tokens, matching the pattern miner.
TOKEN_RE = re.compile(r'[^\W\d_]+|\d+|[^\w\s]', re.UNICODE)
DOT_INSIDE = re.compile(r'(?<=[^\W\d_])\.(?=[^\W\d_])')
COLS = ('N', 'gate_fail', 'h_deval', 'h_dsel', 'bino', 'pattern_rate',
        'length_ratio', 'edit_ratio', 'identical')
PER_KEYS = ('id', 'register', 'task', 'generator', 'numbers_ok', 'names_ok', 'cos', 'cos_ok',
            'g', 'h_deval', 'h_dsel', 'bino', 'pattern_rate', 'length_ratio', 'edit_ratio',
            'identical')


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--calibrate', action='store_true',
                    help='freeze tau into scorer.json from deval polish pairs')
    ap.add_argument('--force', action='store_true',
                    help='overwrite an existing scorer.json on --calibrate')
    ap.add_argument('--items', type=Path,
                    help='items jsonl (default: dev.jsonl, deval.jsonl for --calibrate)')
    ap.add_argument('--gens', type=Path, help='generations jsonl {id, output}')
    ap.add_argument('--name', help='run label for the report and ledger row')
    ap.add_argument('--base', type=Path, help='baseline gens for the paired bootstrap')
    ap.add_argument('--deval-dir', type=Path, help='override the deval model dir in scorer.json')
    ap.add_argument('--deval-seed1-dir', type=Path,
                    help='second-seed deval dir for the N-spread reading')
    ap.add_argument('--out', type=Path, help='report path (scorer.json path with --calibrate)')
    ap.add_argument('--bino', action='store_true',
                    help='include Binoculars scores from their cache')
    ap.add_argument('--ledger-row', action='store_true',
                    help='print one markdown ledger row instead of the table')
    return ap.parse_args(argv)


def _now():
    return datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')


def _resolve(path):
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def load_jsonl(path):
    rows = []
    with open(path, encoding='utf-8') as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')


def _detectors():
    sys.path.insert(0, str(NAT))
    import detectors  # lazy: torch and the HF stack load only when scoring runs
    return detectors


def _draft(item):
    draft = item.get('draft')
    return draft if draft is not None else (item.get('text') or '')


def _finite(value, default=None):
    try:
        out = float(value)
    except (TypeError, ValueError):
        return default
    return out if math.isfinite(out) else default


def _mean(values):
    vals = [v for v in (_finite(x) for x in values) if v is not None]
    return sum(vals) / len(vals) if vals else None


def _share(rows, pred):
    return sum(1 for row in rows if pred(row)) / len(rows) if rows else None


def _tokens(text):
    return TOKEN_RE.findall(common.nfc(text or '').lower())


def _elsewhere_tokens(text):
    # "H.N." reads as the initials HN; keep decimals ("4.3") untouched.
    return _tokens(DOT_INSIDE.sub('', common.nfc(text or '').lower()))


def _initials(name):
    parts = name.split()
    return ''.join(p[0] for p in parts) if len(parts) >= 2 else ''


def _has_run(tokens, seq):
    n = len(seq)
    if n == 0:
        return True
    first = seq[0]
    for i, tok in enumerate(tokens):
        if tok == first and tokens[i:i + n] == seq:
            return True
    return False


def _name_ok(name, tokens, bare_tokens):
    seq = name.split()
    if _has_run(tokens, seq) or _has_run(bare_tokens, seq):
        return True
    ini = _initials(name)
    return bool(ini) and (ini in tokens or ini in bare_tokens)


def names_ok(draft, out):
    """Relaxed name fidelity: case-insensitive, and multi-syllable names may appear as initials."""
    draft_names = common.names(draft)
    out_names = common.names(out)
    out_toks, out_bare = _tokens(out), _elsewhere_tokens(out)
    if not all(_name_ok(name, out_toks, out_bare) for name in draft_names):
        return False
    draft_toks, draft_bare = _tokens(draft), _elsewhere_tokens(draft)
    return all(_name_ok(name, draft_toks, draft_bare) for name in out_names)


class PatternSet:
    """llm_ngrams from patterns.json, matched longest-first over non-overlapping output spans.

    Counting each span once keeps a bigram from double-counting a trigram that contains it.
    """

    def __init__(self, path):
        data = json.loads(Path(path).read_text(encoding='utf-8'))
        entries = set()
        for row in data.get('llm_ngrams') or []:
            toks = tuple(_tokens(str(row.get('ngram') or '')))
            if len(toks) >= 2:  # single syllables are too common to say anything
                entries.add(toks)
        self.entries = sorted(entries, key=len, reverse=True)
        self.by_first = defaultdict(list)
        for toks in self.entries:
            self.by_first[toks[0]].append(toks)

    def hits(self, text):
        toks = _tokens(text)
        hits = i = 0
        while i < len(toks):
            width = 0
            for cand in self.by_first.get(toks[i], ()):
                if tuple(toks[i:i + len(cand)]) == cand:
                    width = len(cand)
                    break
            if width:
                hits += 1
                i += width
            else:
                i += 1
        return hits


def gens_texts(items, gens):
    """Outputs aligned to items; a missing id becomes the draft (identity), extras are ignored."""
    texts, missing, item_ids = [], 0, set()
    for item in items:
        rid = str(item.get('id'))
        item_ids.add(rid)
        if rid in gens:
            texts.append(common.nfc(str(gens[rid] or '')).strip())
        else:
            texts.append(common.nfc(_draft(item)).strip())
            missing += 1
    extra = sum(1 for rid in gens if rid not in item_ids)
    return texts, missing, extra


def evaluate(items, texts, cfg, full=True):
    det = cfg['det']
    drafts = [common.nfc(_draft(item)) for item in items]
    n = len(items)
    cos = [0.0] * n
    pairs = [(i, text) for i, text in enumerate(texts) if text]
    if pairs:
        vals = det.cos_sim([t for _, t in pairs], [drafts[i] for i, _ in pairs])
        for (i, _), val in zip(pairs, vals):
            val = _finite(val)
            cos[i] = val if val is not None else 0.0
    p_eval = [float(p) for p in det.deval_p_llm(texts, model_dir=str(cfg['deval_dir']))]
    if full and cfg['dsel_path']:
        p_sel = [float(p) for p in det.dsel_p_llm(texts, model_path=str(cfg['dsel_path']))]
    else:
        p_sel = [None] * n
    bino = [None] * n
    if full and cfg['bino']:
        try:
            bino = det.bino_score(texts)
        except Exception as exc:  # cache-only metric: never fail a whole run
            print(f'bino unavailable: {exc}', file=sys.stderr)
    h1 = None
    if full and cfg['seed1_dir']:
        p1 = [float(p) for p in det.deval_p_llm(texts, model_dir=str(cfg['seed1_dir']))]
        h1 = [1.0 - p for p in p1]
    rows = []
    for i, item in enumerate(items):
        draft, out = drafts[i], texts[i]
        num_ok = common.numbers(out) == common.numbers(draft)
        nm_ok = names_ok(draft, out)
        cos_ok = cos[i] >= cfg['tau']
        g = 1 if (out and num_ok and nm_ok and cos_ok) else 0
        hits = cfg['patterns'].hits(out) if (full and cfg['patterns']) else None
        sylls = len(common.syllables_in(out))
        row = {
            'id': str(item.get('id')),
            'register': item.get('register') or '',
            'task': item.get('task') or '',
            'generator': item.get('generator') or '',
            'numbers_ok': num_ok,
            'names_ok': nm_ok,
            'cos': cos[i],
            'cos_ok': cos_ok,
            'g': g,
            'h_deval': 1.0 - p_eval[i],
            'h_dsel': None if p_sel[i] is None else 1.0 - p_sel[i],
            'bino': None if bino[i] is None else _finite(bino[i]),
            'pattern_rate': (100.0 * hits / sylls) if (hits is not None and sylls) else None,
            'length_ratio': (len(out) / len(draft)) if draft else 0.0,
            'edit_ratio': common.edit_ratio(draft, out),
            'identical': out == draft.strip(),
        }
        if h1 is not None:
            row['h_deval_seed1'] = h1[i]
        rows.append(row)
    return rows


def summarise(rows):
    n = len(rows)
    q = [row['g'] * (_finite(row['h_deval'], 0.0)) for row in rows]
    seed1 = [row['g'] * (_finite(row['h_deval_seed1'], 0.0))
             for row in rows if 'h_deval_seed1' in row]
    return {
        'n': n,
        'N': _mean(q),
        'gate_fail': _mean([1.0 - row['g'] for row in rows]),
        'numbers_fail': _share(rows, lambda row: not row['numbers_ok']),
        'names_fail': _share(rows, lambda row: not row['names_ok']),
        'cos_fail': _share(rows, lambda row: not row['cos_ok']),
        'h_deval': _mean([row['h_deval'] for row in rows]),
        'h_dsel': _mean([row['h_dsel'] for row in rows]),
        'bino': _mean([row['bino'] for row in rows]),
        'bino_cached': sum(1 for row in rows if row['bino'] is not None),
        'pattern_rate': _mean([row['pattern_rate'] for row in rows]),
        'length_ratio': _mean([row['length_ratio'] for row in rows]),
        'edit_ratio': _mean([row['edit_ratio'] for row in rows]),
        'identical': _mean([1.0 if row['identical'] else 0.0 for row in rows]),
        'N_deval_seed1': _mean(seed1) if seed1 else None,
    }


def grouped(rows, key):
    buckets = defaultdict(list)
    for row in rows:
        buckets[row[key] or '?'].append(row)
    return {name: summarise(bucket) for name, bucket in sorted(buckets.items())}


def bootstrap(q, base):
    n = len(q)
    if n == 0:
        raise SystemExit('no items to bootstrap')
    a = np.asarray(q, dtype=float)
    b = np.asarray(base, dtype=float)
    diff = a - b
    rng = np.random.default_rng(BOOT_SEED)
    idx = rng.integers(0, n, size=(BOOT_N, n))
    means = diff[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {'delta': float(diff.mean()), 'ci95': [float(lo), float(hi)],
            'wins': int((diff > 0).sum()), 'losses': int((diff < 0).sum()),
            'ties': int((diff == 0).sum())}


def _fmt(value, spec='.3f'):
    return '—' if value is None else format(value, spec)


def ledger_row(name, stats):
    return '| ' + ' | '.join([name, _fmt(stats['N']), _fmt(stats['gate_fail']),
                              _fmt(stats['h_deval']), _fmt(stats['pattern_rate'], '.2f'),
                              _fmt(stats['identical'])]) + ' |'


def print_table(report):
    rows = [('ALL', report['overall'])]
    for dim in ('register', 'task', 'generator'):
        for key, stats in report['by_' + dim].items():
            rows.append((f'{dim}:{key}', stats))
    width = max(len(label) for label, _ in rows) + 1
    print((' ' * width) + '    n' + '      N' + '  gfail' + ' h_eval' + '  h_sel'
          + '   bino' + '   patt' + '    len' + '   edit' + '  ident')
    for label, stats in rows:
        line = f'{label:<{width}}{stats["n"]:>5d}'
        line += ''.join(f'{_fmt(stats[key]):>7}' for key in COLS)
        print(line)


def _default_name(path):
    parent = path.parent.name
    return parent if path.stem.startswith('outputs') and parent else path.stem


def _slug(name):
    return re.sub(r'[^0-9A-Za-z._-]+', '-', name).strip('-') or 'run'


def _polish_rows(rows):
    out = []
    for row in rows:
        if (row.get('task') or '') != 'polish' or not row.get('human_text'):
            continue
        draft = _draft(row)
        if draft and draft != row['human_text']:  # exact copies say nothing about drift
            out.append(row)
    return out


def _calibration_rows(items_path):
    if items_path is not None:
        path = Path(items_path)
        if not path.exists():
            raise SystemExit(f'items file missing: {path}')
        return _polish_rows(load_jsonl(path)), path
    for name, split in (('deval.jsonl', None), ('llm-texts.jsonl', 'deval')):
        path = NAT / name
        if not path.exists():
            continue
        rows = load_jsonl(path)
        if split:
            rows = [row for row in rows if (row.get('split') or '') == split]
        rows = _polish_rows(rows)
        if rows:
            return rows, path
    raise SystemExit('no deval polish pairs: expected research/natural/deval.jsonl '
                     'or llm-texts.jsonl with split=deval')


def calibrate(args):
    out = args.out or (NAT / 'scorer.json')
    if out.exists() and not args.force:
        raise SystemExit(f'{out} exists; rerun with --force to recompute tau')
    rows, source = _calibration_rows(args.items)
    det = _detectors()
    vals = [float(v) for v in det.cos_sim([_draft(row) for row in rows],
                                          [row['human_text'] for row in rows])]
    vals = [v for v in vals if math.isfinite(v)]
    if not vals:
        raise SystemExit('cos_sim returned no finite values on the calibration pairs')
    tau = float(np.percentile(vals, 5))
    write_json(out, {
        'tau': tau,
        'deval_model_dir': DEFAULT_DEVAL,
        'dsel_model_path': DEFAULT_DSEL,
        'bge_model': BGE_MODEL,
        'patterns_path': DEFAULT_PATTERNS,
        'created': _now(),
    })
    print(f'tau={tau:.4f} from {len(vals)} polish pairs in {source} '
          f'(p50={np.percentile(vals, 50):.4f}, min={min(vals):.4f}); wrote {out}')


def read_gens(path):
    path = Path(path)
    if not path.is_file():
        raise SystemExit(f'gens file missing: {path}')
    outs = {}
    for row in load_jsonl(path):
        if row.get('id') is None:
            continue
        outs[str(row['id'])] = row.get('output') or ''
    return outs


def main(argv=None):
    args = parse_args(argv)
    if args.calibrate:
        calibrate(args)
        return 0
    if args.gens is None:
        raise SystemExit('--gens is required (or use --calibrate)')
    scorer_path = NAT / 'scorer.json'
    if not scorer_path.exists():
        raise SystemExit(f'{scorer_path} missing; run --calibrate first')
    scorer = json.loads(scorer_path.read_text(encoding='utf-8'))
    tau = float(scorer['tau'])
    deval_dir = (_resolve(args.deval_dir) if args.deval_dir
                 else _resolve(scorer.get('deval_model_dir') or DEFAULT_DEVAL))
    if not deval_dir.exists():
        print(f'warning: deval model dir missing ({deval_dir}); only cached scores resolve',
              file=sys.stderr)
    dsel_path = _resolve(scorer.get('dsel_model_path') or DEFAULT_DSEL)
    if not dsel_path.exists():
        print(f'warning: dsel model missing ({dsel_path}); h_dsel is null', file=sys.stderr)
        dsel_path = None
    patterns_path = _resolve(scorer.get('patterns_path') or DEFAULT_PATTERNS)
    patterns = PatternSet(patterns_path) if patterns_path.exists() else None
    if patterns is None:
        print(f'warning: patterns file missing ({patterns_path}); pattern_rate is null',
              file=sys.stderr)
    seed1_dir = None
    if args.deval_seed1_dir:
        seed1_dir = _resolve(args.deval_seed1_dir)
        if not seed1_dir.exists():
            raise SystemExit(f'--deval-seed1-dir not found: {seed1_dir}')
    else:
        candidate = deval_dir.parent / 'deval-seed1'
        if candidate.exists() and candidate != deval_dir:
            seed1_dir = candidate

    items_path = args.items or (NAT / 'dev.jsonl')
    if not items_path.exists():
        raise SystemExit(f'items file missing: {items_path}')
    items = load_jsonl(items_path)
    if not items:
        raise SystemExit(f'no items in {items_path}')
    gens = read_gens(args.gens)
    texts, missing, extra = gens_texts(items, gens)
    name = args.name or _default_name(args.gens)

    det = _detectors()
    cfg = {'tau': tau, 'det': det, 'deval_dir': deval_dir, 'dsel_path': dsel_path,
           'patterns': patterns, 'bino': args.bino, 'seed1_dir': seed1_dir}
    rows = evaluate(items, texts, cfg, full=True)
    overall = summarise(rows)
    report = {
        'name': name,
        'created': _now(),
        'items': str(items_path),
        'gens': str(args.gens),
        'n': len(items),
        'missing_ids': missing,
        'extra_ids': extra,
        'scorer': {'tau': tau,
                   'deval_model_dir': str(deval_dir),
                   'dsel_model_path': str(dsel_path) if dsel_path else None,
                   'deval_seed1_dir': str(seed1_dir) if seed1_dir else None},
        'params': {'bootstrap_n': BOOT_N, 'bootstrap_seed': BOOT_SEED,
                   'bge_model': scorer.get('bge_model') or BGE_MODEL,
                   'patterns_path': str(patterns_path),
                   'patterns_ngrams': len(patterns.entries) if patterns else 0},
        'overall': overall,
        'by_register': grouped(rows, 'register'),
        'by_task': grouped(rows, 'task'),
        'by_generator': grouped(rows, 'generator'),
        'noise': {'N_deval_seed1': overall.get('N_deval_seed1'),
                  'deval_seed1_dir': str(seed1_dir) if seed1_dir else None},
        'base': None,
        'per_item': [{key: row[key] for key in PER_KEYS} for row in rows],
    }

    if args.base:
        base_gens = read_gens(args.base)
        base_texts, base_missing, base_extra = gens_texts(items, base_gens)
        base_cfg = dict(cfg, patterns=None, dsel_path=None, bino=False, seed1_dir=None)
        base_rows = evaluate(items, base_texts, base_cfg, full=False)
        q = [row['g'] * (_finite(row['h_deval'], 0.0)) for row in rows]
        base_q = [row['g'] * (_finite(row['h_deval'], 0.0)) for row in base_rows]
        report['base'] = {
            'path': str(args.base),
            'missing_ids': base_missing,
            'extra_ids': base_extra,
            'n': len(items),
            'N': summarise(base_rows)['N'],
            **bootstrap(q, base_q),
        }

    out_path = args.out or (NAT / 'reports' / (_slug(name) + '.json'))
    write_json(out_path, report)

    if args.ledger_row:
        print(ledger_row(name, overall))
        return 0
    print(f'scorer tau={tau:.3f} | items {len(items)} | missing ids as identity {missing} '
          f'| extra ids ignored {extra}')
    if patterns is not None:
        print(f'patterns llm_ngrams={len(patterns.entries)}')
    if args.bino:
        print(f'bino cached {overall["bino_cached"]}/{len(rows)}')
    print_table(report)
    if report['base']:
        base = report['base']
        lo, hi = base['ci95']
        print(f'base {base["path"]}: N={_fmt(base["N"])} delta={_fmt(base["delta"])} '
              f'CI95=[{_fmt(lo)}, {_fmt(hi)}] wins={base["wins"]} losses={base["losses"]} '
              f'ties={base["ties"]}')
    print(f'wrote {out_path}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
