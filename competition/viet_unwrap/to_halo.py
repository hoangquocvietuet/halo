#!/usr/bin/env python3
"""Package unwrap pairs into Halo SFT rows plus the metadata the dataset card fills from.

Reads data/reuse-pairs.jsonl, data/t1-pairs.jsonl, data/t2-pairs.jsonl, data/soc-pairs.jsonl,
data/keep-pairs.jsonl and data/social/clean.jsonl (missing files are skipped with a warning); writes
data/halo/train.jsonl, dev.jsonl, train-meta.jsonl and report.json. Training rows carry only `prompt`.
--localize rewrites non-keep targets to the draft plus tell/marker human edits, writes markers.json
and records the localisation stats in report.json.
"""
import argparse
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import common  # noqa: E402
import prompt  # noqa: E402

DEFAULT_GOLD = Path('/root/personal-projects/viet-tu-nhien/references/pairs.md')
INPUTS = (('reuse', 'reuse-pairs.jsonl'), ('t1', 't1-pairs.jsonl'),
          ('t2', 't2-pairs.jsonl'), ('soc', 'soc-pairs.jsonl'), ('keep', 'keep-pairs.jsonl'))
PAIR_RE = re.compile(r'`([^`]+)`\s*(?:→|->)\s*`([^`]+)`')
NGRAM = 8
JACCARD = 0.5
CHARS_PER_TOKEN = 3
MAX_TOKENS = 1000
SOCIAL_SHARE = 0.45  # social rows may not exceed this share of train
SOCIAL_KEEP_FRAC = 0.15  # social keep rows as a share of the soc pairs of the same split
META_KEYS = ('id', 'kind', 'register', 'source', 'license', 'generator')


def warn(message):
    print(f'warning: {message}', file=sys.stderr)


def char_ngrams(text, n=NGRAM):
    s = common.norm(text).lower()
    if len(s) <= n:
        return {s} if s else set()
    return {s[i:i + n] for i in range(len(s) - n + 1)}


class Overlap:
    """Exact character 8-gram Jaccard against reference texts, counted through an inverted index."""

    def __init__(self, texts):
        self.sets = [grams for grams in (char_ngrams(t) for t in texts) if grams]
        self.sizes = [len(grams) for grams in self.sets]
        self.index = {}
        for i, grams in enumerate(self.sets):
            for gram in grams:
                self.index.setdefault(gram, []).append(i)

    def hits(self, text):
        grams = char_ngrams(text)
        if not grams or not self.sets:
            return False
        counts = Counter()
        for gram in grams:
            posting = self.index.get(gram)
            if posting:
                counts.update(posting)
        n = len(grams)
        for i, shared in counts.items():
            union = n + self.sizes[i] - shared
            if union and shared / union >= JACCARD:
                return True
        return False


def parse_gold(path):
    """Before/after strings of the read-only gold pairs, written as `bad` → `good` bullets."""
    path = Path(path)
    if not path.exists():
        warn(f'missing gold pairs: {path}; overlap runs on the eval pool only')
        return []
    out = []
    for line in path.read_text(encoding='utf-8').splitlines():
        m = PAIR_RE.search(line)
        if m:
            out.append((m.group(1).strip(), m.group(2).strip()))
    return out


def load_eval_texts(path):
    """Draft and reference text of every eval-pool row; empty when the pool is not built yet."""
    path = Path(path)
    if not path.exists():
        warn(f'missing eval pool: {path}; overlap runs on the gold pairs only')
        return []
    out = []
    for row in common.load_jsonl(path):
        for text in (row.get('draft'), row.get('reference')):
            if text:
                out.append(text)
    return out


def load_inputs(data_dir, stats):
    rows = []
    for kind, name in INPUTS:
        path = data_dir / name
        if not path.exists():
            warn(f'missing input: {path} (skipped)')
            stats[kind] = {'path': str(path), 'exists': False, 'rows': 0}
            continue
        n = 0
        for row in common.load_jsonl(path):
            rows.append(row)
            n += 1
        stats[kind] = {'path': str(path), 'exists': True, 'rows': n}
    return rows


def soc_pair_ids(rows):
    """Ids of the clean rows the soc pairs already rewrote: the pair id and its `soc-` source id."""
    used = set()
    for row in rows:
        if (row.get('kind') or '') != 'soc':
            continue
        rid = str(row.get('id') or '')
        if not rid:
            continue
        used.add(rid.split('#')[0])
        used.add((rid[4:] if rid.startswith('soc-') else rid).split('#')[0])
    return used


def load_social_clean(path, stats, used, splits=('train', 'dev')):
    """Clean social rows as keep-pair candidates, minus the rows soc-pairs.jsonl already rewrote."""
    stats.update({'path': str(path), 'exists': path.exists(), 'rows': 0, 'kept': 0, 'used_rows': 0})
    if not path.exists():
        warn(f'missing input: {path} (skipped)')
        return []
    out = []
    for row in common.load_jsonl(path):
        stats['rows'] += 1
        rid = str(row.get('id') or '')
        text = (row.get('text') or '').strip()
        register = row.get('register') or ''
        if not rid or rid in used or rid.split('#')[0] in used:
            stats['used_rows'] += 1
            continue
        if register not in common.SOCIAL_REGISTERS or row.get('split') not in splits or not text:
            continue
        out.append(common.make_row(rid, text, text, kind='keep', register=register,
                                   source=row.get('source') or '', lic=row.get('license') or '',
                                   url=row.get('url') or '', author=row.get('author') or '',
                                   generator='none', split=row.get('split')))
        stats['kept'] += 1
    return out


def by_split(rows, drops):
    out = {'train': [], 'dev': []}
    for row in rows:
        if not (common.script_ok(row.get('draft') or '') and common.script_ok(row.get('target') or '')):
            drops['script_bad'] += 1
            continue
        split = row.get('split')
        if split in out:
            out[split].append(row)
        else:
            drops['split_' + str(split or 'missing')] += 1
    return out


def filter_soc_pairs(rows, min_len_ratio, require_same_facts, drops):
    """Drop train soc pairs with too short a target or drifting numbers/names."""
    if min_len_ratio <= 0 and not require_same_facts:
        return rows
    out = []
    for row in rows:
        if (row.get('kind') or '') != 'soc':
            out.append(row)
            continue
        draft = row.get('draft') or ''
        target = row.get('target') or ''
        if require_same_facts and (common.numbers(target) != common.numbers(draft)
                                   or common.names(target) != common.names(draft)):
            drops['soc_facts'] += 1
        elif min_len_ratio > 0 and (not draft or len(target) / len(draft) < min_len_ratio):
            drops['soc_len_ratio'] += 1
        else:
            out.append(row)
    return out


def clean(rows, drops, seen, overlap=None):
    """Drop empty and identical pairs (except keep), duplicates, and near-duplicates of eval material."""
    out = []
    for row in rows:
        draft = (row.get('draft') or '').strip()
        target = (row.get('target') or '').strip()
        kind = row.get('kind') or ''
        if not draft or not target:
            drops['empty'] += 1
            continue
        if kind != 'keep' and common.norm(draft) == common.norm(target):
            drops['identical'] += 1
            continue
        pair_key = (common.norm(draft), common.norm(target))
        target_key = common.norm(target)
        if pair_key in seen['pair'] or target_key in seen['target']:
            drops['duplicate'] += 1
            continue
        if overlap is not None and (overlap.hits(draft) or overlap.hits(target)):
            drops['overlap'] += 1
            continue
        seen['pair'].add(pair_key)
        seen['target'].add(target_key)
        out.append((row, draft, target))
    return out


def cap_sources(rows, share, rng, drops):
    """Drop seeded rows from any source above `share` of the survivors."""
    rows = list(rows)
    while rows and 0 < share < 1:
        counts = Counter((row.get('source') or '') for row, _, _ in rows)
        source, n = counts.most_common(1)[0]
        limit = int(share * len(rows))
        if n <= limit:
            break
        idx = [i for i, (row, _, _) in enumerate(rows) if (row.get('source') or '') == source]
        drop_at = set(rng.sample(idx, n - limit))
        rows = [item for i, item in enumerate(rows) if i not in drop_at]
        drops['source_cap'] += n - limit
    return rows


def balance(rows, keep_frac, share, rng, drops):
    """Sample keep rows to their share of the final train set, then cap one source's share."""
    keep_rows = [item for item in rows if (item[0].get('kind') or '') == 'keep']
    rest = [item for item in rows if (item[0].get('kind') or '') != 'keep']
    if keep_frac <= 0:
        drops['keep_frac'] += len(keep_rows)
        keep_rows = []
    elif keep_rows and keep_frac < 1:
        want = int(round(keep_frac * len(rest) / (1.0 - keep_frac)))
        want = max(0, min(want, len(keep_rows)))
        if want < len(keep_rows):
            drops['keep_frac'] += len(keep_rows) - want
            keep_rows = rng.sample(keep_rows, want)
    return cap_sources(rest + keep_rows, share, rng, drops)


def cap_social(rows, share, rng, drops):
    """Sample social rows (pairs and their keep rows) down until they are at most `share` of train."""
    rows = list(rows)
    idx = [i for i, (row, _, _) in enumerate(rows)
           if (row.get('kind') or '') == 'soc' or (row.get('register') or '') in common.SOCIAL_REGISTERS]
    if not idx or not 0 < share < 1:
        return rows
    want = int(share * (len(rows) - len(idx)) / (1.0 - share))
    want = max(0, min(want, len(idx)))
    if want >= len(idx):
        return rows
    drop_at = set(rng.sample(idx, len(idx) - want))
    drops['social_cap'] += len(drop_at)
    return [item for i, item in enumerate(rows) if i not in drop_at]


def social_stats(items):
    """Social pair rows and social keep rows per register, keyed in the contract's register order."""
    pairs = Counter((row.get('register') or '') for row, _, _ in items
                    if (row.get('kind') or '') == 'soc')
    keeps = Counter((row.get('register') or '') for row, _, _ in items
                    if (row.get('kind') or '') == 'keep'
                    and (row.get('register') or '') in common.SOCIAL_REGISTERS)
    return {'rows': sum(pairs.values()),
            'by_register': {reg: pairs.get(reg, 0) for reg in common.SOCIAL_REGISTERS},
            'keep_rows': sum(keeps.values()),
            'keep_by_register': {reg: keeps.get(reg, 0) for reg in common.SOCIAL_REGISTERS}}


def soc_counts(items):
    """Register counts of the soc pair rows of one split."""
    return Counter((row.get('register') or '') for row, _, _ in items
                   if (row.get('kind') or '') == 'soc')


def sample_social_keep(candidates, pair_counts, frac, rng, drops):
    """Per register, keep rows equal to `frac` of the social pairs of that register."""
    if frac <= 0 or not candidates:
        return []
    buckets = {}
    for item in candidates:
        buckets.setdefault(item[0].get('register') or '', []).append(item)
    out = []
    for register in common.SOCIAL_REGISTERS:
        pool = buckets.get(register, [])
        want = int(round(frac * pair_counts.get(register, 0)))
        want = max(0, min(want, len(pool)))
        if want < len(pool):
            drops['social_keep_frac'] += len(pool) - want
            pool = rng.sample(pool, want)
        out.extend(pool)
    return out


def est_tokens(register, draft, target):
    """Chars/3 estimate of one rendered row, prompt and completion together."""
    text = prompt.build_user(register, draft) + '\n' + target
    return max(1, round(len(text) / CHARS_PER_TOKEN))


def percentile(values, q):
    if not values:
        return 0.0
    ordered = sorted(values)
    pos = (len(ordered) - 1) * q
    lo = int(pos)
    hi = min(lo + 1, len(ordered) - 1)
    return round(ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo), 1)


def token_stats(tokens):
    if not tokens:
        return {'p50': 0.0, 'p95': 0.0, 'max': 0, 'mean': 0.0}
    return {'p50': percentile(tokens, 0.5), 'p95': percentile(tokens, 0.95),
            'max': max(tokens), 'mean': round(sum(tokens) / len(tokens), 1)}


def package(items, rows_path, meta_path):
    """Write one split and return its report block."""
    tokens = []
    counts = {key: Counter() for key in META_KEYS[1:]}
    with common.JsonlWriter(rows_path) as rows_w:
        meta_w = common.JsonlWriter(meta_path) if meta_path is not None else None
        try:
            for row, draft, target in items:
                register = row.get('register') or ''
                rows_w.write({'prompt': prompt.build_messages(register, draft, target)})
                if meta_w is not None:
                    meta_w.write({key: row.get(key) or '' for key in META_KEYS})
                for key in counts:
                    counts[key][row.get(key) or ''] += 1
                tokens.append(est_tokens(register, draft, target))
        finally:
            if meta_w is not None:
                meta_w.close()
    return {
        'rows': len(items),
        'counts': {key: dict(counter.most_common()) for key, counter in counts.items()},
        'tokens': token_stats(tokens),
        'over_%d_tokens' % MAX_TOKENS: sum(1 for n in tokens if n > MAX_TOKENS),
    }


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--data-dir', type=Path, default=HERE / 'data', help='folder with the pair jsonl files')
    ap.add_argument('--out-dir', type=Path, default=HERE / 'data' / 'halo', help='folder for the Halo rows')
    ap.add_argument('--eval-pool', type=Path, default=HERE / 'data' / 'eval-pool.jsonl')
    ap.add_argument('--gold', type=Path, default=DEFAULT_GOLD, help='read-only gold before/after pairs')
    ap.add_argument('--keep-frac', type=float, default=0.18, help='keep rows as a share of final train')
    ap.add_argument('--max-per-source-share', type=float, default=0.5, help='cap on one source')
    ap.add_argument('--social-clean', type=Path, default=None,
                    help='clean social rows for keep pairs (default: <data-dir>/social/clean.jsonl)')
    ap.add_argument('--social-keep-frac', type=float, default=SOCIAL_KEEP_FRAC,
                    help='social keep rows as a share of the soc pairs of the same split')
    ap.add_argument('--soc-min-len-ratio', type=float, default=0.0,
                    help='drop train soc pairs with target/draft chars below this ratio (0 = off)')
    ap.add_argument('--soc-require-same-facts', action='store_true',
                    help='drop train soc pairs whose numbers or names differ from the draft')
    ap.add_argument('--localize', action='store_true',
                    help='localise reuse/soc/t1 targets to the draft plus tell/marker human edits')
    ap.add_argument('--marker-min-df', type=int, default=15,
                    help='marker n-gram minimum document frequency in the train drafts')
    ap.add_argument('--marker-ratio', type=float, default=4.0,
                    help='minimum draft/human document-frequency ratio of a marker n-gram')
    ap.add_argument('--marker-keep-rate-max', type=float, default=0.5,
                    help='drop markers this many times likelier in human keep rows than in drafts')
    ap.add_argument('--localize-widen', choices=('none', 'clause'), default='none',
                    help='with --localize: grow each edit to its whole clause (fewer seams, larger edits)')
    ap.add_argument('--seed', type=int, default=1)
    return ap.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    drops = Counter()
    input_stats = {}
    rows = load_inputs(args.data_dir, input_stats)
    buckets = by_split(rows, drops)
    train_rows = filter_soc_pairs(buckets['train'], args.soc_min_len_ratio,
                                  args.soc_require_same_facts, drops)

    gold = parse_gold(args.gold)
    eval_texts = load_eval_texts(args.eval_pool)
    ref_texts = [text for pair in gold for text in pair] + eval_texts
    if not gold:
        warn('gold pairs parsed to 0 before/after strings; check the pairs.md format')
    overlap = Overlap(ref_texts)

    seen = {'pair': set(), 'target': set()}
    rng = random.Random(args.seed)
    train = clean(train_rows, drops, seen, overlap)
    dev = clean(buckets['dev'], drops, seen)
    social_path = args.social_clean or (args.data_dir / 'social' / 'clean.jsonl')
    social_rows = load_social_clean(social_path, input_stats.setdefault('social-clean', {}),
                                    soc_pair_ids(rows))
    keep_train = clean([row for row in social_rows if row.get('split') == 'train'],
                       drops, seen, overlap)
    keep_dev = clean([row for row in social_rows if row.get('split') == 'dev'], drops, seen)
    markers = None
    localize_block = None
    if args.localize:
        import localize  # lazy: a v3 build never imports or runs the v4 path
        pairs = [(draft, target) for row, draft, target in train if (row.get('kind') or '') != 'keep']
        keep_texts = [draft for row, draft, _ in train if (row.get('kind') or '') == 'keep']
        markers = localize.mine_markers(pairs, keep_texts, min_df=args.marker_min_df,
                                        ratio=args.marker_ratio,
                                        keep_rate_max=args.marker_keep_rate_max)
        train, train_records = localize.localize_items(train, markers, 'train', drops,
                                                       widen=args.localize_widen)
        dev, dev_records = localize.localize_items(dev, markers, 'dev', drops,
                                                   widen=args.localize_widen)
        localize_block = localize.summary(
            train_records + dev_records, markers, drops,
            params={'min_df': args.marker_min_df, 'ratio': args.marker_ratio,
                    'keep_rate_max': args.marker_keep_rate_max, 'widen': args.localize_widen,
                    'length': list(localize.LENGTH_BOUNDS)})
    train = balance(train, args.keep_frac, args.max_per_source_share, rng, drops)
    train += sample_social_keep(keep_train, soc_counts(train), args.social_keep_frac, rng, drops)
    dev += sample_social_keep(keep_dev, soc_counts(dev), args.social_keep_frac, rng, drops)
    train = cap_social(train, SOCIAL_SHARE, rng, drops)
    rng.shuffle(train)
    rng.shuffle(dev)

    if not train:
        sys.exit('no train rows left after filtering; check the inputs in ' + str(args.data_dir))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    if markers is not None:
        (args.out_dir / 'markers.json').write_text(
            json.dumps({gram: markers[gram] for gram in sorted(markers)},
                       ensure_ascii=False, indent=0) + '\n', encoding='utf-8')
    report = {
        'tool': 'to_halo.py',
        'seed': args.seed,
        'keep_frac': args.keep_frac,
        'max_per_source_share': args.max_per_source_share,
        'social': {'train': social_stats(train), 'dev': social_stats(dev),
                   'share_cap': SOCIAL_SHARE, 'keep_frac': args.social_keep_frac,
                   'soc_min_len_ratio': args.soc_min_len_ratio,
                   'soc_require_same_facts': args.soc_require_same_facts},
        'inputs': input_stats,
        'gold_pairs': len(gold),
        'eval_pool_texts': len(eval_texts),
        'train': package(train, args.out_dir / 'train.jsonl', args.out_dir / 'train-meta.jsonl'),
        'dev': package(dev, args.out_dir / 'dev.jsonl', None),
        'drops': dict(sorted(drops.items())),
        'overlap_drops': drops['overlap'],
    }
    if localize_block is not None:
        report['localize'] = localize_block
    (args.out_dir / 'report.json').write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(f'train {report["train"]["rows"]} rows, dev {report["dev"]["rows"]} rows -> {args.out_dir}')
    if localize_block is not None:
        kept = localize_block['rows_kept']
        print(f'localize: widen {args.localize_widen}, markers {localize_block["markers"]}, '
              f'kept train {kept.get("train", 0)} dev {kept.get("dev", 0)}, drops ' +
              ' '.join(f'{key[4:]} {n}' for key, n in localize_block['dropped'].items()))
        for split in ('train', 'dev'):
            rates = localize_block['mean_edit'].get(split)
            if rates:
                print(f'localize: {split} mean edit localised {rates["localized"]:.3f} '
                      f'vs human {rates["human"]:.3f}')
    if args.soc_min_len_ratio > 0 or args.soc_require_same_facts:
        print(f'soc filters: len_ratio {drops["soc_len_ratio"]} facts {drops["soc_facts"]}')
    over = report['train']['over_%d_tokens' % MAX_TOKENS]
    if over:
        warn(f'{over} train rows are over {MAX_TOKENS} estimated tokens (recipe max_length 2048)')
    return 0


if __name__ == '__main__':
    sys.exit(main())
