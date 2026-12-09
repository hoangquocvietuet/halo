#!/usr/bin/env python3
"""Build the held-out eval pool from test-split pairs, keep rows, and the gold pairs in pairs.md.

Rows follow the eval item contract: id, kind, register, draft, reference, tells_in. Composition keeps
gold at or below 35% and clean items near 20%, then adds a soc quota (half posts, half comments) and a
clean social keep quota; the report records what was available and skipped.

  python3 eval/make_pool.py [--n 800] [--soc-quota 120] [--soc-keep-quota 30] [--seed 20261205]
"""
import argparse
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import common  # noqa: E402
from score import TELL_MIN, removable_tells, score_item, score_outputs  # noqa: E402

DATA = ROOT / 'data'
DEFAULT_PAIRS_MD = Path('/root/personal-projects/viet-tu-nhien/references/pairs.md')
DEFAULT_FLAGGED_MD = Path('/root/personal-projects/viet-tu-nhien/evals/user-flagged.md')
GOLD_MAX_SHARE = 0.35
CLEAN_SHARE = 0.20
SOC_QUOTA = 120  # social test items, half posts and half comments
SOC_KEEP_QUOTA = 30  # clean social test items, so clean stability covers social too
GOLD_DRAFT_MIN = 15  # shorter "before" strings are word-choice notes, not rewritable sentences
CLEAN_TEXT_MIN = 8
KIND_ORDER = {'gold': 0, 'reuse': 1, 't1': 2, 't2': 3, 'keep': 4, 'soc': 5}
SOURCE_FILES = (('reuse', 'reuse-pairs.jsonl'), ('t1', 't1-pairs.jsonl'), ('t2', 't2-pairs.jsonl'))
SOC_FILE = 'soc-pairs.jsonl'  # sampled to its own quota, never through balanced_sample


def _bump(counter, key):
    counter[key] = counter.get(key, 0) + 1


def parse_pairs(path):
    """Gold before→after pairs (sections A-F) and kept-natural sentences (Giữ nguyên), plus structure."""
    meta = {'path': str(path), 'exists': path.exists(), 'sections': []}
    if not path.exists():
        return [], [], meta
    # Sections A-F and Giữ nguyên hold scoring pairs; G (chat), Eval, Sửa quá tay and Mạch kể do not.
    meta['rule'] = 'sections A-F = before->after; Giữ nguyên = clean; other sections skipped'
    # pairs.md groups by grammar pattern, not by register; its examples are narration/review text.
    meta['register'] = 'ke'
    pairs, clean, seen = [], [], set()
    section, letter, stats = '', '', None
    for raw in path.read_text(encoding='utf-8').splitlines():
        head = re.match(r'^##\s+(.+?)\s*$', raw)
        if head:
            section = head.group(1)
            match = re.match(r'^([A-F])\.', section)
            letter = match.group(1) if match else ''
            stats = {'section': section, 'used': bool(letter or section.startswith('Giữ nguyên')),
                     'pairs': 0, 'clean': 0, 'skipped': {}}
            meta['sections'].append(stats)
            continue
        if stats is None or not (letter or section.startswith('Giữ nguyên')):
            continue
        bullet = re.match(r'^-\s+(.+)$', raw)
        if not bullet:
            continue
        body = bullet.group(1).strip()
        if body.startswith(('Title ', '**')):
            _bump(stats['skipped'], 'title-or-markup')
            continue
        if section.startswith('Giữ nguyên'):
            found = re.match(r'^`([^`]{%d,})`' % CLEAN_TEXT_MIN, body)
            if not found:
                _bump(stats['skipped'], 'no-backticked-sentence')
                continue
            text = found.group(1).strip()
            key = ' '.join(text.lower().split())
            if key in seen:
                _bump(stats['skipped'], 'duplicate')
                continue
            seen.add(key)
            clean.append({'id': 'gold-clean-%03d' % (len(clean) + 1), 'kind': 'keep', 'register': 'ke',
                          'draft': text, 'reference': text, 'tells_in': []})
            stats['clean'] += 1
            continue
        got = 0
        for match in re.finditer(r'`([^`]{2,})`\s*→\s*`([^`]{2,})`', body):
            draft, reference = match.group(1).strip(), match.group(2).strip()
            if draft == reference:
                _bump(stats['skipped'], 'identical')
                continue
            if len(draft) < GOLD_DRAFT_MIN:
                _bump(stats['skipped'], 'too-short')
                continue
            key = ' '.join(draft.lower().split())
            if key in seen:
                _bump(stats['skipped'], 'duplicate')
                continue
            seen.add(key)
            pairs.append({'id': 'gold-%s%03d' % (letter, len(pairs) + 1), 'kind': 'gold', 'register': 'ke',
                          'draft': draft, 'reference': reference,
                          'tells_in': removable_tells(draft, reference, 'ke')})
            got += 1
        if not got:
            _bump(stats['skipped'], 'no-arrow-pair')
        stats['pairs'] += got
    return pairs, clean, meta


def inspect_flagged(path):
    """user-flagged.md has rejected wording but no rewritten reference, so it cannot score a rewrite."""
    meta = {'path': str(path), 'exists': path.exists(), 'used': 0, 'columns': []}
    if not path.exists():
        meta['note'] = 'missing'
        return meta
    header = next((line for line in path.read_text(encoding='utf-8').splitlines()
                   if line.startswith('| id')), '')
    meta['columns'] = [cell.strip() for cell in header.strip('|').split('|')]
    meta['note'] = ('no before/after column pair; only rejected wording, so rows are not eval items'
                    if 'after' not in header else 'after column present but rows are prose verdicts')
    return meta


def load_pairs(path, kind):
    """Test-split rows of one pair file as eval items, or an empty list when the file is missing."""
    meta = {'path': str(path), 'exists': path.exists(), 'test_rows': 0, 'kept': 0, 'skipped': 0}
    if not path.exists():
        return [], meta
    items = []
    for row in common.load_jsonl(path):
        if row.get('split') != 'test':
            continue
        meta['test_rows'] += 1
        draft = (row.get('draft') or '').strip()
        target = (row.get('target') or '').strip()
        if not draft or not target or (kind != 'keep' and draft == target):
            meta['skipped'] += 1
            continue
        register = row.get('register') or 'ke'
        items.append({
            'id': str(row.get('id') or '%s-test-%d' % (kind, meta['test_rows'])),
            'kind': kind,
            'register': register,
            'draft': draft,
            'reference': draft if kind == 'keep' else target,
            # Stored tells/target_tells are ignored: only tells the reference actually reduces count.
            'tells_in': [] if kind == 'keep' else removable_tells(draft, target, register),
        })
        meta['kept'] += 1
    return items, meta


def load_social_clean(path, split):
    """Clean social rows of one split as eval keep items, or an empty list when the file is missing."""
    meta = {'path': str(path), 'exists': path.exists(), 'rows': 0, 'kept': 0}
    if not path.exists():
        return [], meta
    items = []
    for row in common.load_jsonl(path):
        if row.get('split') != split:
            continue
        meta['rows'] += 1
        rid = str(row.get('id') or '')
        text = (row.get('text') or '').strip()
        register = row.get('register') or ''
        if not rid or not text or register not in common.SOCIAL_REGISTERS:
            continue
        items.append({'id': 'soc-keep-' + rid, 'kind': 'keep', 'register': register,
                      'draft': text, 'reference': text, 'tells_in': []})
        meta['kept'] += 1
    return items, meta


def load_train_text(path):
    """All prompt content of an existing Halo training file, for a duplicate guard."""
    if not path.exists():
        return ''
    parts = []
    for row in common.load_jsonl(path):
        for key in ('prompt', 'messages'):
            for message in row.get(key) or []:
                if isinstance(message, dict) and message.get('content'):
                    parts.append(str(message['content']))
    return '\n'.join(parts)


def round_robin(groups, k, rng):
    """Take one row per group per round; mutates the group lists."""
    keys = sorted(groups)
    rng.shuffle(keys)
    for key in keys:
        rng.shuffle(groups[key])
    out = []
    while len(out) < k:
        moved = False
        for key in keys:
            if groups[key] and len(out) < k:
                out.append(groups[key].pop())
                moved = True
        if not moved:
            break
    return out


def balanced_sample(buckets, k, rng):
    """One row per kind per round, rotating registers inside each kind; mutates the buckets."""
    kinds = sorted(buckets)
    rng.shuffle(kinds)
    registers, cursor = {}, {}
    for kind in kinds:
        order = sorted(buckets[kind])
        rng.shuffle(order)
        for register in order:
            rng.shuffle(buckets[kind][register])
        registers[kind], cursor[kind] = order, 0
    out = []
    while len(out) < k:
        moved = False
        for kind in kinds:
            order = registers[kind]
            for _ in range(len(order)):
                register = order[cursor[kind] % len(order)]
                cursor[kind] += 1
                if buckets[kind].get(register):
                    out.append(buckets[kind][register].pop())
                    moved = True
                    break
            if len(out) >= k:
                break
        if not moved:
            break
    return out


def sample_soc(items, quota, rng):
    """Up to `quota` social items, half posts and half comments; a short side fills from the other."""
    if quota <= 0 or not items:
        return []
    buckets = {'social-post': [], 'social-comment': []}
    for item in items:
        buckets.setdefault(item['register'], []).append(item)
    for bucket in buckets.values():
        rng.shuffle(bucket)
    posts, comments = buckets['social-post'], buckets['social-comment']
    n_posts = min(len(posts), quota // 2)
    n_comments = min(len(comments), quota - n_posts)
    n_posts = min(len(posts), quota - n_comments)
    return posts[:n_posts] + comments[:n_comments]


def build_pool(gold_pairs, gold_clean, rest_items, keep_items, n, seed, train_text='',
               soc_items=(), soc_quota=0, soc_keep_items=(), soc_keep_quota=0):
    rng = random.Random(seed)
    dropped = Counter()
    seen, seen_ids = set(), set()
    train_norm = ' '.join(train_text.lower().split())

    def accept(item):
        draft = (item.get('draft') or '').strip()
        reference = (item.get('reference') or '').strip()
        key = ' '.join(draft.lower().split())
        if not draft or not reference:
            _bump(dropped, 'empty')
            return False
        if not (common.script_ok(draft) and common.script_ok(reference)):
            _bump(dropped, 'script_bad')
            return False
        if item['id'] in seen_ids or key in seen:
            _bump(dropped, 'duplicate')
            return False
        if train_norm and key in train_norm:
            _bump(dropped, 'in_training')
            return False
        seen_ids.add(item['id'])
        seen.add(key)
        return True

    gold_pairs = [item for item in gold_pairs if accept(item)]
    gold_clean = [item for item in gold_clean if accept(item)]
    keep_items = [item for item in keep_items if accept(item)]
    rest_items = [item for item in rest_items if accept(item)]

    max_gold = int(n * GOLD_MAX_SHARE)
    clean_target = int(round(n * CLEAN_SHARE))
    clean_gold = round_robin({'gold-clean': list(gold_clean)}, min(len(gold_clean), clean_target, max_gold), rng)
    groups = {}
    for item in gold_pairs:
        groups.setdefault(item['id'].split('-')[1][0], []).append(item)
    gold_sel = round_robin(groups, min(len(gold_pairs), max(0, max_gold - len(clean_gold)), n - len(clean_gold)), rng)

    keep_buckets = {'keep': {}}
    for item in keep_items:
        keep_buckets['keep'].setdefault(item['register'], []).append(item)
    keep_n = min(len(keep_items), max(0, clean_target - len(clean_gold)))
    keep_sel = balanced_sample(keep_buckets, keep_n, rng)

    buckets = {}
    for item in rest_items:
        buckets.setdefault(item['kind'], {}).setdefault(item['register'], []).append(item)
    rest_k = max(0, n - len(gold_sel) - len(clean_gold) - len(keep_sel))
    rest_sel = balanced_sample(buckets, rest_k, rng)
    soc_sel = sample_soc([item for item in soc_items if accept(item)], soc_quota, rng)
    soc_keep_sel = sample_soc([item for item in soc_keep_items if accept(item)], soc_keep_quota, rng)

    selected = gold_sel + clean_gold + keep_sel + rest_sel + soc_sel + soc_keep_sel
    selected.sort(key=lambda item: (KIND_ORDER.get(item['kind'], 9), item['register'], item['id']))
    return selected, dropped


def counts_of(items):
    return {
        'by_kind': dict(sorted(Counter(item['kind'] for item in items).items())),
        'by_register': dict(sorted(Counter(item['register'] for item in items).items())),
    }


def drop_oracle_fidelity(items):
    """Non-clean items whose reference does not keep the draft's numbers and names."""
    kept, dropped = [], Counter()
    for item in items:
        if item['draft'] == item['reference']:
            kept.append(item)
        elif (common.numbers(item['reference']) == common.numbers(item['draft'])
              and common.names(item['reference']) == common.names(item['draft'])):
            kept.append(item)
        else:
            dropped[item['kind']] += 1
    return kept, dropped


def worst_oracle(items, limit=5):
    """Failing oracle ids, worst first, with the metric that failed."""
    rank = {'fidelity': 0, 'tell_removal': 1, 'clean_ok': 2, 'chrf_gain': 3}
    failures = []
    for item in items:
        row = score_item(item, item['reference'])
        if row['passed']:
            continue
        if not row['fidelity']:
            metric = 'fidelity'
        elif row['clean']:
            metric = 'clean_ok'
        elif row['tell_removal'] is not None and row['tell_removal'] < TELL_MIN:
            metric = 'tell_removal'
        else:
            metric = 'chrf_gain'
        failures.append((rank[metric], row['tell_removal'] or 0.0, row['chrf_gain'], item['id'], metric))
    failures.sort()
    return [(failure[3], failure[4]) for failure in failures[:limit]]


def main(argv=None):
    parser = argparse.ArgumentParser(description='Build data/eval-pool.jsonl for the unwrap eval.')
    parser.add_argument('--n', type=int, default=800, help='target pool size')
    parser.add_argument('--seed', type=int, default=20261205)
    parser.add_argument('--pairs-md', default=str(DEFAULT_PAIRS_MD))
    parser.add_argument('--flagged-md', default=str(DEFAULT_FLAGGED_MD))
    parser.add_argument('--out', default=str(DATA / 'eval-pool.jsonl'))
    parser.add_argument('--report', default=str(DATA / 'eval-pool-report.json'))
    parser.add_argument('--train-check', default=str(DATA / 'halo' / 'train.jsonl'))
    parser.add_argument('--soc-quota', type=int, default=SOC_QUOTA,
                        help='social test items in the pool, half posts and half comments')
    parser.add_argument('--social-clean', default=None,
                        help='clean social rows (default: data/social/clean.jsonl)')
    parser.add_argument('--soc-keep-quota', type=int, default=SOC_KEEP_QUOTA,
                        help='clean social test items, half posts and half comments')
    args = parser.parse_args(argv)

    gold_pairs, gold_clean, pairs_meta = parse_pairs(Path(args.pairs_md))
    if not pairs_meta['exists']:
        print('warning: %s missing; pool has no gold pairs' % args.pairs_md, file=sys.stderr)
    elif not gold_pairs:
        print('warning: no gold before->after pairs parsed from %s; see the report structure'
              % args.pairs_md, file=sys.stderr)
    for section in pairs_meta['sections']:
        if section['used'] and not section['pairs'] and not section['clean']:
            print('warning: nothing parsed from %r; see the report structure'
                  % section['section'], file=sys.stderr)
    rest_items, sources = [], {}
    for kind, name in SOURCE_FILES:
        items, meta = load_pairs(DATA / name, kind)
        sources[kind] = meta
        rest_items.extend(items)
        if not meta['exists']:
            print('warning: %s missing; skipping %s test rows' % (meta['path'], kind), file=sys.stderr)
        elif not meta['kept']:
            print('warning: %s has no usable test rows' % meta['path'], file=sys.stderr)
    keep_items, keep_meta = load_pairs(DATA / 'keep-pairs.jsonl', 'keep')
    sources['keep'] = keep_meta
    if not keep_meta['exists']:
        print('warning: %s missing; clean quota will be short' % keep_meta['path'], file=sys.stderr)
    soc_items, soc_meta = load_pairs(DATA / SOC_FILE, 'soc')
    sources['soc'] = soc_meta
    if not soc_meta['exists']:
        print('warning: %s missing; skipping soc test rows' % soc_meta['path'], file=sys.stderr)
    elif not soc_meta['kept']:
        print('warning: %s has no usable test rows' % soc_meta['path'], file=sys.stderr)
    social_path = Path(args.social_clean) if args.social_clean else DATA / 'social' / 'clean.jsonl'
    soc_keep_items, soc_keep_meta = load_social_clean(social_path, 'test')
    sources['social-clean'] = soc_keep_meta
    if not soc_keep_meta['exists']:
        print('warning: %s missing; skipping social clean items' % soc_keep_meta['path'], file=sys.stderr)

    rest_items, rest_dropped = drop_oracle_fidelity(rest_items)
    soc_items, soc_dropped = drop_oracle_fidelity(soc_items)
    gold_pairs, gold_dropped = drop_oracle_fidelity(gold_pairs)
    keep_items, keep_dropped = drop_oracle_fidelity(keep_items)
    dropped_fidelity = rest_dropped + soc_dropped + gold_dropped + keep_dropped

    train_path = Path(args.train_check)
    train_text = load_train_text(train_path)
    selected, dropped = build_pool(gold_pairs, gold_clean, rest_items, keep_items, args.n, args.seed,
                                   train_text, soc_items, args.soc_quota, soc_keep_items,
                                   args.soc_keep_quota)

    n = len(selected)
    clean = sum(1 for item in selected if item['draft'] == item['reference'])
    gold = sum(1 for item in selected if item['kind'] == 'gold' or item['id'].startswith('gold-clean-'))
    soc = sum(1 for item in selected if item['kind'] == 'soc')
    soc_keep = sum(1 for item in selected if item['kind'] == 'keep'
                   and item['register'] in common.SOCIAL_REGISTERS)
    base = max(1, n - soc)  # shares are counted without the soc quota, so --n keeps its meaning
    tells = Counter(tell for item in selected for tell in item['tells_in'])
    oracle = score_outputs(selected, [{'id': item['id'], 'output': item['reference']} for item in selected])
    identity = score_outputs(selected, [{'id': item['id'], 'output': item['draft']} for item in selected])
    counts = counts_of(selected)
    counts.update({
        'total': n,
        'clean': clean,
        'gold': gold,
        'soc': soc,
        'soc_quota': args.soc_quota,
        'soc_keep': soc_keep,
        'soc_keep_quota': args.soc_keep_quota,
        'gold_share': round(gold / base, 4),
        'clean_share': round(clean / base, 4),
    })
    report = {
        'pool': str(args.out),
        'seed': args.seed,
        'n_requested': args.n,
        'n': n,
        'shortfall': max(0, args.n - n),
        'oracle_pass_rate': oracle['pass_rate'],
        'identity_pass_rate': identity['pass_rate'],
        'dropped_oracle_fidelity': dict(sorted(dropped_fidelity.items())),
        'counts': counts,
        'sources': sources,
        'pairs_md': pairs_meta,
        'user_flagged_md': inspect_flagged(Path(args.flagged_md)),
        'train_check': {'path': str(train_path), 'exists': train_path.exists()},
        'skipped': dict(sorted(dropped.items())),
        'tells_covered': dict(sorted(tells.items())),
        'tells_total': sum(tells.values()),
    }

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, 'w', encoding='utf-8') as handle:
        for item in selected:
            handle.write(json.dumps(item, ensure_ascii=False) + '\n')
    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report).write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print('wrote %s: %d items (gold %d, clean %d, soc %d, soc-keep %d) and %s'
          % (args.out, n, gold, clean, soc, soc_keep, args.report))
    print('oracle_pass_rate %.4f (target >= 0.95) identity_pass_rate %.4f (clean share %.4f)'
          % (oracle['pass_rate'] or 0.0, identity['pass_rate'] or 0.0, counts['clean_share']))
    if oracle['pass_rate'] is not None and oracle['pass_rate'] < 0.95:
        for item_id, metric in worst_oracle(selected):
            print('worst: %s %s' % (item_id, metric))
    return 0


if __name__ == '__main__':
    sys.exit(main())
