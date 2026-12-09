#!/usr/bin/env python3
"""Build reuse pairs: machine-drafted Vietnamese windows against the human windows they rewrite.

Reads corpus.jsonl + machine.jsonl and posts-machine.jsonl (post-seeds-web.jsonl supplies provenance),
writes data/reuse-pairs.jsonl, data/reuse-notell.jsonl, data/keep-pairs.jsonl, data/reuse-stats.json
and audit/audit-60.md plus audit/audit-60.key.json.
"""
import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import common  # noqa: E402

DEFAULT_DATA = Path('/root/video-projects/docu-studio/skill/docu-video/viet/evals/corpus/data')
KEEP_CAP = 6000  # keep rows overall
KEEP_SCAN = 4000  # keep candidates scanned per register
KEEP_POOL = 2200  # accepted keep windows per register
KEEP_MIN_VOICE = 0.85
REUSE_MIN_VOICE = 0.75
LENGTH_RATIO = (0.6, 1.6)
EDIT_RANGE = (0.05, 0.70)
AUDIT_TOTAL = 60
AUDIT_PER_ID = 3
AUDIT_SEED = 20261205
CAP_SHARE = 0.20  # max share of reuse rows one pattern id may occupy


def syllable_set(data, cache):
    """Valid syllables counted from news and web prose, cached so later runs skip the scan."""
    if cache.exists():
        try:
            return common.use_syllables(json.loads(cache.read_text(encoding='utf-8')))
        except ValueError:
            pass
    counts = Counter()
    for row in common.load_jsonl(data / 'corpus.jsonl'):
        if row.get('source') in ('news', 'web'):
            counts.update(common.syllables_in(row.get('text') or ''))
    words = sorted(word for word, n in counts.items() if n >= common.MIN_SYLLABLE_COUNT)
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(words, ensure_ascii=False) + '\n', encoding='utf-8')
    return common.use_syllables(words)


def cap_tells(rows, rng, share=CAP_SHARE):
    """Drop rows until no pattern id sits in more than share of the survivors."""
    cap = max(1, int(len(rows) * share))
    index = defaultdict(set)
    for i, row in enumerate(rows):
        for pid in row['tells']:
            index[pid].add(i)
    alive = set(range(len(rows)))
    counts = Counter({pid: len(idx) for pid, idx in index.items()})
    for pid in sorted(counts, key=lambda p: (-counts[p], p)):
        while counts[pid] > cap:
            pool = index[pid] & alive
            if not pool:
                break
            multi = [i for i in pool if len(rows[i]['tells']) > 1]
            victim = rng.choice(sorted(multi or pool))  # keep single-pattern examples
            alive.discard(victim)
            for pid2 in rows[victim]['tells']:
                counts[pid2] -= 1
    return [rows[i] for i in sorted(alive)], len(rows) - len(alive)


def build(args):
    data = Path(args.data_dir)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if not (data / 'corpus.jsonl').exists():
        raise SystemExit(f'no corpus.jsonl under {data}')
    words = syllable_set(data, out / 'syllables.json')

    screen = {r['id']: r['own_voice'] for r in common.load_jsonl(data / 'screen.jsonl')}
    machine = {r['id']: (r.get('model') or '', r.get('machine') or '')
               for r in common.load_jsonl(data / 'machine.jsonl')}
    stats = {'inputs': {'corpus_rows': 0, 'corpus_with_machine': 0, 'post_rows': 0, 'syllables': len(words),
                        'screen': len(screen), 'machine': len(machine)},
             'windows': 0, 'kept': 0, 'notell': 0, 'license_missing': 0,
             'by_source': Counter(), 'by_register': Counter(), 'by_generator': Counter(),
             'notell_by_source': Counter(), 'notell_by_register': Counter(),
             'notell_by_generator': Counter(), 'reuse_splits': Counter(), 'keep_splits': Counter(),
             'stages_by_source': {}, 'stages_by_register': {}}
    funnels = {name: {'in': 0, 'out': 0, 'drop': Counter()} for name in common.STAGE_ORDERS}
    keep_pool = defaultdict(list)
    keep_scanned = Counter()
    rng = random.Random(7)

    def add_keep(rid, text, source, author, title, url, lic, register, own):
        if not text or len(keep_pool[register]) >= KEEP_POOL:
            return
        chunks = common.sentence_windows(common.split_sentences(text))[:12]
        for k, chunk in enumerate(chunks):
            if keep_scanned[register] >= KEEP_SCAN or len(keep_pool[register]) >= KEEP_POOL:
                return
            keep_scanned[register] += 1
            if not 1 <= len(common.split_sentences(chunk)) <= common.MAX_WINDOW:
                continue
            if common.tells(chunk) or not common.script_ok(chunk) or not common.native_target_ok(chunk):
                continue
            keep_pool[register].append(common.make_row(
                f'{rid}#keep{k}', chunk, chunk, kind='keep', register=register, source=source, lic=lic,
                url=url, author=author, title=title, own_voice=own))

    def bump(table, stage, key, field):
        table.setdefault(stage, {}).setdefault(key, {'in': 0, 'out': 0})[field] += 1

    def judge(draft, target, rid, source, register):
        """First failing stage and the values computed on the way, in the brief's order."""
        vals = {}

        def get(key, fn):
            if key not in vals:
                vals[key] = fn()
            return vals[key]

        def voice_reason():
            own = get('own', lambda: common.own_voice_for(rid, screen))
            if own is not None and own < REUSE_MIN_VOICE:
                return 'own-voice'
            if len(get('target_tells', lambda: common.tells(target))) > len(get('tells', lambda: common.tells(draft))):
                return 'target-tells'
            return None

        checks = [
            ('chatter', lambda: common.chatter(draft)),
            ('numbers', lambda: None if common.numbers(draft) == common.numbers(target) else 'set-diff'),
            ('names', lambda: None if common.names(draft) == common.names(target) else 'set-diff'),
            ('length', lambda: None if LENGTH_RATIO[0] <= len(draft.split()) / max(1, len(target.split()))
                <= LENGTH_RATIO[1] else 'out-of-range'),
            ('native', lambda: 'script' if not (common.script_ok(draft) and common.script_ok(target))
                else (None if common.native_target_ok(target) else 'not-native')),
            ('edit', lambda: None if EDIT_RANGE[0] <= get('ratio', lambda: common.edit_ratio(draft, target))
                <= EDIT_RANGE[1] else 'out-of-range'),
            ('voice', voice_reason),
            ('has_tell', lambda: None if get('tells', lambda: common.tells(draft)) else 'no-tell'),
        ]
        for name, check in checks:
            why = check()
            stage = funnels[name]
            stage['in'] += 1
            bump(stats['stages_by_source'], name, source, 'in')
            bump(stats['stages_by_register'], name, register, 'in')
            if why:
                stage['drop'][why] += 1
                return name, vals
            stage['out'] += 1
            bump(stats['stages_by_source'], name, source, 'out')
            bump(stats['stages_by_register'], name, register, 'out')
        return None, vals

    pairs = common.JsonlWriter(out / 'reuse-pairs.jsonl')
    notell = common.JsonlWriter(out / 'reuse-notell.jsonl')
    reuse_rows = []

    def emit(base, human, draft_text, model, register, source, author, title, url, lic):
        for k, win in enumerate(common.pair_windows(human, draft_text)):
            stats['windows'] += 1
            rid = f'{base}#{k}'
            failed, vals = judge(win['draft'], win['target'], rid, source, register)
            if failed not in (None, 'has_tell'):
                continue
            row = common.make_row(rid, win['target'], win['draft'], register=register, source=source,
                                  lic=lic, url=url, author=author, title=title, generator=model,
                                  tells=vals.get('tells', ()), target_tells=vals.get('target_tells', ()),
                                  own_voice=vals.get('own'))
            if failed:
                notell.write(row)
                stats['notell_by_source'][source] += 1
                stats['notell_by_register'][register] += 1
                stats['notell_by_generator'][model] += 1
                if not row['license']:
                    stats['license_missing'] += 1
            else:
                reuse_rows.append(row)

    meta = {}
    for row in common.load_jsonl(data / 'corpus.jsonl'):
        rid, text = row['id'], row.get('text') or ''
        source, author = row.get('source', ''), row.get('author', '')
        title, url, lic = row.get('title', ''), row.get('url', ''), row.get('license', '')
        meta[rid] = (source, author, title, url, lic)
        if args.limit and stats['inputs']['corpus_rows'] >= args.limit:
            break
        stats['inputs']['corpus_rows'] += 1
        own = screen.get(rid)
        register = common.register_for(source, url, text)
        if own is None or own >= KEEP_MIN_VOICE:
            add_keep(rid, text, source, author, title, url, lic, register, own)
        hit = machine.get(rid)
        if not hit:
            continue
        stats['inputs']['corpus_with_machine'] += 1
        emit(rid, text, hit[1], hit[0], register, source, author, title, url, lic)

    post_meta = {}
    for row in common.load_jsonl(data / 'post-seeds-web.jsonl'):
        rid, text = row['id'], row.get('text') or ''
        pm = {'source': row.get('source', 'web'), 'group': row.get('group', ''),
              'author': row.get('author', ''), 'title': row.get('title', ''),
              'url': row.get('url', ''), 'license': row.get('license', '')}
        post_meta[rid] = pm
        own = screen.get(rid)
        if args.limit or not text or (own is not None and own < KEEP_MIN_VOICE):
            continue
        add_keep(rid, text, pm['source'], pm['author'], pm['title'], pm['url'], pm['license'],
                 common.register_for(pm['source'], pm['url'], text, pm['group']), own)

    for row in common.load_jsonl(data / 'posts-machine.jsonl'):
        if args.limit and stats['inputs']['post_rows'] >= args.limit:
            break
        stats['inputs']['post_rows'] += 1
        human, draft, rid = row.get('text') or '', row.get('machine') or '', row['id']
        if not human or not draft:
            continue
        group = row.get('group', '')
        if rid in post_meta:
            pm = post_meta[rid]
            source, author, title, url, lic = pm['source'], pm['author'], pm['title'], pm['url'], pm['license']
            group = pm['group'] or group
        else:
            found = meta.get(rid.split('+')[0])
            source, author, title, url, lic = found if found else (row.get('source', ''), '', '', '', '')
            run = common.RUN_ID.match(rid)
            if not lic and run:  # a run can straddle licences, so take the first member that has one
                for step in range(1, int(run.group(3))):
                    nxt = meta.get(f'{run.group(1)}-{int(run.group(2)) + step:06d}')
                    if nxt and nxt[4]:
                        lic = nxt[4]
                        break
        register = common.register_for(source, url, human, group)
        emit(rid, human, draft, row.get('model', ''), register, source, author, title, url, lic)

    kept_rows, capped = cap_tells(reuse_rows, random.Random(args.audit_seed))
    funnels['cap'] = {'in': len(reuse_rows), 'out': len(kept_rows), 'drop': Counter({'over-share': capped})}
    for row in kept_rows:
        pairs.write(row)
        stats['by_source'][row['source']] += 1
        stats['by_register'][row['register']] += 1
        stats['by_generator'][row['generator']] += 1
        stats['reuse_splits'][row['split']] += 1
        if not row['license']:
            stats['license_missing'] += 1
    pairs.close()
    notell.close()

    for reg in keep_pool:
        rng.shuffle(keep_pool[reg])
    queues = {reg: list(keep_pool.get(reg, ())) for reg in common.REGISTERS}
    idx = {reg: 0 for reg in common.REGISTERS}
    keep_rows = []
    while len(keep_rows) < KEEP_CAP and any(idx[reg] < len(queues[reg]) for reg in common.REGISTERS):
        for reg in common.REGISTERS:
            if idx[reg] < len(queues[reg]):
                keep_rows.append(queues[reg][idx[reg]])
                idx[reg] += 1
                if len(keep_rows) >= KEEP_CAP:
                    break
    with common.JsonlWriter(out / 'keep-pairs.jsonl') as writer:
        for row in keep_rows:
            writer.write(row)
            stats['keep_splits'][row['split']] += 1
            if not row['license']:
                stats['license_missing'] += 1

    audit = write_audit(out / 'reuse-pairs.jsonl', out.parent / 'audit', seed=args.audit_seed)

    for name in common.STAGE_ORDERS:
        stats['stages_by_source'].setdefault(name, {})
        stats['stages_by_register'].setdefault(name, {})
    stats['stages'] = [{'stage': name, 'in': funnels[name]['in'], 'out': funnels[name]['out'],
                        'drop': dict(funnels[name]['drop'])} for name in common.STAGE_ORDERS]
    stats['kept'], stats['notell'] = pairs.n, notell.n
    for key in ('by_source', 'by_register', 'by_generator', 'notell_by_source', 'notell_by_register',
                'notell_by_generator', 'reuse_splits', 'keep_splits'):
        stats[key] = dict(stats[key])
    stats['keep'] = {'rows': len(keep_rows), 'by_register': dict(Counter(r['register'] for r in keep_rows)),
                     'by_source': dict(Counter(r['source'] for r in keep_rows)),
                     'scanned': dict(keep_scanned)}
    stats['audit'] = audit
    (out / 'reuse-stats.json').write_text(json.dumps(stats, ensure_ascii=False, indent=2) + '\n',
                                          encoding='utf-8')
    for stage in stats['stages']:
        print(f"{stage['stage']:9} in {stage['in']:6d} out {stage['out']:6d} drop {stage['drop']}")
    print(f"kept {pairs.n} notell {notell.n} keep {len(keep_rows)} audit {audit['items']}")
    return 0


def write_audit(path, out_dir, seed=AUDIT_SEED, total=AUDIT_TOTAL, per_id=AUDIT_PER_ID):
    """A blind A/B sheet: 60 pairs spread over registers, no pattern id used more than per_id times."""
    per_reg = {}
    for row in common.load_jsonl(path):
        bucket = per_reg.setdefault(row.get('register') or 'unknown', [])
        if len(bucket) < 600:
            bucket.append(row)
    regs = sorted(per_reg)
    rng = random.Random(seed)
    picked, used = [], Counter()
    quota = max(1, total // max(1, len(regs)))
    for reg in regs:
        cands = list(per_reg[reg])
        rng.shuffle(cands)
        n = 0
        for row in cands:
            if n >= quota or len(picked) >= total:
                break
            if any(used[t] >= per_id for t in row.get('tells', [])):
                continue
            picked.append(row)
            used.update(row.get('tells', []))
            n += 1
    if len(picked) < total:
        rest = [r for reg in regs for r in per_reg[reg]]
        rng.shuffle(rest)
        seen = {r['id'] for r in picked}
        for row in rest:
            if len(picked) >= total:
                break
            if row['id'] in seen or any(used[t] >= per_id for t in row.get('tells', [])):
                continue
            picked.append(row)
            seen.add(row['id'])
            used.update(row.get('tells', []))
    picked = picked[:total]
    rng.shuffle(picked)

    out_dir.mkdir(parents=True, exist_ok=True)
    lines = ['# Audit: máy viết hay người viết', '',
             'Cho mỗi mục: bản nào nghe giống người viết hơn (A/B/Bằng nhau)? '
             'Hai bản có cùng thông tin không (Có/Không)?', '']
    key = {}
    for n, row in enumerate(picked, 1):
        human_first = rng.random() < 0.5
        a, b = (row['target'], row['draft']) if human_first else (row['draft'], row['target'])
        lines += [f'## Mục {n}.', f'A: {a}', f'B: {b}', '']
        key[str(n)] = {'id': row['id'], 'human': 'A' if human_first else 'B',
                       'tells': row.get('tells', []), 'register': row.get('register', ''),
                       'source': row.get('source', ''), 'n_sent': row.get('n_sent', 0)}
    (out_dir / 'audit-60.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    (out_dir / 'audit-60.key.json').write_text(
        json.dumps({'seed': seed, 'items': key}, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
    return {'items': len(picked), 'seed': seed,
            'by_register': dict(Counter(r.get('register', '') for r in picked)),
            'by_tell': dict(Counter(t for r in picked for t in r.get('tells', [])))}


def selftest():
    checks = []

    def check(name, got, want):
        checks.append((name, got == want, got, want))

    s = common.split_sentences
    check('split-basic', len(s('Anh ấy là bác sĩ. Chị ấy là giáo viên.')), 2)
    check('split-abbrev', len(s('Trụ sở ở TP. Đà Nẵng. Trời mưa to.')), 2)
    check('split-thousand', len(s('Giá 1.000 đồng. Rẻ quá.')), 2)
    check('split-titles', len(s('Anh PGS. TS. Nguyễn Văn A nói. Mọi người nghe.')), 2)
    check('split-quote', len(s('"Đi thôi!" cô ấy nói. Rồi họ đi.')), 2)
    check('split-no-final', len(s('Hôm nay trời đẹp')), 1)
    check('numbers-equal', common.numbers('Giá 1.000 đồng, tăng 2%') == common.numbers('Giá 1000 đồng, tăng 2'), True)
    check('numbers-comma', common.numbers('1,5 triệu') == common.numbers('1.5 triệu'), True)
    check('numbers-diff', common.numbers('Năm 1945') != common.numbers('Năm 1975'), True)
    check('names-equal', common.names('Theo ông Nguyễn Văn A, trời mưa.') == common.names('Ông Nguyễn Văn A nói trời mưa.'), True)
    check('names-diff', common.names('Nguyễn Văn A nói') != common.names('Nguyễn Văn B nói'), True)
    check('edit-ratio', (common.edit_ratio('abc', 'abc'), common.edit_ratio('abc', 'xyz')), (0.0, 1.0))
    check('dice', (common.sim('abc', 'abc'), common.sim('abc', 'xyz')), (1.0, 0.0))
    check('chatter', common.chatter('Đây là đoạn văn đã viết lại: trời đẹp.'), 'preamble')
    win = common.pair_windows('Trời hôm nay đẹp. Chúng tôi đi chơi.',
                              'Hôm nay trời rất đẹp. Chúng tôi cùng đi chơi.')
    check('align-window', (1 <= len(win) <= 2, sum(w['n_sent'] for w in win),
                           ' '.join(w['target'] for w in win)),
          (True, 2, 'Trời hôm nay đẹp. Chúng tôi đi chơi.'))
    skew = common.pair_windows('Trời hôm nay đẹp.',
                               'Máy chủ khởi động lại. Hợp đồng đã ký xong. Giá cổ phiếu giảm mạnh. '
                               'Tàu rời bến sớm. Bóng đèn trong kho hỏng.')
    check('skew-1-5', len(skew), 0)
    skew = common.pair_windows('Máy chủ khởi động lại. Hợp đồng đã ký xong. Giá cổ phiếu giảm mạnh. '
                               'Tàu rời bến sớm. Bóng đèn trong kho hỏng.', 'Trời hôm nay đẹp.')
    check('skew-5-1', len(skew), 0)
    tail = common.pair_windows('Trời hôm nay đẹp. Chúng tôi đi chơi.',
                               'Hôm nay trời rất đẹp. Chúng tôi cùng đi chơi. Dù sao thì cũng vui.')
    check('skip-tail', (1 <= len(tail) <= 2, sum(w['n_sent'] for w in tail),
                        any('Dù sao' in w['draft'] for w in tail)), (True, 2, False))
    many = ' '.join(f'Câu số {i} đây.' for i in range(1, 201))
    spread = common.pair_windows(many, many, rng=random.Random(1))
    sizes = Counter(w['n_sent'] for w in spread)
    check('window-spread', (len(sizes) >= 3, min(sizes) >= 1, max(sizes) <= 4,
                            sum(n * c for n, c in sizes.items())), (True, True, True, 200))
    check('window-share', max(sizes.values()) / len(spread) < 0.5, True)
    check('native-hyphen', common.native_target_ok(
        'Hoàng-đệ chàng ôi! thiếp củng cầu xin cho chàng ra khỏi vòng binh trận giặc'), False)
    check('native-hyphen-2', common.native_target_ok('Năm Giáp-dần, Hoài-Đức'), False)
    check('native-clean', common.native_target_ok('Trời hôm nay đẹp, chúng tôi đi chơi.'), True)
    check('native-latin', common.native_target_ok('Anh ấy học ở Newcastle từ năm 2019.'), True)
    check('script-bad', (common.script_ok('bắt người ta出示 giấy tờ'), common.script_ok('Thư\ufffd')),
          (False, False))
    check('script-clean', common.script_ok('Giá 1.000 đồng, anh Nguyễn Văn A ở TP. Đà Nẵng.'), True)
    loaded = common.syllables()
    common.use_syllables(['trời', 'hôm', 'nay', 'đẹp'])
    check('native-syllable', common.native_target_ok('trời hôm nay đẹp củng'), False)
    check('native-syllable-ok', common.native_target_ok('trời hôm nay đẹp'), True)
    common.use_syllables(loaded)
    chunks = common.sentence_windows([f'Câu {i}.' for i in range(1, 7)])
    check('chunk', [len(s(c)) for c in chunks], [4, 2])

    failed = [c for c in checks if not c[1]]
    for name, ok, got, want in checks:
        print(('ok   ' if ok else 'FAIL ') + f'{name}: got {got!r} want {want!r}')
    print(f'{len(checks) - len(failed)}/{len(checks)} checks passed')
    return 1 if failed else 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data-dir', default=str(DEFAULT_DATA), help='corpus data directory to read')
    ap.add_argument('--out-dir', default=str(HERE / 'data'), help='where the pairs and stats go')
    ap.add_argument('--limit', type=int, default=0, help='input rows per source for a smoke run')
    ap.add_argument('--audit-seed', type=int, default=AUDIT_SEED, help='A/B order and sampling seed')
    ap.add_argument('--selftest', action='store_true', help='check split, facts and alignment on fixed strings')
    args = ap.parse_args()
    if args.selftest:
        return selftest()
    return build(args)


if __name__ == '__main__':
    sys.exit(main())
