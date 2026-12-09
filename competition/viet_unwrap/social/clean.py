#!/usr/bin/env python3
"""Clean social raw rows into data/social/clean.jsonl plus a per-source drop report.

Filters run in the brief's order: PII scrub, script/noise, spam and ads, toxicity, personal voice
(posts from ReINTEL and minhtoan only), length buckets, cross-source dedupe, per-source cap, the
NICS20 topic quota and the hash split. Teen code (ko, vl, k) is kept on purpose: the native-voice
filter of the news/web corpus does not apply to social text. `meta` survives as a single `label`.
Text is never printed or logged, only counted. Output goes through a temp file and os.replace, so a
rerun either replaces the previous clean file or leaves it untouched.
"""
import argparse
import hashlib
import json
import os
import random
import re
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))
import common  # noqa: E402

STAGES = ('pii', 'noise', 'ads', 'toxic', 'voice', 'length')
PII_MAX_REMOVED = 0.15  # share of characters a scrub may delete before the row is too damaged
VN_SHARE = 0.30  # Vietnamese letters over all letters
REPEAT_MAX = 6  # a run of one non-space character longer than this is spam
UPPER_MAX = 0.30  # uppercase letters over all letters
EMOJI_MAX = 0.20  # emoji over non-space characters
ADS_MARKERS = 2  # distinct ad markers that make a row an ad
HASHTAG_MAX = 5
HEADLINE_MAX = 0.15  # share of bullet or all-caps lines in a post
COMMENT_MIN, COMMENT_MAX = 8, 40
COMMENT_SENT_MAX = 2
POST_MIN, POST_MAX = 60, 300
MAX_PER_SOURCE = {'social-comment': 6000, 'social-post': 3000}
TOPIC_SOURCE = 'nics20'
TOPIC_SHARE = 0.40
TOPIC = re.compile(r'covid|corona|vaccine|dịch|chính trị|biểu tình')
NEAR_DUP = 0.80
SHINGLE = 5
CAND_CAP = 64  # near-duplicate candidates compared per bucket
PRIORITY = ('nics20', 'reintel', 'reddit', 'otofun', 'minhtoan', 'huyleit', 'anotherpolarbear',
            'victsd', 'pstorm')
VOICE_SOURCES = ('reintel', 'minhtoan')
TOXIC_WORDS = ('toxic', 'hate', 'offensive', 'abuse', 'xúc phạm', 'thù địch', 'phản cảm')
TOXIC_LABELS = {'hate_speech', 'self_harm_crisis', 'profanity_venting'}
TOX_PAIR = re.compile(r'(?:toxicity|tox)\s*[=:]\s*([01])')
FIRST_PERSON = re.compile(r'\b(mình|tôi|tui|em|anh|chị|tớ|mày|tao|cậu|bạn)\b')
NEWS_DATELINE = re.compile(r'\(dân trí\)|nguồn:', re.I)
NEWS_THEO = re.compile(r'\btheo\s+[A-ZĐ]')
BULLET_LINE = re.compile(r'^(?:[-*+•·]|\d{1,2}[.)])\s')
HASHTAG = re.compile(r'#\w+')
TOKEN = re.compile(r'[^\W_]+')
RUN4 = re.compile(r'([^\s])\1{3,}')
EMOJI = re.compile('[\U0001F000-\U0001FAFF\u2600-\u27BF\u2B00-\u2BFF\uFE0F]')

URL = re.compile(r'(?i)\b(?:https?://|www\.)\S+')
EMAIL = re.compile(r'(?i)\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+')
DOMAIN = re.compile(r'(?i)(?<![\w@])(?:[a-z0-9][a-z0-9-]*\.)+'
                    r'(?:com|net|org|vn|io|me|info|edu|gov|link|site|xyz)(?:/\S*)?')
HANDLE = re.compile(r'(?<![\w@])@[\w.]{2,}')
PHONE = re.compile(r'(?<!\d)\+?(?:84|0)(?:[\s.\-]?\d){8,9}(?!\d)')
DIGITS = re.compile(r'\d(?:[ .]?\d){7,}')
MARKER = re.compile(r'(?i)\b(?:zalo|facebook|fb|sđt|sdt|điện thoại|đt|ib|inbox|liên hệ|liên lạc)\b'
                    r'(?:[\s:.,\-]+(?:@?[\w.+-]*\d[\w.+-]*|@[\w.]+)){0,2}')
AD_PATTERNS = (
    re.compile(r'\d+\s*k\b'),
    re.compile(r'\d+\s*tr\b'),
    re.compile(r'\b(?:vnđ|vnd)\b'),
    re.compile(r'\bgiá\b'),
    re.compile(r'\binbox\b'),
    re.compile(r'\bliên hệ\b'),
    re.compile(r'\bđặt hàng\b'),
    re.compile(r'\bship\b'),
    re.compile(r'\bcod\b'),
    re.compile(r'\bsale\b'),
    re.compile(r'\bkhuyến mãi\b'),
)


def words(text):
    return len(text.split())


def tidy(text):
    """Collapse the gaps a scrub leaves behind without touching line breaks."""
    text = re.sub(r'[ \t\u00a0]{2,}', ' ', text)
    text = re.sub(r'[ \t]+([,.;:!?…)\]])', r'\1', text)
    text = re.sub(r'([(\[])[ \t]+', r'\1', text)
    text = re.sub(r'[ \t]*\n[ \t]*', '\n', text)
    text = re.sub(r'\n{3,}', '\n\n', text)
    return text.strip()


def max_run(text):
    """Longest run of one non-space character."""
    return max((m.end() - m.start() for m in re.finditer(r'([^\s])\1*', text)), default=0)


def collapse_runs(text):
    """Runs of 4 or more identical non-space characters shrink to 3."""
    return RUN4.sub(lambda m: m.group(1) * 3, text)


def scrub_pii(text):
    """Remove contacts; returns the text and how many characters went away."""
    removed = 0

    def blank(match):
        nonlocal removed
        removed += len(match.group(0))
        return ' '

    for rx in (URL, EMAIL, DOMAIN, HANDLE, PHONE, DIGITS, MARKER):
        text = rx.sub(blank, text)
    return text, removed


def label_of(raw):
    meta = raw.get('meta')
    if isinstance(meta, dict):
        for key in ('label', 'Label', 'target', 'class', 'spam'):
            if meta.get(key) is not None:
                return str(meta[key]).strip().lower()
        return ''
    return str(meta or '').strip().lower()


def spam_label(label):
    """'spam' as a label token, but not a compound that also carries ham/non/not."""
    parts = set(TOKEN.findall(label))
    return 'spam' in parts and not ({'ham', 'non', 'not', 'no', 'không'} & parts)


def thread_of(raw):
    """Native thread id when the fetcher kept one, so a whole thread shares a split."""
    meta = raw.get('meta')
    if isinstance(meta, dict):
        for key in ('thread_id', 'thread', 'link_id', 'post_id', 'topic_id'):
            if meta.get(key):
                return str(meta[key])
    return ''


def toxic_label(label, source):
    """Explicit toxic label, a toxicity=1 column, or a bare 1 on a 0/1 moderation dataset."""
    if not label:
        return False
    label = label.lower()
    pair = TOX_PAIR.search(label)
    if pair:  # victsd: constructiveness=..;toxicity=.. -- 0 is clean, 1 is toxic
        return pair.group(1) == '1'
    if label in TOXIC_LABELS:
        return True
    parts = set(TOKEN.findall(label))
    if parts & {'toxic', 'hate', 'offensive', 'abuse'}:
        return True
    if any(phrase in label for phrase in ('xúc phạm', 'thù địch', 'phản cảm')):
        return True
    if ('moderation' in source or 'toxic' in source or 'hate' in source) and \
            label in ('1', '1.0', 'true', 'yes'):
        return True
    return False


def ad_hits(text):
    low = text.lower()
    return sum(1 for rx in AD_PATTERNS if rx.search(low)) + (1 if '₫' in low else 0)


def news_reason(text):
    low = text.lower()
    if NEWS_DATELINE.search(low):
        return 'news'
    if len(NEWS_THEO.findall(text)) + low.count('cho biết') >= 2:
        return 'news'
    return None


def caps_line(line):
    letters = [c for c in line if c.isalpha()]
    return len(letters) >= 4 and all(c.isupper() for c in letters)


def load_blocklist(path):
    """(single tokens, multi-word phrases), NFC lowercased from the file."""
    tokens, phrases = set(), []
    for line in Path(path).read_text(encoding='utf-8').splitlines():
        line = common.nfc(line).strip().lower()
        if not line or line.startswith('#'):
            continue
        parts = TOKEN.findall(line)
        if len(parts) == 1:
            tokens.add(parts[0])
        elif parts:
            phrases.append(' '.join(parts))
    return tokens, phrases


def blocked(text, blocklist):
    """Whole-token match, diacritics kept: 'đồ chó' hits 'đồ chó' and never 'chó con'."""
    tokens, phrases = blocklist
    got = TOKEN.findall(common.nfc(text).lower())
    if tokens and any(tok in tokens for tok in got):
        return True
    if phrases:
        joined = ' ' + ' '.join(got) + ' '
        return any(f' {phrase} ' in joined for phrase in phrases)
    return False


def cut_post(text, limit=POST_MAX):
    """Longest prefix ending on a paragraph or sentence boundary with at most limit words."""
    keep, total = [], 0
    for para in [p.strip() for p in text.split('\n') if p.strip()]:
        size = words(para)
        if total + size <= limit:
            keep.append(para)
            total += size
            continue
        room, used, taken = limit - total, 0, []
        for sent in common.split_sentences(para):
            sent = sent.strip()
            size = words(sent)
            if not sent or used + size > room:
                break
            taken.append(sent)
            used += size
        if taken:
            keep.append(' '.join(taken))
        return '\n'.join(keep)
    return text


def split_of(source, author='', thread='', text=''):
    """reddit-vietnam is held out; the rest of a source splits 90/5/5 by author or thread."""
    if source == 'reddit-vietnam':
        return 'test'
    key = author or thread or hashlib.sha1(common.norm(text).lower().encode('utf-8')).hexdigest()
    digest = hashlib.sha1(f'{source}|{key}'.encode('utf-8')).hexdigest()
    bucket = int(digest[:8], 16) % 100
    return 'train' if bucket < 90 else 'dev' if bucket < 95 else 'test'


def source_rank(source):
    name = (source or '').lower()
    for rank, family in enumerate(PRIORITY):
        if name == family or name.startswith(family):
            return rank
    return len(PRIORITY)


def clean_row(raw, blocklist, actions=None):
    """Filters in order; returns (row, None, None) or (None, stage, reason)."""
    source = str(raw.get('source') or '')
    kind = 'post' if str(raw.get('kind') or '').lower() == 'post' else 'comment'
    text = common.nfc(str(raw.get('text') or '')).replace('\x00', '').strip()
    if not text:
        return None, 'pii', 'empty'

    length = len(text)
    removed = 0
    for _ in range(3):  # tidy can join "0 . 9" or double spaces into a fresh contact, so re-scrub
        scrubbed, gone = scrub_pii(text)
        removed += gone
        tidied = tidy(scrubbed)
        if tidied == scrubbed:
            text = tidied
            break
        text = tidied
    if actions is not None:
        actions['pii-chars'] += removed
    if not text.strip():
        return None, 'pii', 'empty'
    if removed / length > PII_MAX_REMOVED:
        return None, 'pii', 'too-damaged'
    if any(rx.search(text) for rx in (URL, EMAIL, DOMAIN, HANDLE, PHONE, DIGITS)):
        return None, 'pii', 'digits-left'

    if not common.script_ok(text):
        return None, 'noise', 'script'
    if max_run(text) > REPEAT_MAX:
        return None, 'noise', 'repeat'
    collapsed = collapse_runs(text)
    if collapsed != text and actions is not None:
        actions['repeat-collapsed'] += 1
    text = collapsed
    letters = [c for c in text if c.isalpha()]
    if letters:
        if sum(1 for c in letters if c.lower() in common.VN_LETTERS) / len(letters) < VN_SHARE:
            return None, 'noise', 'viet-share'
        if sum(1 for c in letters if c.isupper()) / len(letters) > UPPER_MAX:
            return None, 'noise', 'uppercase'
    body = sum(1 for c in text if not c.isspace())
    if body and len(EMOJI.findall(text)) / body > EMOJI_MAX:
        return None, 'noise', 'emoji'

    label = label_of(raw)
    if spam_label(label):
        return None, 'ads', 'spam-label'
    if ad_hits(text) >= ADS_MARKERS:
        return None, 'ads', 'ad-markers'
    if len(HASHTAG.findall(text)) > HASHTAG_MAX:
        return None, 'ads', 'hashtags'

    if toxic_label(label, source):
        return None, 'toxic', 'label'
    if blocked(text, blocklist):
        return None, 'toxic', 'blocklist'

    if kind == 'post' and source.startswith(VOICE_SOURCES):
        low = text.lower()
        if not FIRST_PERSON.search(low):
            return None, 'voice', 'no-first-person'
        reason = news_reason(text)
        if reason:
            return None, 'voice', reason
        lines = [ln.strip() for ln in text.split('\n') if ln.strip()]
        if lines:
            bad = sum(1 for ln in lines if BULLET_LINE.match(ln) or caps_line(ln))
            if bad / len(lines) > HEADLINE_MAX:
                return None, 'voice', 'headlines'

    n_words = words(text)
    n_sent = max(1, len(common.split_sentences(text)))
    if kind == 'post':
        if n_words > POST_MAX:
            text = cut_post(text, POST_MAX)
            if not text:
                return None, 'length', 'post-cut-empty'
            n_words = words(text)
            n_sent = max(1, len(common.split_sentences(text)))
        if n_words >= POST_MIN:
            register = 'social-post'
        elif COMMENT_MIN <= n_words <= COMMENT_MAX and n_sent <= COMMENT_SENT_MAX:
            register = 'social-comment'
        elif n_words < COMMENT_MIN:
            return None, 'length', 'short-post'
        else:
            return None, 'length', 'post-out-of-window'
    else:
        if n_words < COMMENT_MIN:
            return None, 'length', 'short-comment'
        if n_words > COMMENT_MAX:
            return None, 'length', 'long-comment'
        if n_sent > COMMENT_SENT_MAX:
            return None, 'length', 'comment-sentences'
        register = 'social-comment'

    return {
        'id': str(raw.get('id') or ''),
        'source': source,
        'url': str(raw.get('url') or ''),
        'license': str(raw.get('license') or ''),
        'date': str(raw.get('date') or ''),
        'kind': kind,
        'text': text,
        'author': str(raw.get('author') or ''),
        'meta': {'label': label} if label else {},
        'register': register,
        'split': split_of(source, str(raw.get('author') or ''), thread_of(raw), text),
        'n_words': n_words,
        'n_sent': n_sent,
    }, None, None


def shingles(text):
    tokens = text.split()
    return frozenset(tuple(tokens[i:i + SHINGLE]) for i in range(max(1, len(tokens) - SHINGLE + 1)))


def dedupe(rows):
    """Exact then 5-word shingle Jaccard >= 0.80, best source first, so the winner is stable."""
    rows = sorted(rows, key=lambda r: (source_rank(r['source']), r['source'], r['id']))
    exact, buckets, kept = set(), defaultdict(list), []
    n_exact = n_near = 0
    for row in rows:
        key = common.norm(row['text']).lower()
        if key in exact:
            n_exact += 1
            continue
        tokens = key.split()
        shards = shingles(key)
        head = ' '.join(tokens[:8])
        size = len(tokens) // 10
        near = False
        candidates = []
        for step in (size - 1, size, size + 1):
            candidates.extend(buckets.get((head, step), ()))
        for old in candidates[:CAND_CAP]:
            union = len(shards | old)
            if union and len(shards & old) / union >= NEAR_DUP:
                near = True
                break
        if near:
            n_near += 1
            continue
        exact.add(key)
        buckets[(head, size)].append(shards)
        kept.append(row)
    return kept, n_exact, n_near


def cap_rows(rows, seed, limit):
    """Seeded per (source, register) cap so no source dominates; returns rows, table, dropped."""
    groups = defaultdict(list)
    for row in rows:
        groups[(row['source'], row['register'])].append(row)
    out, table, dropped = [], [], 0
    for key in sorted(groups):
        source, register = key
        pool = groups[key]
        cap = limit or MAX_PER_SOURCE.get(register) or len(pool)
        random.Random(f'{seed}|{source}|{register}').shuffle(pool)
        keep = pool[:cap]
        dropped += len(pool) - len(keep)
        table.append({'source': source, 'register': register, 'in': len(pool), 'kept': len(keep),
                      'cap': cap})
        out.extend(keep)
    return out, table, dropped


def topic_quota(rows, seed, source=TOPIC_SOURCE, share=TOPIC_SHARE):
    """NICS20 keeps topic variety: no more than share of its rows may carry the top topic group."""
    mine = [r for r in rows if r['source'] == source]
    if not mine:
        return rows, {'source': source, 'rows': 0, 'topic_rows': 0, 'allowed': 0, 'dropped': 0}
    hits = [r for r in mine if TOPIC.search(r['text'].lower())]
    others = len(mine) - len(hits)
    allowed = int(share / (1 - share) * others)  # hits / (hits + others) <= share
    if len(hits) <= allowed:
        return rows, {'source': source, 'rows': len(mine), 'topic_rows': len(hits),
                      'allowed': allowed, 'dropped': 0}
    random.Random(f'{seed}|topic|{source}').shuffle(hits)
    drop = {r['id'] for r in hits[allowed:]}
    return [r for r in rows if r['id'] not in drop], {
        'source': source, 'rows': len(mine), 'topic_rows': len(hits),
        'allowed': allowed, 'dropped': len(drop),
        'share_after': round(allowed / max(1, allowed + others), 3)}


def read_rows(path, stats):
    """Tolerant jsonl reader: a half-written tail from a killed fetch is counted, not fatal."""
    with Path(path).open(encoding='utf-8', errors='replace') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except ValueError:
                stats['bad_lines'] += 1
                continue
            if isinstance(row, dict):
                yield row
            else:
                stats['bad_lines'] += 1


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(path) + '.tmp')
    with tmp.open('w', encoding='utf-8') as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + '\n')
    os.replace(tmp, path)


def write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(path) + '.tmp')
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    os.replace(tmp, path)


def build(args):
    raw_dir = Path(args.raw_dir)
    if not raw_dir.is_dir():
        raise SystemExit(f'no raw directory: {raw_dir}')
    blocklist = load_blocklist(Path(args.blocklist))
    funnels = {name: {'in': 0, 'out': 0, 'drop': Counter()} for name in STAGES}
    actions = Counter()
    drops = defaultdict(Counter)
    raw_by_source = Counter()
    stats = {'bad_lines': 0}
    seen, rows, files = set(), [], []
    processed = missing_id = duplicate_id = 0

    for path in sorted(raw_dir.glob('*.jsonl')):
        files.append(path.name)
        for raw in read_rows(path, stats):
            if args.limit and processed >= args.limit:
                break
            processed += 1
            source = str(raw.get('source') or path.stem)
            raw['source'] = source
            rid = str(raw.get('id') or '')
            if not rid:
                missing_id += 1
                continue
            if rid in seen:
                duplicate_id += 1
                continue
            seen.add(rid)
            raw_by_source[source] += 1
            row, stage, reason = clean_row(raw, blocklist, actions)
            reached = STAGES[:STAGES.index(stage) + 1] if stage else STAGES
            for name in reached:
                funnels[name]['in'] += 1
            if stage:
                funnels[stage]['drop'][reason] += 1
                drops[source][f'{stage}:{reason}'] += 1
                continue
            for name in STAGES:
                funnels[name]['out'] += 1
            rows.append(row)
        if args.limit and processed >= args.limit:
            break

    unique, n_exact, n_near = dedupe(rows)
    capped, cap_table, n_capped = cap_rows(unique, args.seed, args.max_per_source)
    kept, quota = topic_quota(capped, args.seed)
    kept.sort(key=lambda r: (r['source'], r['id']))

    by_source = Counter(r['source'] for r in kept)
    by_register = Counter(r['register'] for r in kept)
    by_split = Counter(r['split'] for r in kept)
    median = {reg: round(statistics.median([r['n_words'] for r in kept
                                            if r['register'] == reg]), 1)
              for reg in sorted(by_register)}
    reddit_vn = [r for r in kept if r['source'] == 'reddit-vietnam']
    report = {
        'params': {
            'seed': args.seed, 'raw_dir': str(raw_dir), 'out': str(args.out),
            'max_per_source': args.max_per_source or dict(MAX_PER_SOURCE),
            'blocklist_terms': len(blocklist[0]) + len(blocklist[1]),
            'thresholds': {
                'pii_max_removed': PII_MAX_REMOVED, 'vn_share': VN_SHARE,
                'repeat_max': REPEAT_MAX, 'upper_max': UPPER_MAX, 'emoji_max': EMOJI_MAX,
                'ads_markers': ADS_MARKERS, 'hashtag_max': HASHTAG_MAX,
                'headline_max': HEADLINE_MAX,
                'comment_words': [COMMENT_MIN, COMMENT_MAX],
                'comment_sentences': COMMENT_SENT_MAX,
                'post_words': [POST_MIN, POST_MAX], 'topic_share': TOPIC_SHARE,
                'near_dup': NEAR_DUP, 'shingle': SHINGLE, 'candidate_cap': CAND_CAP,
            },
        },
        'inputs': {'raw_rows': processed, 'files': files, 'by_source': dict(sorted(raw_by_source.items())),
                   'missing_id': missing_id, 'duplicate_id': duplicate_id,
                   'bad_lines': stats['bad_lines']},
        'kept': len(kept),
        'actions': {'pii_chars_removed': actions['pii-chars'],
                    'rows_with_collapsed_runs': actions['repeat-collapsed']},
        'stages': [{'stage': name, 'in': funnels[name]['in'], 'out': funnels[name]['out'],
                    'drop': dict(sorted(funnels[name]['drop'].items()))} for name in STAGES],
        'drops_by_source': {source: dict(sorted(counter.items()))
                            for source, counter in sorted(drops.items())},
        'dedupe': {'in': len(rows), 'exact': n_exact, 'near': n_near, 'out': len(unique)},
        'caps': {'dropped': n_capped, 'groups': cap_table},
        'topic_quota': quota,
        'by_source': dict(sorted(by_source.items())),
        'by_register': dict(sorted(by_register.items())),
        'by_split': dict(sorted(by_split.items())),
        'word_median': median,
        'checks': {'reddit_vietnam_rows': len(reddit_vn),
                   'reddit_vietnam_all_test': all(r['split'] == 'test' for r in reddit_vn)},
    }
    write_jsonl(Path(args.out), kept)
    write_json(Path(args.report), report)

    print(f"raw {processed} kept {len(kept)} exact-dup {n_exact} near-dup {n_near} "
          f"capped {n_capped} topic-drop {quota['dropped']} bad-lines {stats['bad_lines']}")
    for stage in report['stages']:
        print(f"{stage['stage']:7} in {stage['in']:7d} out {stage['out']:7d} drop {stage['drop']}")
    print('register ' + ' '.join(f'{k} {v}' for k, v in sorted(by_register.items())))
    print('split ' + ' '.join(f'{k} {v}' for k, v in sorted(by_split.items())))
    print('sources ' + ' '.join(f'{k} {v}' for k, v in sorted(by_source.items())))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--raw-dir', default=str(HERE.parent / 'data' / 'social' / 'raw'))
    ap.add_argument('--out', default=str(HERE.parent / 'data' / 'social' / 'clean.jsonl'))
    ap.add_argument('--report', default=str(HERE.parent / 'data' / 'social' / 'clean-report.json'))
    ap.add_argument('--blocklist', default=str(HERE / 'blocklist_vi.txt'))
    ap.add_argument('--seed', type=int, default=1, help='cap, quota and dedupe order seed')
    ap.add_argument('--max-per-source', type=int, default=0,
                    help='max rows per source and register (0 = 6000 comments / 3000 posts)')
    ap.add_argument('--limit', type=int, default=0, help='stop after this many raw rows (smoke test)')
    return build(ap.parse_args(argv))


if __name__ == '__main__':
    sys.exit(main())
