#!/usr/bin/env python3
"""Mine LLM-voice calques by contrasting LLM drafts with human Vietnamese social text.

Drafts are the train/dev rows of --pairs. Human text is each pair target plus the
train/dev rows of --human that are not already present as a target. Candidates are
2-4 word n-grams over-represented in drafts (smoothed log-odds), optionally scored
against Vietnamese posts in a Threads database. Threads text and usernames are only
counted, never written.
"""
import argparse
import csv
import json
import math
import random
import re
import sqlite3
import sys
import unicodedata
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote

TOKEN_RE = re.compile(r'[^\W_]+')
SENT_RE = re.compile(r'[.!?\n…]+')
URL_RE = re.compile(r'(?i)\b(?:https?://|www\.)\S+')
TSV_COLS = ('rank', 'ngram', 'n', 'draft_count', 'draft_per10k', 'human_count',
            'human_per10k', 'ratio', 'n_generators', 'threads_per1k', 'human_per1k',
            'seed_flag')
EPOCH_2023_07 = 1688169600  # 2023-07-01T00:00:00Z
GAP_MAX = 6  # tokens allowed inside a seed phrase's ellipsis

STOPWORDS = frozenset("""
a à á ả ã ạ ă â
và với cùng hay hoặc nhưng mà thì là của cho để về từ tại ở
trong ngoài trên dưới trước sau giữa tới đến
có không chưa chẳng chả đã đang sẽ vừa mới từng
được bị phải nên hãy đừng
này đó kia ấy nào gì sao thế vậy đâu
rất quá lắm hơi khá cũng vẫn còn chỉ đều lại nữa rồi
một hai ba bốn năm sáu bảy tám chín mười những các mọi mỗi
nếu khi lúc vì do bằng như
tôi mình tui tớ ta chúng họ nó bạn anh em chị ông bà cô chú bác mày tao
cái chiếc con
nhé nhỉ nha nhá thôi chứ hả ạ ơi đấy
""".split())

SEED_TEXTS = (
    'đọc con số này chậm một chút',
    'chậm một chút',
    'chỗ mình ngồi im',
    'ngồi im',
    'nó là câu chuyện',
    'anh em nghĩ sao',
    'không phải ... mà là',
    'câu chuyện của',
    'điều đáng nói là',
    'thật sự mà nói',
)


def warn(message):
    print(f'warning: {message}', file=sys.stderr)


def nfc(text):
    return unicodedata.normalize('NFC', text)


def tokenize(text):
    """Lower-cased NFC syllable tokens: letters and digits, diacritics kept."""
    return TOKEN_RE.findall(nfc(text).lower())


def document(text):
    """(sentence token lists, padded token text) for one document.

    Sentences are joined with a newline so a phrase cannot match across them.
    """
    text = URL_RE.sub(' ', nfc(text))
    units = []
    for part in SENT_RE.split(text):
        toks = tokenize(part)
        if toks:
            units.append(toks)
    doc = '\n'.join(' ' + ' '.join(toks) + ' ' for toks in units)
    return units, doc


def grams_in(units):
    """All 2-4 gram strings in the units, skipping digit and all-stopword grams."""
    out = []
    for toks in units:
        digits = [any(ch.isdigit() for ch in tok) for tok in toks]
        for n in (2, 3, 4):
            for i in range(len(toks) - n + 1):
                if any(digits[i:i + n]):
                    continue
                window = toks[i:i + n]
                if all(tok in STOPWORDS for tok in window):
                    continue
                out.append(' '.join(window))
    return out


def build_seed(text):
    """A reference phrase; an ellipsis becomes a bounded wildcard gap."""
    text = nfc(text).strip()
    if '...' in text or '…' in text:
        left_text, right_text = re.split(r'\s*(?:\.\.\.|…)\s*', text, maxsplit=1)
        left, right = tokenize(left_text), tokenize(right_text)
        tokens = left + right
        gap = (len(left), len(right))
        pattern = (' ' + ' '.join(re.escape(tok) for tok in left) +
                   rf'(?: \S+){{1,{GAP_MAX}}} ' +
                   ' '.join(re.escape(tok) for tok in right) + ' ')
        regex = re.compile(pattern)
    else:
        tokens = tokenize(text)
        gap = None
        regex = None
    return {'display': text, 'tokens': tokens, 'token_text': ' '.join(tokens),
            'gap': gap, 'n': len(tokens), 'regex': regex}


SEEDS = tuple(build_seed(text) for text in SEED_TEXTS)


def seed_count(doc, seed):
    if seed['regex'] is None:
        return doc.count(' ' + seed['token_text'] + ' ')
    return sum(1 for _ in seed['regex'].finditer(doc))


def norm_key(text):
    return ' '.join(nfc(text).split())


def iter_jsonl(path):
    with Path(path).open(encoding='utf-8', errors='replace') as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if isinstance(row, dict):
                yield row


def taken_at_ok(value):
    """Threads taken_at is epoch seconds or an ISO string; accept both."""
    if value is None:
        return False
    if isinstance(value, (int, float)):
        stamp = float(value)
        if stamp > 1e12:
            stamp /= 1000.0
        return stamp >= EPOCH_2023_07
    text = str(value).strip()
    if not text:
        return False
    if text.isdigit():
        stamp = float(text)
        if stamp > 1e12:
            stamp /= 1000.0
        return stamp >= EPOCH_2023_07
    match = re.match(r'^(\d{4})-(\d{2})-(\d{2})', text)
    if match:
        return tuple(int(part) for part in match.groups()) >= (2023, 7, 1)
    try:
        stamp = datetime.fromisoformat(text.replace('Z', '+00:00'))
    except ValueError:
        return False
    if stamp.tzinfo is None:
        stamp = stamp.replace(tzinfo=timezone.utc)
    return stamp.timestamp() >= EPOCH_2023_07


def diacritic_share(text):
    """Share of letters that carry a Vietnamese diacritic or are đ."""
    text = nfc(text)
    letters = marked = 0
    for char in text:
        if not char.isalpha():
            continue
        letters += 1
        if char in ('đ', 'Đ') or len(unicodedata.normalize('NFD', char)) > 1:
            marked += 1
    return marked / letters if letters else 0.0


def merge_overlaps(cands):
    """Drop a shorter candidate when a longer one contains it with a similar count."""
    by_len = defaultdict(list)
    for entry in cands.values():
        by_len[entry['n']].append(entry)
    drop = set()
    for long in by_len.get(4, ()):
        toks = long['tokens']
        for i in range(2):
            sub = ' '.join(toks[i:i + 3])
            short = cands.get(sub)
            if short and long['draft_count'] >= 0.5 * short['draft_count']:
                drop.add(sub)
        for i in range(3):
            sub = ' '.join(toks[i:i + 2])
            short = cands.get(sub)
            if short and long['draft_count'] >= 0.5 * short['draft_count']:
                drop.add(sub)
    for long in by_len.get(3, ()):
        if long['ngram'] in drop:
            continue
        toks = long['tokens']
        for i in range(2):
            sub = ' '.join(toks[i:i + 2])
            short = cands.get(sub)
            if short and long['draft_count'] >= 0.5 * short['draft_count']:
                drop.add(sub)
    return {gram: entry for gram, entry in cands.items() if gram not in drop}


def compile_match(entry):
    if entry['gap']:
        left_n, _ = entry['gap']
        left = entry['tokens'][:left_n]
        right = entry['tokens'][left_n:]
        pattern = (' ' + ' '.join(re.escape(tok) for tok in left) +
                   rf'(?: \S+){{1,{GAP_MAX}}} ' +
                   ' '.join(re.escape(tok) for tok in right) + ' ')
        return re.compile(pattern).search
    needle = ' ' + ' '.join(entry['tokens']) + ' '
    return lambda doc: needle in doc


def threads_counts(path, entries):
    """(hits per entry, eligible post count) or None; text and authors never leave here."""
    if not path.is_file():
        warn(f'threads database not found: {path}')
        return None
    conn = None
    try:
        uri = 'file:' + quote(str(path.resolve())) + '?mode=ro'
        conn = sqlite3.connect(uri, uri=True)
        cursor = conn.execute('SELECT text, lang, taken_at FROM posts')
        hits = [0] * len(entries)
        n_posts = 0
        for text, lang, taken_at in cursor:
            if not isinstance(text, str) or not text or not taken_at_ok(taken_at):
                continue
            lang_ok = lang is None or str(lang).strip().lower() == 'vi'
            if not lang_ok and diacritic_share(text) < 0.30:
                continue
            units, doc = document(text)
            if sum(len(toks) for toks in units) < 8:
                continue
            n_posts += 1
            for i, entry in enumerate(entries):
                if entry['_match'](doc):
                    hits[i] += 1
        return hits, n_posts
    except (sqlite3.Error, OSError) as exc:
        warn(f'threads database unavailable: {exc.__class__.__name__}')
        return None
    finally:
        if conn is not None:
            conn.close()


def write_tsv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.writer(handle, delimiter='\t', lineterminator='\n')
        writer.writerow(TSV_COLS)
        for rank, entry in enumerate(rows, 1):
            threads = '' if entry['threads_per1k'] is None else f"{entry['threads_per1k']:.3f}"
            writer.writerow([
                rank, entry['ngram'], entry['n'], entry['draft_count'],
                f"{entry['draft_per10k']:.3f}", entry['human_count'],
                f"{entry['human_per10k']:.3f}", f"{entry['ratio']:.3f}",
                entry['n_generators'], threads, f"{entry['human_per1k']:.3f}",
                entry['seed_flag'],
            ])


def write_review(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        '# Rà soát cụm nghi vấn calque',
        '#',
        '# Thêm nhãn vào cuối mỗi dòng: C = calque / thói quen viết của LLM, '
        'N = tiếng Việt bình thường, ? = chưa chắc.',
        '# Ví dụ: "1. C" hoặc "1. N".',
        '#',
    ]
    for rank, entry in enumerate(rows, 1):
        threads = ('n/a' if entry['threads_per1k'] is None
                   else f"{entry['threads_per1k']:.2f} per 1k")
        lines.append(f"{rank}. {entry['ngram']}  (draft {entry['draft_count']}, "
                     f"human {entry['human_count']}, threads {threads})")
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--pairs', default='data/soc-pairs.verified.jsonl',
                    help='verified pair jsonl (draft -> human target)')
    ap.add_argument('--human', default='data/social/clean.jsonl',
                    help='human social corpus jsonl')
    ap.add_argument('--threads-db', default='/root/personal-projects/threads-category/data/threads.sqlite',
                    help='read-only Threads sqlite; skipped when missing')
    ap.add_argument('--out-tsv', default='data/social/calque-candidates.tsv')
    ap.add_argument('--review', default='data/social/calque-review.txt')
    ap.add_argument('--top', type=int, default=300, help='candidates to keep before seeds')
    ap.add_argument('--min-draft-count', type=int, default=8)
    ap.add_argument('--seed', type=int, default=1)
    args = ap.parse_args(argv)

    pairs_path = Path(args.pairs)
    human_path = Path(args.human)
    if not pairs_path.is_file():
        sys.exit(f'missing {pairs_path}')
    if not human_path.is_file():
        sys.exit(f'missing {human_path}')

    pairs = [row for row in iter_jsonl(pairs_path) if row.get('split') in ('train', 'dev')]
    if not pairs:
        sys.exit(f'no train/dev pairs in {pairs_path}')

    draft_counts = Counter()
    draft_docs = Counter()
    gen_masks = {}
    human_counts = Counter()
    draft_tokens = human_tokens = 0
    human_texts = []
    seed_draft_counts = Counter()
    seed_gens = defaultdict(set)
    seed_human_counts = Counter()
    gen_index = {}
    n_drafts = 0

    for row in pairs:
        text = row.get('draft') or ''
        if not text.strip():
            continue
        units, doc = document(text)
        if not units:
            continue
        n_drafts += 1
        draft_tokens += sum(len(toks) for toks in units)
        grams = grams_in(units)
        seen = set()
        for gram in grams:
            draft_counts[gram] += 1
            seen.add(gram)
        gen = (row.get('generator') or '').strip()
        bit = 0
        if gen:
            bit = 1 << gen_index.setdefault(gen, len(gen_index))
        for gram in seen:
            draft_docs[gram] += 1
            if bit:
                gen_masks[gram] = gen_masks.get(gram, 0) | bit
        for seed in SEEDS:
            hits = seed_count(doc, seed)
            if hits:
                display = seed['display']
                seed_draft_counts[display] += hits
                if gen:
                    seed_gens[display].add(gen)

    target_keys = set()
    targets = []
    for row in pairs:
        target = row.get('target') or ''
        key = norm_key(target)
        if not key or key in target_keys:
            continue
        target_keys.add(key)
        targets.append(target)

    def add_human(text):
        nonlocal human_tokens
        units, doc = document(text)
        if not units:
            return
        human_texts.append(doc)
        human_tokens += sum(len(toks) for toks in units)
        for gram in grams_in(units):
            human_counts[gram] += 1
        for seed in SEEDS:
            hits = seed_count(doc, seed)
            if hits:
                seed_human_counts[seed['display']] += hits

    for text in targets:
        add_human(text)
    for row in iter_jsonl(human_path):
        if row.get('split') not in ('train', 'dev'):
            continue
        text = row.get('text') or ''
        if not text.strip() or norm_key(text) in target_keys:
            continue
        add_human(text)

    if not human_texts:
        sys.exit(f'no train/dev human text in {human_path}')
    if not draft_tokens or not human_tokens:
        sys.exit('draft or human corpus is empty')

    min_count = max(1, args.min_draft_count)
    candidates = {}
    for gram, draft_count in draft_counts.items():
        if draft_count < min_count:
            continue
        tokens = gram.split(' ')
        if any(any(ch.isdigit() for ch in tok) for tok in tokens):
            continue
        if all(tok in STOPWORDS for tok in tokens):
            continue
        human_count = human_counts.get(gram, 0)
        if human_count > draft_count / 3:
            continue
        draft_per10k = 10000.0 * (draft_count + 0.5) / draft_tokens
        human_per10k = 10000.0 * (human_count + 0.5) / human_tokens
        ratio = draft_per10k / human_per10k
        if ratio < 3.0:
            continue
        if draft_docs.get(gram, 0) < 5:
            continue
        n_generators = bin(gen_masks.get(gram, 0)).count('1')
        if n_generators < 3:
            continue
        candidates[gram] = {
            'ngram': gram, 'tokens': tokens, 'n': len(tokens), 'gap': None,
            'draft_count': draft_count, 'draft_per10k': draft_per10k,
            'human_count': human_count, 'human_per10k': human_per10k,
            'ratio': ratio, 'n_generators': n_generators, 'seed_flag': 0,
        }

    n_ngrams = len(draft_counts)
    n_filtered = len(candidates)
    candidates = merge_overlaps(candidates)
    seed_entries = {}
    for seed in SEEDS:
        display = seed['display']
        if seed['gap'] is None:
            existing = candidates.get(seed['token_text'])
            if existing is not None:
                existing['seed_flag'] = 1
                continue
        draft_count = seed_draft_counts.get(display, 0)
        human_count = seed_human_counts.get(display, 0)
        draft_per10k = 10000.0 * (draft_count + 0.5) / draft_tokens
        human_per10k = 10000.0 * (human_count + 0.5) / human_tokens
        seed_entries[display] = {
            'ngram': display, 'tokens': seed['tokens'], 'n': seed['n'],
            'gap': seed['gap'], 'draft_count': draft_count,
            'draft_per10k': draft_per10k, 'human_count': human_count,
            'human_per10k': human_per10k,
            'ratio': draft_per10k / human_per10k,
            'n_generators': len(seed_gens.get(display, ())), 'seed_flag': 1,
        }

    entries = list(candidates.values()) + list(seed_entries.values())

    def score(entry):
        return math.log(max(entry['ratio'], 1e-9)) * math.log1p(entry['draft_count'])

    def order(entry):
        tie = random.Random(f"{args.seed}|{entry['ngram']}").random()
        return (-score(entry), -entry['draft_count'], -entry['n_generators'],
                tie, entry['ngram'])

    ranked = sorted(entries, key=order)
    selected = ranked[:max(0, args.top)]
    have = {entry['ngram'] for entry in selected}
    for seed in SEEDS:
        if seed['display'] in have:
            continue
        for entry in ranked:
            if entry['ngram'] == seed['display']:
                selected.append(entry)
                have.add(entry['ngram'])
                break
    selected.sort(key=order)

    n_human_rows = len(human_texts)
    for entry in selected:
        entry['_match'] = compile_match(entry)
        hits = sum(1 for doc in human_texts if entry['_match'](doc))
        entry['human_per1k'] = 1000.0 * hits / n_human_rows

    threads = threads_counts(Path(args.threads_db), selected)
    if threads is None:
        for entry in selected:
            entry['threads_per1k'] = None
    else:
        hits, n_posts = threads
        for entry, hit in zip(selected, hits):
            entry['threads_per1k'] = 1000.0 * hit / n_posts if n_posts else None

    write_tsv(args.out_tsv, selected)
    write_review(args.review, selected)

    print(f'drafts: {n_drafts} rows, {draft_tokens} tokens')
    print(f'human: {n_human_rows} rows, {human_tokens} tokens')
    print(f'ngrams: {n_ngrams} seen, {n_filtered} pass filters, '
          f'{len(candidates)} after merge, {len(selected)} output')
    if threads is None:
        print('threads: skipped')
    else:
        print(f'threads: {threads[1]} eligible posts')
    print('top 15: ngram\tdraft\thuman\tratio\tgenerators\tthreads_per1k')
    for rank, entry in enumerate(selected[:15], 1):
        threads_value = ('n/a' if entry['threads_per1k'] is None
                         else f"{entry['threads_per1k']:.2f}")
        print(f"{rank}\t{entry['ngram']}\t{entry['draft_count']}\t"
              f"{entry['human_count']}\t{entry['ratio']:.2f}\t"
              f"{entry['n_generators']}\t{threads_value}")
    return 0


if __name__ == '__main__':
    sys.exit(main())
