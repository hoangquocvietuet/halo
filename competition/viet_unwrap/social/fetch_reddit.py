#!/usr/bin/env python3
"""Fetch Vietnamese Reddit posts and comments from the Arctic Shift API.

  python3 social/fetch_reddit.py --subreddit all --kind all --target 2000
  python3 social/fetch_reddit.py --subreddit VietNam --kind comments --target 500

One output file per subreddit under data/social/raw plus an <out>.state.json cursor, so a rerun
resumes where the last one stopped. Requests are spaced one second apart; a 429 backs off
exponentially and, once the retries are spent, stops the run with exit code 3 like a 403 does.
Row text is never logged.
"""
import argparse
import hashlib
import json
import re
import sys
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

API = 'https://arctic-shift.photon-reddit.com/api'
ENDPOINT = {'post': '/posts/search', 'comment': '/comments/search'}
FIELDS = {
    # 'permalink' is not a selectable field in Arctic Shift; the row URL is built from the id.
    'post': 'id,created_utc,title,selftext,author,subreddit,score,num_comments',
    'comment': 'id,created_utc,body,author,subreddit,link_id,parent_id,score',
}
SUBREDDITS = {'trochuyenlinhtinh': 'TroChuyenLinhTinh', 'vietnam': 'VietNam'}
UA = 'viet-unwrap-research/1.0 (Vietnamese social dataset build)'
LICENSE = 'reddit-user-content'
PAGE = 100
PACE = 1.0
BACKOFF = (5, 10, 20, 40)
BAD = {'[deleted]', '[removed]', 'deleted', 'removed'}
BOTS = {'automoderator', 'remindmebot', 'sneakpeekbot', 'wikitextbot', 'savevideobot'}
MIN_POST_WORDS = 60
COMMENT_WORDS = (8, 40)
MIN_VIET = 0.25
# Letters carrying a Vietnamese diacritic plus đ; plain Latin letters do not count toward 0.25.
VI_MARK = frozenset(
    'ăâđêôơưàáảãạằắẳẵặầấẩẫậèéẻẽẹềếểễệìíỉĩịòóỏõọồốổỗộờớởỡợùúủũụừứửữựỳýỷỹỵ')


class Blocked(RuntimeError):
    """A status the run must not work around."""


def day_of(ts):
    try:
        return datetime.fromtimestamp(int(ts), timezone.utc).strftime('%Y-%m-%d')
    except (TypeError, ValueError, OverflowError, OSError):
        return ''


def day_epoch(value):
    day = datetime.strptime(value, '%Y-%m-%d').replace(tzinfo=timezone.utc)
    return int(day.timestamp())


def vi_share(text):
    letters = [ch for ch in text if ch.isalpha()]
    if not letters:
        return 0.0
    return sum(1 for ch in letters if ch.lower() in VI_MARK) / len(letters)


def clean_text(text):
    """NFC, no null bytes or BOMs, single blank line between paragraphs, trailing spaces gone."""
    text = unicodedata.normalize('NFC', text or '')
    text = text.replace('\x00', '').replace('\ufeff', '').replace('\u200b', '')
    text = text.replace('\r\n', '\n').replace('\r', '\n')
    out, blank = [], 0
    for raw in text.split('\n'):
        line = re.sub(r'[ \t]+', ' ', raw).strip()
        if line:
            blank = 0
            out.append(line)
        elif out:
            blank += 1
            if blank == 1:
                out.append('')
    return '\n'.join(out).strip()


def clean_line(text):
    return re.sub(r'\s+', ' ', unicodedata.normalize('NFC', text or '')).strip()


def sha(value):
    return hashlib.sha1((value or '').encode('utf-8')).hexdigest()


def text_hash(text):
    return hashlib.sha1(text.encode('utf-8')).hexdigest()


def to_int(value):
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


def is_gone(value):
    """True for Reddit's placeholders for a removed post or comment."""
    low = (value or '').strip().lower()
    return low in BAD or low.startswith('[deleted') or low.startswith('[removed')


def load_state(path):
    try:
        return json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return {}


def save_state(path, state):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(state, ensure_ascii=False, sort_keys=True), encoding='utf-8')
    tmp.replace(path)


def scan_out(path):
    """Ids and text hashes already on disk, so a resumed run never writes a row twice."""
    ids, hashes = set(), set()
    if not path.exists():
        return ids, hashes
    with path.open(encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if not isinstance(row, dict):
                continue
            if row.get('id'):
                ids.add(str(row['id']))
            if row.get('text'):
                hashes.add(text_hash(row['text']))
    return ids, hashes


def open_append(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.stat().st_size:
        with path.open('rb') as f:
            f.seek(-1, 2)
            tail = f.read(1)
        if tail != b'\n':
            with path.open('ab') as f:
                f.write(b'\n')
    return path.open('a', encoding='utf-8')


class Client:
    """Arctic Shift request with one-second pacing and bounded exponential backoff."""

    def __init__(self):
        self.last = 0.0

    def _pace(self):
        wait = PACE - (time.monotonic() - self.last)
        if wait > 0:
            time.sleep(wait)
        self.last = time.monotonic()

    def get(self, kind, params):
        url = API + ENDPOINT[kind] + '?' + urllib.parse.urlencode(params)
        tries = len(BACKOFF) + 1
        for attempt in range(tries):
            if attempt:
                time.sleep(BACKOFF[min(attempt - 1, len(BACKOFF) - 1)])
            self._pace()
            req = urllib.request.Request(
                url, headers={'User-Agent': UA, 'Accept': 'application/json'})
            try:
                with urllib.request.urlopen(req, timeout=60) as resp:
                    body = json.loads(resp.read().decode('utf-8'))
                return body.get('data') or []
            except urllib.error.HTTPError as exc:
                # 422 is Arctic Shift's "Timeout. Maybe slow down a bit" during load, not a block.
                if exc.code in (422, 429) and attempt + 1 < tries:
                    continue
                if exc.code in (403, 429):
                    raise Blocked(f'HTTP {exc.code} from the Arctic Shift API') from exc
                if exc.code >= 500 and attempt + 1 < tries:
                    continue
                raise
            except (urllib.error.URLError, TimeoutError, ValueError):
                if attempt + 1 < tries:
                    continue
                raise
        raise Blocked('request retries exhausted')


def build_row(kind, sub, raw):
    """One raw social row, or None when the item is deleted, a bot, off-topic script or too short."""
    native = str(raw.get('id') or '')
    if not native:
        return None
    author = str(raw.get('author') or '')
    low_author = author.lower()
    if not author or low_author in BAD or low_author in BOTS or low_author.endswith('bot'):
        return None
    sub_low = sub.lower()
    permalink = str(raw.get('permalink') or '') or f'/r/{sub}/comments/{native}/'
    if kind == 'post':
        title = clean_line(raw.get('title') or '')
        body = str(raw.get('selftext') or '')
        if is_gone(title) or is_gone(body):
            return None
        text = clean_text(title + ('\n\n' + body if body.strip() else ''))
        if len(text.split()) < MIN_POST_WORDS or vi_share(text) < MIN_VIET:
            return None
        meta = {'score': to_int(raw.get('score')),
                'num_comments': to_int(raw.get('num_comments'))}
    else:
        raw_body = str(raw.get('body') or '')
        if is_gone(raw_body):
            return None
        text = clean_text(raw_body)
        words = len(text.split())
        if not (COMMENT_WORDS[0] <= words <= COMMENT_WORDS[1]):
            return None
        if vi_share(text) < MIN_VIET:
            return None
        if not str(raw.get('parent_id') or '').startswith('t3_'):
            return None
        meta = {'score': to_int(raw.get('score'))}
    if not text:
        return None
    url = permalink if permalink.startswith('http') else 'https://www.reddit.com' + permalink
    return {
        'id': f'reddit-{sub_low}-{native}',
        'source': f'reddit-{sub_low}',
        'url': url,
        'license': LICENSE,
        'date': day_of(raw.get('created_utc')),
        'kind': kind,
        'text': text,
        'author': sha(author),
        'meta': meta,
    }


def save_kind(state_path, kind, state):
    """Merge one kind's cursor into the per-source state file instead of overwriting it."""
    blob = load_state(state_path)
    blob[kind] = state
    save_state(state_path, blob)


def crawl_kind(client, kind, sub, args, window, out, state, state_path):
    """Page one endpoint until its target, its cursor or the end of the window."""
    start_ts, end_ts = window
    ids, hashes = scan_out(out)
    state = dict(state)
    after = int(state.get('after') or start_ts)
    kept = int(state.get('kept') or 0)
    pages = 0
    with open_append(out) as sink:
        while True:
            if args.target and kept >= args.target:
                break
            params = {'subreddit': sub, 'after': after, 'before': end_ts, 'limit': PAGE,
                      'sort': 'asc', 'fields': FIELDS[kind]}
            batch = client.get(kind, params)
            pages += 1
            if not batch:
                state['done'] = True
                break
            at_page_start = kept
            last = after
            for raw in batch:
                stamp = to_int(raw.get('created_utc'))
                if stamp > last:
                    last = stamp
                native = str(raw.get('id') or '')
                if not native or native in ids:
                    continue
                ids.add(native)
                day = day_of(raw.get('created_utc'))
                if not day or day < args.after or day > args.before:
                    continue
                row = build_row(kind, sub, raw)
                if row is None:
                    continue
                fingerprint = text_hash(row['text'])
                if fingerprint in hashes:
                    continue
                hashes.add(fingerprint)
                sink.write(json.dumps(row, ensure_ascii=False) + '\n')
                kept += 1
                if args.target and kept >= args.target:
                    break
            if last <= after and kept == at_page_start:
                last = after + 1
            after = last
            state['after'] = after
            state['kept'] = kept
            sink.flush()
            save_kind(state_path, kind, state)
            if len(batch) < PAGE:
                if not args.target or kept < args.target:
                    state['done'] = True
                    save_kind(state_path, kind, state)
                break
    return kept, pages, state


def run_source(client, sub, args, window, out_dir):
    source = f'reddit-{sub.lower()}'
    out = out_dir / f'{source}.jsonl'
    state_path = out_dir / f'{source}.state.json'
    state = load_state(state_path)
    kinds = ['post', 'comment'] if args.kind == 'all' else [args.kind[:-1]]
    total = 0
    for kind in kinds:
        kind_state = state.get(kind) if isinstance(state.get(kind), dict) else {}
        if kind_state.get('done'):
            print(f'reddit: {source} {kind}: already complete, skipping')
            total += int(kind_state.get('kept') or 0)
            continue
        try:
            kept, pages, kind_state = crawl_kind(client, kind, sub, args, window, out,
                                                 kind_state, state_path)
        except Blocked:
            raise
        state[kind] = kind_state
        save_state(state_path, state)
        print(f'reddit: {source} {kind}: kept {kept} in {pages} pages')
        total += kept
    return total


def main(argv=None):
    parser = argparse.ArgumentParser(
        description='Fetch Vietnamese Reddit posts and comments from the Arctic Shift API.')
    parser.add_argument('--subreddit', default='all',
                        help='TroChuyenLinhTinh, VietNam or all (default all)')
    parser.add_argument('--kind', default='all', choices=('posts', 'comments', 'all'),
                        help='row kind to collect (default all)')
    parser.add_argument('--after', default='2020-01-01', help='first day to keep (YYYY-MM-DD)')
    parser.add_argument('--before', default='2022-11-29',
                        help='last day to keep, inclusive (YYYY-MM-DD)')
    parser.add_argument('--target', type=int, default=2000,
                        help='kept rows per subreddit and kind, 0 = no cap (default 2000)')
    parser.add_argument('--out-dir', default='data/social/raw', help='raw jsonl directory')
    args = parser.parse_args(argv)
    if args.after > args.before:
        parser.error('--after must not be after --before')
    wanted = args.subreddit.strip().lower()
    if wanted == 'all':
        subs = list(SUBREDDITS.values())
    elif wanted in SUBREDDITS:
        subs = [SUBREDDITS[wanted]]
    else:
        parser.error(f'unknown subreddit {args.subreddit!r}; use one of '
                     f'{", ".join(SUBREDDITS.values())} or all')
    window = (day_epoch(args.after) - 1, day_epoch(args.before) + 86400)
    out_dir = Path(args.out_dir)
    client = Client()
    grand = 0
    try:
        for sub in subs:
            grand += run_source(client, sub, args, window, out_dir)
    except Blocked as exc:
        print(f'reddit: blocked, stopping: {exc}', file=sys.stderr)
        print(f'reddit: kept {grand} rows before the block')
        return 3
    except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
        print(f'reddit: network failure, stopping: {exc.__class__.__name__}', file=sys.stderr)
        print(f'reddit: kept {grand} rows before the failure')
        return 1
    print(f'reddit: kept {grand} rows under {out_dir}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
