#!/usr/bin/env python3
"""Fetch Vietnamese social posts and comments from the Hugging Face datasets-server API.

Each source is written to <out-dir>/<source>.jsonl in the raw row contract; reruns skip a source
whose file already exists unless --force is given. Exact duplicate texts and rows with fewer than
four words are dropped, and dates after the 2022-11-29 cutoff are never written.

  python3 social/fetch_hf.py --source all --out-dir data/social/raw
  python3 social/fetch_hf.py --source reintel --limit 500
"""
import argparse
import hashlib
import json
import os
import re
import sys
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
API = 'https://datasets-server.huggingface.co'
USER_AGENT = 'viet-unwrap-research'
PAGE = 100
_last_request = 0.0
CUTOFF = '2022-11-29'
MIN_WORDS = 4
RETRY_STATUS = {408, 409, 425, 429, 500, 502, 503, 504}
MAX_BACKOFF = 90.0
ATTEMPTS = 8
MIN_INTERVAL = 0.35  # seconds between datasets-server requests; the API rate-limits bursts
TIMEOUT = 60

# Native column names per HF dataset; empty strings mean the column is absent.
SOURCES = {
    'minhtoan': {
        'dataset': 'minhtoan/vietnamese-comment-sentiment', 'license': 'unknown', 'kind': 'post',
        'text': 'Content', 'date': 'Published Date', 'url': 'URL', 'author': 'Author',
        'label': 'Sentiment', 'id': 'ID',
    },
    'reintel': {
        'dataset': 'ReliableAI/ReINTEL', 'license': 'research-only (VLSP 2020)', 'kind': 'post',
        'text': 'post_message', 'date': 'timestamp_post', 'url': '', 'author': 'user_name',
        'label': 'label', 'id': 'id',
        'counts': ('num_like_post', 'num_comment_post', 'num_share_post'),
    },
    'huyleit-emotion': {
        'dataset': 'huyleit/vietnamese-social-emotion', 'license': 'MIT', 'kind': 'comment',
        'text': 'text', 'date': '', 'url': '', 'author': '', 'label': 'label_name', 'id': '',
    },
    'huyleit-moderation': {
        'dataset': 'huyleit/vietnamese-social-moderation', 'license': 'MIT', 'kind': 'comment',
        'text': 'text', 'date': '', 'url': '', 'author': '', 'label': 'label_name', 'id': '',
    },
    'anotherpolarbear': {
        'dataset': 'anotherpolarbear/vietnamese-sentiment-analysis', 'license': 'MIT',
        'kind': 'comment', 'text': 'comment', 'date': '', 'url': '', 'author': '',
        'label': 'label', 'id': '',
    },
    'pstorm': {
        'dataset': 'p-storm/ptit-facebook-comments-spamham', 'license': 'CC-BY-NC-4.0',
        'kind': 'comment', 'text': 'text', 'date': '', 'url': '', 'author': '',
        'label': 'label', 'id': 'id',
    },
}

DATE_FORMATS = ('%Y-%m-%d', '%Y/%m/%d', '%d/%m/%Y', '%d-%m-%Y', '%d.%m.%Y',
                '%Y-%m-%d %H:%M:%S', '%Y-%m-%dT%H:%M:%S', '%d/%m/%Y %H:%M:%S',
                '%b %d, %Y', '%d %b %Y', '%a %b %d %H:%M:%S %z %Y')


def clean_text(value):
    """NFC text without null bytes, or '' for anything that is not a string."""
    if isinstance(value, str):
        return unicodedata.normalize('NFC', value.replace('\x00', '')).strip()
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return str(value)
    return ''


def label_text(value):
    """A label as a plain string; integral floats lose their .0 suffix."""
    if value is None or isinstance(value, bool):
        return ''
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value).strip()


def iso_date(value):
    """ISO date part of a native date value, or '' when the format is unknown."""
    if value is None or isinstance(value, bool):
        return ''
    if isinstance(value, (int, float)):
        stamp = float(value)
        if stamp > 1e11:
            stamp /= 1000.0
        try:
            return datetime.fromtimestamp(stamp, tz=timezone.utc).strftime('%Y-%m-%d')
        except (OverflowError, OSError, ValueError):
            return ''
    text = str(value).strip()
    if not text:
        return ''
    match = re.match(r'^(\d{4})-(\d{2})-(\d{2})', text)
    if match:
        return '-'.join(match.groups())
    for fmt in DATE_FORMATS:
        try:
            return datetime.strptime(text, fmt).strftime('%Y-%m-%d')
        except ValueError:
            continue
    if re.fullmatch(r'\d{9,13}', text):
        return iso_date(int(text))
    return ''


def author_hash(value):
    """First 12 hex digits of sha1 over the native author id, or '' when there is none."""
    text = str(value or '').strip()
    if not text:
        return ''
    return hashlib.sha1(text.encode('utf-8')).hexdigest()[:12]


def http_json(url):
    """Decode one JSON endpoint, pacing requests and riding out rate limits."""
    global _last_request
    delay = 1.0
    last = 'no attempt'
    for _ in range(ATTEMPTS):
        wait = _last_request + MIN_INTERVAL - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        _last_request = time.monotonic()
        request = urllib.request.Request(url, headers={'User-Agent': USER_AGENT,
                                                       'Accept': 'application/json'})
        try:
            with urllib.request.urlopen(request, timeout=TIMEOUT) as response:
                return json.loads(response.read().decode('utf-8'))
        except urllib.error.HTTPError as exc:
            if exc.code in (401, 403):
                raise SystemExit(f'blocked (HTTP {exc.code}); stopping instead of retrying')
            if exc.code not in RETRY_STATUS:
                raise SystemExit(f'HTTP {exc.code} at {url.split("?")[0]}')
            last = f'HTTP {exc.code}'
            if exc.code == 429:
                retry_after = exc.headers.get('Retry-After') if exc.headers else None
                try:
                    delay = max(delay, float(retry_after))
                except (TypeError, ValueError):
                    delay = max(delay, 10.0)
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            last = type(exc).__name__
        time.sleep(delay)
        delay = min(delay * 2, MAX_BACKOFF)
    raise SystemExit(f'stopped after retries ({last}) at {url.split("?")[0]}')


def splits_for(dataset):
    """(config, split) pairs the datasets server publishes for one dataset."""
    query = urllib.parse.urlencode({'dataset': dataset})
    payload = http_json(f'{API}/splits?{query}')
    if not isinstance(payload, dict) or not payload.get('splits'):
        raise SystemExit(f'datasets-server has no splits for {dataset}')
    return [(item['config'], item['split']) for item in payload['splits']]


def fetch_page(dataset, config, split, offset):
    query = urllib.parse.urlencode({'dataset': dataset, 'config': config, 'split': split,
                                    'offset': offset, 'length': PAGE})
    payload = http_json(f'{API}/rows?{query}')
    if not isinstance(payload, dict) or 'rows' not in payload:
        error = str(payload.get('error') if isinstance(payload, dict) else '')[:200]
        raise SystemExit(f'datasets-server refused rows for {dataset}/{config}/{split}: {error}')
    return payload


def fetch_split(dataset, config, split):
    """Yield (item, index) for one split, one page at a time."""
    offset = 0
    total = None
    while True:
        payload = fetch_page(dataset, config, split, offset)
        items = payload.get('rows') or []
        total = payload.get('num_rows_total', total)
        for index, item in enumerate(items, start=offset):
            yield index, item
        offset += len(items)
        page = int(payload.get('num_rows_per_page') or PAGE)
        if len(items) < page:
            return
        if total is not None and offset >= int(total):
            return


def native_url(cfg, raw):
    field = cfg.get('url') or ''
    value = clean_text(raw.get(field)).strip() if field else ''
    return value if value.startswith(('http://', 'https://')) else ''


def meta_for(cfg, raw):
    meta = {}
    label = label_text(raw.get(cfg.get('label'))) if cfg.get('label') else ''
    if label:
        meta['label'] = label
    for field in cfg.get('counts', ()):
        try:
            number = int(float(raw.get(field)))
        except (TypeError, ValueError):
            continue
        if number >= 0:
            meta[field] = number
    return meta


def row_id(name, split, cfg, raw, index):
    field = cfg.get('id') or ''
    native = label_text(raw.get(field)) if field else ''
    if native:
        native = re.sub(r'[^0-9A-Za-z_.-]+', '-', native).strip('-')
    return f'{name}-{native or f"row{split}-{index}"}'


def write_source(name, cfg, out_dir, limit, force):
    path = Path(out_dir) / f'{name}.jsonl'
    if path.exists() and not force:
        print(f'{name}: skip, {path} exists')
        return 0
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.jsonl.tmp')
    splits = splits_for(cfg['dataset'])
    seen, seen_ids = set(), set()
    count = dropped_dup = dropped_short = dropped_date = 0
    with tmp.open('w', encoding='utf-8') as handle:
        for config, split in splits:
            for index, item in fetch_split(cfg['dataset'], config, split):
                raw = item.get('row') or {}
                if cfg['text'] in (item.get('truncated_cells') or ()):
                    continue  # the viewer clipped this cell, so the text is incomplete
                text = clean_text(raw.get(cfg['text']))
                if not text:
                    continue
                if len(text.split()) < MIN_WORDS:
                    dropped_short += 1
                    continue
                if text in seen:
                    dropped_dup += 1
                    continue
                date = iso_date(raw.get(cfg['date'])) if cfg.get('date') else ''
                if date and date > CUTOFF:
                    dropped_date += 1
                    continue
                rid = row_id(name, split, cfg, raw, index)
                if rid in seen_ids:
                    rid = f'{rid}-{split}'
                seen_ids.add(rid)
                row = {
                    'id': rid,
                    'source': name,
                    'url': native_url(cfg, raw),
                    'license': cfg['license'],
                    'date': date,
                    'kind': cfg['kind'],
                    'text': text,
                    'author': author_hash(raw.get(cfg['author'])) if cfg.get('author') else '',
                    'meta': meta_for(cfg, raw),
                }
                handle.write(json.dumps(row, ensure_ascii=False) + '\n')
                seen.add(text)
                count += 1
                if limit and count >= limit:
                    break
            if limit and count >= limit:
                break
    if not count:
        tmp.unlink(missing_ok=True)
        raise SystemExit(f'{name}: no rows fetched')
    os.replace(tmp, path)
    print(f'{name}: {count} rows -> {path} '
          f'(dropped dup {dropped_dup}, short {dropped_short}, after cutoff {dropped_date})')
    return count


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', default='all', choices=sorted(SOURCES) + ['all'],
                        help='one dataset name, or all of them')
    parser.add_argument('--out-dir', default=str(HERE.parent / 'data' / 'social' / 'raw'),
                        help='raw jsonl output directory (data/social/raw)')
    parser.add_argument('--limit', type=int, default=0,
                        help='maximum rows per source, 0 for no limit')
    parser.add_argument('--force', action='store_true',
                        help='refetch even when the output file already exists')
    args = parser.parse_args(argv)
    if args.limit < 0:
        raise SystemExit('--limit must be zero or positive')
    names = sorted(SOURCES) if args.source == 'all' else [args.source]
    total = 0
    for name in names:
        total += write_source(name, SOURCES[name], args.out_dir, args.limit, args.force)
    print(f'total {total} rows across {len(names)} sources')
    return 0


if __name__ == '__main__':
    sys.exit(main())
