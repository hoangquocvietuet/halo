#!/usr/bin/env python3
"""Fetch Vietnamese social posts and comments from GitHub dataset repositories.

The data file is discovered through the GitHub contents API and parsed with the standard
library (CSV, TSV, JSON, JSONL); an XLSX-only repository stops with exit code 2. Each source is
written to <out-dir>/<source>.jsonl in the raw row contract, and reruns skip a source whose file
already exists unless --force is given.

  python3 social/fetch_github.py --source all --out-dir data/social/raw
  python3 social/fetch_github.py --source victsd --limit 500
"""
import argparse
import csv
import io
import json
import os
import re
import sys
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
USER_AGENT = 'viet-unwrap-research'
MIN_WORDS = 4
RETRY_STATUS = {408, 409, 425, 429, 500, 502, 503, 504}
MAX_BACKOFF = 60.0
TIMEOUT = 60
DATA_SUFFIXES = ('.csv', '.tsv', '.json', '.jsonl', '.xlsx')
TEXT_SUFFIXES = ('.csv', '.tsv', '.json', '.jsonl')
SKIP_DIRS = {'.git', '.github', 'images', 'img', 'node_modules'}
REPO_HEAD = 2  # contents API recursion depth for sub-directories

try:
    csv.field_size_limit(10_000_000)
except OverflowError:  # some platforms cap the field size below that
    csv.field_size_limit(1_000_000)

# Repository, licence string, register kind and the column candidates that hold text and labels.
REPOS = {
    'nics20': {
        'repo': 'dungtran183/NICS20', 'license': 'unknown', 'kind': 'post',
        'text': ('text', 'content', 'comment', 'post'), 'label': ('label', 'sentiment'),
        'prefer': ('data.csv',),
    },
    'victsd': {
        'repo': 'tarudesu/ViCTSD', 'license': 'unknown', 'kind': 'comment',
        'text': ('Comment', 'comment', 'text'), 'label': ('label',),
        'label_parts': ('Constructiveness', 'Toxicity'), 'prefer': (),
    },
}


def clean_text(value):
    """NFC text without null bytes, or '' for anything that is not a string."""
    if isinstance(value, str):
        return unicodedata.normalize('NFC', value.replace('\x00', '')).strip()
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return str(value)
    return ''


def http_get(url, as_json=False):
    """Download bytes (or decoded JSON), backing off on transient statuses and stopping on a block."""
    delay = 1.0
    last = 'no attempt'
    for _ in range(6):
        accept = 'application/vnd.github+json' if as_json else '*/*'
        request = urllib.request.Request(url, headers={'User-Agent': USER_AGENT, 'Accept': accept})
        try:
            with urllib.request.urlopen(request, timeout=TIMEOUT) as response:
                body = response.read()
            return json.loads(body.decode('utf-8')) if as_json else body
        except urllib.error.HTTPError as exc:
            if exc.code in (401, 403):
                raise SystemExit(f'blocked (HTTP {exc.code}); stopping instead of retrying')
            if exc.code not in RETRY_STATUS:
                raise SystemExit(f'HTTP {exc.code} at {url.split("?")[0]}')
            last = f'HTTP {exc.code}'
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            last = type(exc).__name__
        time.sleep(delay)
        delay = min(delay * 2, MAX_BACKOFF)
    raise SystemExit(f'stopped after retries ({last}) at {url.split("?")[0]}')


def list_data_files(repo, path='', depth=0):
    """Files that may hold the dataset, discovered through the contents API."""
    url = f'https://api.github.com/repos/{repo}/contents/' + urllib.parse.quote(path, safe='/')
    payload = http_get(url.rstrip('/'), as_json=True)
    if not isinstance(payload, list):
        return []
    found = []
    for item in payload:
        name = item.get('name') or ''
        if item.get('type') == 'dir' and depth < REPO_HEAD and name not in SKIP_DIRS:
            found.extend(list_data_files(repo, item.get('path') or name, depth + 1))
        elif item.get('type') == 'file' and Path(name).suffix.lower() in DATA_SUFFIXES:
            found.append(item)
    return found


def pick_column(fields, candidates):
    """The native field name matching one candidate, case-insensitively."""
    lookup = {}
    for field in fields:
        if field:
            lookup.setdefault(field.strip().lower(), field)
    for candidate in candidates:
        found = lookup.get(str(candidate).strip().lower())
        if found:
            return found
    return None


def record_label(cfg, raw):
    """Label columns joined as name=value; falls back to the plain label column."""
    pieces = []
    for part in cfg.get('label_parts', ()):
        column = pick_column(raw.keys(), (part,))
        value = raw.get(column) if column else None
        if value not in (None, ''):
            pieces.append(f'{part.lower()}={value}')
    if pieces:
        return ';'.join(pieces)
    column = pick_column(raw.keys(), cfg.get('label') or ())
    value = raw.get(column) if column else None
    return clean_text(value)


def record_native(raw):
    """Native row id: an unnamed index column, or an id column."""
    for key in ('', 'id', 'ID', 'index'):
        value = raw.get(key)
        if value not in (None, ''):
            return str(value).strip()
    return ''


def csv_records(text, cfg, tab):
    """Yield records of a CSV/TSV payload whose header has a text column."""
    header = text.split('\n', 1)[0]
    delimiter = '\t' if tab else max((',', '\t', ';'), key=header.count)
    if not header.count(delimiter):
        delimiter = ','
    reader = csv.DictReader(io.StringIO(text), delimiter=delimiter)
    column = pick_column(reader.fieldnames or [], cfg.get('text') or ())
    if column is None:
        return
    for raw in reader:
        value = raw.get(column)
        if value is None:
            continue
        yield {'text': value, 'label': record_label(cfg, raw), 'native': record_native(raw)}


def json_records(text, cfg, lines):
    """Yield records of a JSON array or JSONL payload whose objects have a text column."""
    if lines:
        items = []
        for line in text.splitlines():
            line = line.strip()
            if line:
                items.append(json.loads(line))
    else:
        payload = json.loads(text)
        if isinstance(payload, list):
            items = payload
        elif isinstance(payload, dict):
            items = next((value for value in payload.values() if isinstance(value, list)), [])
        else:
            items = []
    for raw in items:
        if not isinstance(raw, dict):
            continue
        column = pick_column(raw.keys(), cfg.get('text') or ())
        if column is None:
            continue
        yield {'text': raw.get(column) or '', 'label': record_label(cfg, raw),
               'native': record_native(raw)}


def iter_records(data, suffix, cfg):
    """Records of one downloaded data file."""
    text = data.decode('utf-8-sig', errors='replace')
    if suffix in ('.csv', '.tsv'):
        yield from csv_records(text, cfg, suffix == '.tsv')
    elif suffix == '.jsonl':
        yield from json_records(text, cfg, lines=True)
    elif suffix == '.json':
        yield from json_records(text, cfg, lines=False)


def consume(item, cfg, seen, seen_ids, count, position, limit, handle):
    """Append the usable rows of one data file; returns the updated count and position."""
    suffix = Path(item.get('name') or '').suffix.lower()
    url = item.get('download_url') or item.get('url')
    if not url:
        return count, position
    data = http_get(url)
    for record in iter_records(data, suffix, cfg):
        position += 1
        text = clean_text(record['text'])
        if not text or len(text.split()) < MIN_WORDS or text in seen:
            continue
        native = re.sub(r'[^0-9A-Za-z_.-]+', '-', str(record.get('native') or '')).strip('-')
        rid = f"{cfg['name']}-{native or position}"
        if rid in seen_ids:
            rid = f'{rid}-{position}'
        seen_ids.add(rid)
        row = {
            'id': rid,
            'source': cfg['name'],
            'url': item.get('html_url') or '',
            'license': cfg['license'],
            'date': '',
            'kind': cfg['kind'],
            'text': text,
            'author': '',
            'meta': {'label': record['label']} if record['label'] else {},
        }
        handle.write(json.dumps(row, ensure_ascii=False) + '\n')
        seen.add(text)
        count += 1
        if limit and count >= limit:
            break
    return count, position


def write_source(name, cfg, out_dir, limit, force):
    cfg = dict(cfg, name=name)
    path = Path(out_dir) / f'{name}.jsonl'
    if path.exists() and not force:
        print(f'{name}: skip, {path} exists')
        return 0
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.jsonl.tmp')
    files = list_data_files(cfg['repo'])
    text_files = [item for item in files if Path(item.get('name') or '').suffix.lower()
                  in TEXT_SUFFIXES]
    if not text_files:
        xlsx = [item.get('name') or '' for item in files
                if Path(item.get('name') or '').suffix.lower() == '.xlsx']
        if xlsx:
            print(f'{name}: only XLSX data found ({", ".join(xlsx)}); the standard library '
                  'cannot read XLSX, so convert the file to CSV and rerun', file=sys.stderr)
            raise SystemExit(2)
        raise SystemExit(f'{name}: no data file found in {cfg["repo"]}')
    preferred_names = set(cfg.get('prefer') or ())
    ordered = [item for item in text_files if item.get('name') in preferred_names] or text_files
    seen, seen_ids, count, position = set(), set(), 0, 0
    with tmp.open('w', encoding='utf-8') as handle:
        for item in ordered:
            count, position = consume(item, cfg, seen, seen_ids, count, position, limit, handle)
            if limit and count >= limit:
                break
    if not count and ordered is not text_files:
        # The preferred file changed upstream; every text file is the fallback.
        seen, seen_ids, count, position = set(), set(), 0, 0
        with tmp.open('w', encoding='utf-8') as handle:
            for item in text_files:
                count, position = consume(item, cfg, seen, seen_ids, count, position, limit,
                                          handle)
                if limit and count >= limit:
                    break
    if not count:
        tmp.unlink(missing_ok=True)
        raise SystemExit(f'{name}: no rows fetched from {cfg["repo"]}')
    os.replace(tmp, path)
    print(f'{name}: {count} rows -> {path}')
    return count


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', default='all', choices=sorted(REPOS) + ['all'],
                        help='one repository name, or all of them')
    parser.add_argument('--out-dir', default=str(HERE.parent / 'data' / 'social' / 'raw'),
                        help='raw jsonl output directory (data/social/raw)')
    parser.add_argument('--limit', type=int, default=0,
                        help='maximum rows per source, 0 for no limit')
    parser.add_argument('--force', action='store_true',
                        help='refetch even when the output file already exists')
    args = parser.parse_args(argv)
    if args.limit < 0:
        raise SystemExit('--limit must be zero or positive')
    names = sorted(REPOS) if args.source == 'all' else [args.source]
    total = 0
    for name in names:
        total += write_source(name, REPOS[name], args.out_dir, args.limit, args.force)
    print(f'total {total} rows across {len(names)} sources')
    return 0


if __name__ == '__main__':
    sys.exit(main())
