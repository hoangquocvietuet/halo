#!/usr/bin/env python3
"""Fetch Vietnamese forum posts and comments from otofun.net into the raw social contract.

  python3 social/fetch_otofun.py --target-threads 300 --target-rows 3000
  python3 social/fetch_otofun.py --target-threads 50 --firecrawl --max-credits 200

Reads the XenForo sitemap index, keeps thread URLs whose lastmod is at or before --before,
shuffles them with seed 1 and walks the first page of each thread one request per second.
Message dates come from <time datetime>, the message caption or the header date text. HTTP
403/429 or a captcha page stops the run with exit code 3. --firecrawl retries a page plain
urllib could not read, capped by --max-credits and reading FIRECRAWL_API_KEY from the
environment only. Message text is never logged.
"""
import argparse
import gzip
import hashlib
import io
import json
import os
import random
import re
import sys
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from html.parser import HTMLParser
from pathlib import Path

BASE = 'https://www.otofun.net.vn'
SITEMAP_PATHS = ('/sitemap.xml', '/sitemap_index.xml')
UA = 'viet-unwrap-research/1.0 (Vietnamese social dataset build)'
LICENSE = 'forum-user-content'
PACE = 1.0
DATE_RE = re.compile(r'(\d{1,2})/(\d{1,2})/(\d{2,4})')
MSG_RE = re.compile(r'<article[^>]+class="[^"]*\bmessage\b', re.I)
URL_RE = re.compile(r'https?://\S+|www\.\S+', re.I)
BLOCK_MARKS = ('<title>just a moment', 'cf-error-details', 'attention required! | cloudflare',
               'id="challenge-running"', 'challenge-platform')
COUNT_RULE = (8, 40, 60)  # comment minimum, comment maximum, post minimum


class Blocked(RuntimeError):
    """A status or page the run must not work around."""


class SkipThread(RuntimeError):
    """A thread the fetcher could not read; the run moves on."""


def sha(value):
    return hashlib.sha1((value or '').encode('utf-8')).hexdigest()


def text_hash(text):
    return hashlib.sha1(text.encode('utf-8')).hexdigest()


def clean_text(text):
    """NFC, no null bytes or zero-width spaces, one blank line between paragraphs."""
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


def link_only(text):
    """True when nothing but links, markup leftovers and whitespace is left."""
    stripped = URL_RE.sub(' ', text)
    stripped = re.sub(r'\[[^\]]*\]\([^)]*\)', ' ', stripped)
    return len(stripped.split()) < 3


def iso_day(match):
    day, month, year = int(match.group(1)), int(match.group(2)), int(match.group(3))
    if year < 100:
        year += 2000
    if not (1 <= day <= 31 and 1 <= month <= 12 and 1990 <= year <= 2035):
        return ''
    return f'{year:04d}-{month:02d}-{day:02d}'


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


def pace(clock):
    wait = PACE - (time.monotonic() - clock['last'])
    if wait > 0:
        time.sleep(wait)
    clock['last'] = time.monotonic()


def http_get(url, clock):
    """Body bytes of one page; 403, 429 and a gzip payload are handled here, nothing is retried."""
    pace(clock)
    req = urllib.request.Request(url, headers={
        'User-Agent': UA,
        'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8',
        'Accept-Language': 'vi,en;q=0.8'})
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = resp.read()
            if resp.headers.get('Content-Encoding', '').lower() == 'gzip' or data[:2] == b'\x1f\x8b':
                data = gzip.decompress(data)
            return data
    except urllib.error.HTTPError as exc:
        if exc.code in (403, 429):
            raise Blocked(f'HTTP {exc.code} for {url}') from exc
        raise


def looks_blocked(html):
    low = html[:200000].lower()
    return any(mark in low for mark in BLOCK_MARKS)


def has_messages(html):
    return bool(MSG_RE.search(html))


def sitemap_body(url, clock):
    data = http_get(url, clock)
    if looks_blocked(data[:200000].decode('utf-8', 'replace')):
        raise Blocked(f'captcha or challenge page for {url}')
    return data


def sitemap_entries(data):
    """(loc, lastmod) pairs of a urlset or sitemapindex, streamed so big files stay cheap."""
    # Several live sitemaps are served without the XML declaration and opening <urlset> tag:
    # the body starts at the first <url> but still ends with </urlset>. Restore the wrapper so
    # the parser reads every entry instead of stopping after the first one.
    head = data.lstrip(b'\xef\xbb\xbf \t\r\n')[:600]
    if b'<urlset' not in head and b'<sitemapindex' not in head:
        root = b'sitemapindex' if b'<sitemap>' in head else b'urlset'
        data = (b'<?xml version="1.0" encoding="UTF-8"?><' + root + b'>'
                + data.lstrip(b'\xef\xbb\xbf \t\r\n'))
        if b'</' + root + b'>' not in data[-300:]:
            data += b'</' + root + b'>'
    out = []
    try:
        for _event, elem in ET.iterparse(io.BytesIO(data), events=('end',)):
            local = elem.tag.rsplit('}', 1)[-1]
            if local not in ('url', 'sitemap'):
                continue
            loc, lastmod = '', ''
            for child in elem:
                name = child.tag.rsplit('}', 1)[-1]
                if name == 'loc':
                    loc = (child.text or '').strip()
                elif name == 'lastmod':
                    lastmod = (child.text or '').strip()
            elem.clear()
            if loc:
                out.append((loc, lastmod))
    except ET.ParseError as exc:
        print(f'otofun: sitemap parse stopped ({exc})', file=sys.stderr)
    return out


def strip_query(url):
    parts = urllib.parse.urlsplit(url)
    return urllib.parse.urlunsplit((parts.scheme, parts.netloc, parts.path, '', ''))


def discover(args, clock):
    """Thread URLs from the sitemap index whose lastmod is at or before --before."""
    data = None
    for path in SITEMAP_PATHS:
        try:
            data = sitemap_body(BASE + path, clock)
            break
        except Blocked:
            raise
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            print(f'otofun: sitemap {path} failed ({exc.__class__.__name__})', file=sys.stderr)
    if data is None:
        raise SkipThread('no sitemap index reachable')
    subs = [loc for loc, _ in sitemap_entries(data) if loc]
    if not subs:
        raise SkipThread('the sitemap index lists no sub-sitemaps')
    urls, seen = [], set()
    for index, sub in enumerate(subs, 1):
        try:
            blob = sitemap_body(sub, clock)
        except Blocked:
            raise
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            print(f'otofun: skipped sitemap {index}/{len(subs)} '
                  f'({exc.__class__.__name__})', file=sys.stderr)
            continue
        added = 0
        for loc, lastmod in sitemap_entries(blob):
            day = lastmod[:10]
            if '/threads/' not in loc or not day or day > args.before:
                continue
            clean = strip_query(loc)
            if clean in seen:
                continue
            seen.add(clean)
            urls.append(clean)
            added += 1
        print(f'otofun: sitemap {index}/{len(subs)}: {added} usable threads')
    return urls


class ThreadPage(HTMLParser):
    """Messages, thread title and next-page link of one XenForo thread page."""

    VOID = frozenset(('area', 'base', 'br', 'col', 'embed', 'hr', 'img', 'input', 'link',
                      'meta', 'param', 'source', 'track', 'wbr'))
    QUOTE = ('bbCodeBlock--quote', 'bbCodeBlock--unfurl', 'bbCodeBlock--code',
             'message-signature')

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.messages = []
        self.title = ''
        self.next_url = ''
        self.depth = 0
        self.skip = 0
        self.msg = None
        self.msg_level = 0
        self.body = None
        self.body_level = 0
        self.header = None
        self.heading = None

    @staticmethod
    def _attrs(attrs):
        return {key.lower(): (value or '') for key, value in attrs}

    def _open(self, tag, attrs):
        tag = tag.lower()
        attr = self._attrs(attrs)
        cls = set(attr.get('class', '').split())
        if tag == 'link':
            if 'next' in attr.get('rel', '').lower().split() and attr.get('href'):
                self.next_url = attr['href']
            return
        if tag in self.VOID:
            if tag == 'br' and self.body is not None and not self.skip:
                self.body.append('\n')
            return
        self.depth += 1
        if tag == 'h1' and 'p-title-value' in cls:
            self.heading = []
        if tag == 'article' and 'message' in cls and 'message-body' not in cls:
            self.msg = {'author': attr.get('data-author', ''), 'post': '', 'url': '',
                        'date': '', 'time': '', 'caption': '', 'attr': '',
                        'text': '', 'text_raw': ''}
            content = attr.get('data-content', '')
            self.msg['post'] = content.rsplit('-', 1)[-1] if content else ''
            self.msg_level = self.depth
            self.body = None
            self.header = None
        elif tag == 'div' and self.msg is not None and 'bbWrapper' in cls \
                and self.body is None and not self.skip:
            self.body = []
            self.body_level = self.depth
        elif self.msg is not None and not self.body and attr.get('data-lb-caption-desc') \
                and not self.msg['caption']:
            match = DATE_RE.search(attr['data-lb-caption-desc'])
            if match:
                self.msg['caption'] = iso_day(match)
        if self.msg is not None:
            if tag == 'time' and attr.get('datetime') and not self.msg['time'] \
                    and not self.skip and not self.msg['text_raw']:
                self.msg['time'] = attr['datetime'][:10]
            if tag == 'header' and 'message-attribution' in attr.get('class', ''):
                self.header = []
            if tag == 'a' and self.header is not None and '/post-' in attr.get('href', '') \
                    and not self.msg['url']:
                self.msg['url'] = attr['href']
        if not self.skip and (tag == 'blockquote' or any(name in cls for name in self.QUOTE)):
            self.skip = self.depth
        if self.body is not None and not self.skip and tag in ('p', 'li', 'tr', 'ul', 'ol'):
            self.body.append('\n')

    def handle_starttag(self, tag, attrs):
        self._open(tag, attrs)

    def handle_startendtag(self, tag, attrs):
        self._open(tag, attrs)
        if tag.lower() not in self.VOID:
            self.handle_endtag(tag)

    def handle_data(self, data):
        if self.body is not None and not self.skip:
            self.body.append(data)
        if self.header is not None:
            self.header.append(data)
        if self.heading is not None:
            self.heading.append(data)

    def handle_endtag(self, tag):
        tag = tag.lower()
        if tag in self.VOID:
            return
        if self.skip and self.depth == self.skip:
            self.skip = 0
            if self.body is not None:
                self.body.append('\n')
        if self.body is not None and tag == 'div' and self.depth == self.body_level:
            if self.msg is not None:
                self.msg['text_raw'] = ''.join(self.body)
            self.body = None
        if self.header is not None and tag == 'header':
            text = ' '.join(''.join(self.header).split())
            self.header = None
            if self.msg is not None and not self.msg['attr']:
                match = DATE_RE.search(text)
                if match:
                    self.msg['attr'] = iso_day(match)
        if self.heading is not None and tag == 'h1':
            self.title = ' '.join(''.join(self.heading).split())
            self.heading = None
        if tag == 'article' and self.msg is not None and self.depth == self.msg_level:
            if self.body is not None:
                self.msg['text_raw'] = ''.join(self.body)
                self.body = None
            self.msg['text'] = clean_text(self.msg['text_raw'])
            self.msg['date'] = self.msg['time'] or self.msg['caption'] or self.msg['attr']
            self.messages.append(self.msg)
            self.msg = None
        self.depth -= 1


def parse_page(html):
    page = ThreadPage()
    page.feed(html)
    page.close()
    return page


class FirecrawlFallback:
    """Optional scrape of a page the plain fetcher could not read, under a hard credit cap."""

    def __init__(self, max_credits):
        self.credits = max(0, int(max_credits))
        self.client = None
        self.unavailable = False

    def _ready(self):
        if self.client is not None:
            return True
        if self.unavailable or self.credits <= 0:
            return False
        key = os.environ.get('FIRECRAWL_API_KEY', '')
        if not key:
            print('otofun: FIRECRAWL_API_KEY is unset, no fallback available', file=sys.stderr)
            self.unavailable = True
            return False
        try:
            from firecrawl import Firecrawl  # optional, installed in the project venv
            self.client = Firecrawl(api_key=key)
        except Exception as exc:  # noqa: BLE001 - any import or client error disables the fallback
            print(f'otofun: firecrawl unavailable ({exc.__class__.__name__})', file=sys.stderr)
            self.unavailable = True
            return False
        return True

    def get(self, url):
        if not self._ready():
            return ''
        try:
            doc = self.client.scrape(url, formats=['html'])
            self.credits -= 1
        except Exception as exc:  # noqa: BLE001 - a failed scrape just skips the thread
            print(f'otofun: firecrawl failed on a page ({exc.__class__.__name__})',
                  file=sys.stderr)
            return ''
        html = getattr(doc, 'html', None)
        if not html and isinstance(doc, dict):
            html = doc.get('html')
        return html or ''


def page_html(url, args, clock, fallback):
    try:
        html = http_get(url, clock).decode('utf-8', 'replace').replace('\x00', '')
        if looks_blocked(html):
            raise Blocked(f'captcha or challenge page for {url}')
        if has_messages(html):
            return html
        reason = 'no message markup in the page'
    except Blocked:
        raise
    except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, OSError) as exc:
        reason = f'plain fetch failed ({exc.__class__.__name__})'
    if fallback is not None and args.firecrawl:
        html = fallback.get(url)
        if html:
            if looks_blocked(html):
                raise Blocked(f'captcha or challenge page for {url}')
            if has_messages(html):
                return html
        reason += '; firecrawl gave no message markup'
    raise SkipThread(reason)


def fetch_thread(url, args, clock, fallback):
    """Messages of a thread, first page only unless that page holds fewer than three."""
    messages, pages, title, page_url = [], 0, '', url
    while page_url and pages < 2:
        html = page_html(page_url, args, clock, fallback)
        pages += 1
        try:
            page = parse_page(html)
        except Exception as exc:  # noqa: BLE001 - a broken page must not kill the crawl
            raise SkipThread(f'parse error ({exc.__class__.__name__})')
        if page.title and not title:
            title = page.title
        messages.extend(page.messages)
        if len(page.messages) >= 3 or not page.next_url:
            break
        page_url = urllib.parse.urljoin(page_url, page.next_url)
    return messages, pages, title


def build_row(msg, thread_url, title, before):
    text = msg['text']
    if not text or link_only(text):
        return None
    words = len(text.split())
    if words < COUNT_RULE[0]:
        return None
    if words <= COUNT_RULE[1]:
        kind = 'comment'
    elif words >= COUNT_RULE[2]:
        kind = 'post'
    else:
        return None
    day = msg['date']
    if not day or day > before:
        return None
    native = msg['post'] or sha(thread_url + '|' + text)[:12]
    url = msg['url'] or thread_url
    if url.startswith('/'):
        url = urllib.parse.urljoin(thread_url, url)
    return {
        'id': f'otofun-{native}',
        'source': 'otofun',
        'url': url,
        'license': LICENSE,
        'date': day,
        'kind': kind,
        'text': text,
        'author': sha(msg['author']) if msg['author'] else '',
        'meta': {'thread': thread_url, 'thread_title': title},
    }


def load_cache(path, before):
    try:
        blob = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return None
    if blob.get('before') != before or not isinstance(blob.get('urls'), list):
        return None
    return [str(url) for url in blob['urls']]


def save_cache(path, before, urls):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps({'before': before, 'urls': urls}, ensure_ascii=False),
                   encoding='utf-8')
    tmp.replace(path)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description='Fetch Vietnamese forum posts and comments from otofun.net.')
    parser.add_argument('--target-threads', type=int, default=500,
                        help='threads read in total, 0 = no cap (default 500)')
    parser.add_argument('--target-rows', type=int, default=5000,
                        help='kept rows on disk, 0 = no cap (default 5000)')
    parser.add_argument('--before', default='2022-11-29',
                        help='last message day to keep, inclusive (YYYY-MM-DD)')
    parser.add_argument('--out-dir', default='data/social/raw', help='raw jsonl directory')
    parser.add_argument('--firecrawl', action='store_true',
                        help='use the Firecrawl SDK for pages plain urllib cannot read')
    parser.add_argument('--max-credits', type=int, default=1500,
                        help='hard Firecrawl credit cap for this run (default 1500)')
    args = parser.parse_args(argv)
    out_dir = Path(args.out_dir)
    clock = {'last': 0.0}
    cache_path = out_dir / 'otofun-threads.json'
    urls = load_cache(cache_path, args.before)
    if urls is None:
        try:
            urls = discover(args, clock)
        except Blocked as exc:
            print(f'otofun: blocked on the sitemap, stopping: {exc}', file=sys.stderr)
            return 3
        except SkipThread as exc:
            print(f'otofun: no thread list: {exc}', file=sys.stderr)
            return 1
        save_cache(cache_path, args.before, urls)
    random.Random(1).shuffle(urls)
    print(f'otofun: {len(urls)} threads before the cutoff')
    out = out_dir / 'otofun.jsonl'
    state_path = out_dir / 'otofun.state.json'
    state = load_state(state_path)
    done = set(str(url) for url in (state.get('done') or []))
    ids, hashes = scan_out(out)
    kept = int(state.get('rows') or 0)
    threads_done = int(state.get('threads') or 0)
    pages_total = int(state.get('pages') or 0)
    skipped = 0
    fallback = FirecrawlFallback(args.max_credits) if args.firecrawl else None
    blocked = False
    with open_append(out) as sink:
        for url in urls:
            if url in done:
                continue
            if args.target_threads and threads_done >= args.target_threads:
                break
            if args.target_rows and kept >= args.target_rows:
                break
            try:
                messages, pages, title = fetch_thread(url, args, clock, fallback)
            except Blocked as exc:
                print(f'otofun: blocked, stopping: {exc}', file=sys.stderr)
                blocked = True
                break
            except SkipThread as exc:
                skipped += 1
                print(f'otofun: skipped a thread ({exc})', file=sys.stderr)
                continue
            written = 0
            for msg in messages:
                row = build_row(msg, url, title, args.before)
                if row is None or row['id'] in ids:
                    continue
                fingerprint = text_hash(row['text'])
                if fingerprint in hashes:
                    continue
                hashes.add(fingerprint)
                ids.add(row['id'])
                sink.write(json.dumps(row, ensure_ascii=False) + '\n')
                kept += 1
                written += 1
                if args.target_rows and kept >= args.target_rows:
                    break
            sink.flush()
            threads_done += 1
            pages_total += pages
            done.add(url)
            state.update({'threads': threads_done, 'rows': kept, 'pages': pages_total,
                          'done': sorted(done)})
            save_state(state_path, state)
            print(f'otofun: thread {threads_done}: {written} rows, {pages} pages')
    print(f'otofun: {threads_done} threads, {pages_total} pages, {kept} rows, '
          f'{skipped} skipped')
    if fallback is not None:
        print(f'otofun: firecrawl used {args.max_credits - fallback.credits} of '
              f'{args.max_credits} credits')
    return 3 if blocked else 0


if __name__ == '__main__':
    sys.exit(main())
