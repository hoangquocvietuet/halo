"""Shared pieces for the unwrap data build: sentence split, alignment, fact checks, scanner, jsonl IO.

A pair is one window of 1-4 human sentences and the machine window that rewrites it.
Facts (numbers, proper names) must survive a rewrite, so they are checked as sets, not sequences.
"""
import hashlib
import json
import random
import re
import sys
import unicodedata
from difflib import SequenceMatcher
from pathlib import Path
from urllib.parse import urlparse

sys.path.insert(0, str(Path(__file__).resolve().parent))
import viet_scan  # noqa: E402

MAX_WINDOW = 4  # sentences per window, target side
MIN_SIM = 0.30  # bigram Dice below this is not a match
STAGE_ORDERS = ('chatter', 'numbers', 'names', 'length', 'native', 'edit', 'voice', 'has_tell', 'cap')
# Social media keeps slang and teen code, so the native filter exempts these registers.
SOCIAL_REGISTERS = ('social-post', 'social-comment')
REGISTERS = ('ke', 'bao', 'blog', 'forum') + SOCIAL_REGISTERS

TERM = '.!?…'
CLOSERS = '"”’»)\']'
BREAK = re.compile(r'[.!?…]+[' + re.escape(CLOSERS) + r']*')
STARTER = re.compile(r'["“”\'‘’(\[\-–—]')
TOKEN_END = re.compile(r'([^\W\d_]+)$')
# Titles and administrative abbreviations whose period does not end a sentence.
ABBREV = {'tp', 'tp.hcm', 'tp.hn', 'tpct', 'q', 'p', 'tx', 'tt', 'h', 'x', 'ts', 'ths', 'pgs', 'ks',
          'bs', 'dr', 'mr', 'mrs', 'ms', 'st', 'nxb', 'tr', 'vv', 'etc', 'stt'}

NUM = re.compile(r'\d+(?:[.,]\d+)*')
WORD = re.compile(r'[^\W\d_]+')
# Single capitalised words that are ordinary sentence furniture, not names.
CAP_STOP = {
    'ông', 'bà', 'anh', 'chị', 'em', 'họ', 'nó', 'tôi', 'mình', 'ta', 'chúng', 'bạn', 'cô', 'chú', 'bác',
    'ngày', 'tháng', 'năm', 'người', 'một', 'những', 'các', 'khi', 'nếu', 'nhưng', 'và', 'có', 'không',
    'theo', 'trong', 'sau', 'trước', 'đây', 'đó', 'vậy', 'thế', 'rồi', 'còn', 'mà', 'để', 'vì', 'nên',
    'do', 'từ', 'tới', 'đến', 'với', 'cho', 'của', 'là', 'cái', 'con', 'được', 'bị', 'sẽ', 'đã', 'đang',
    'rất', 'quá', 'lắm', 'hơn', 'nhất', 'ai', 'gì', 'sao', 'nào', 'thì', 'tại', 'ở', 'ra', 'vào', 'lên',
    'xuống', 'đi', 'về', 'nhớ', 'thấy', 'biết', 'nói', 'làm', 'số', 'lần', 'phần', 'việc', 'điều', 'thứ',
    'loại', 'kiểu', 'cách', 'lúc', 'hôm', 'nay', 'qua', 'sáng', 'chiều', 'tối', 'đêm', 'tuần',
}

PREAMBLE = re.compile(r'^(dưới đây|đây là|here|chào bạn|chắc chắn|tuyệt vời|#+\s*(bản|bài))', re.I)
MULTI = re.compile(r'(?im)^\W*(lựa chọn|phương án|phiên bản|cách|option|mẫu|gợi ý)\s*\d|'
                   r'\A(vì bạn|bạn có thể|tùy (vào|theo)|mình xin|để (bài|đoạn|nội dung)|'
                   r'người dùng (muốn|yêu cầu)|the user)')
BULLET = re.compile(r'(?m)^\s*(?:[-*+•]|\d+[.)])\s')

FORUMS = {'webtretho.com', 'voz.vn', 'otofun.net', 'tinhte.vn', 'itvnn.net', '5giay.vn',
          'ttvnol.com', 'handheld.vn'}
FORUM_URL = re.compile(r'/(?:threads?|forum|topic|showthread)/', re.I)
FORUM_TEXT = re.compile(r'(?m)^\s*#\d|\b\d{1,2}/\d{1,2}/\d{4}\b')
RUN_ID = re.compile(r'^([a-z]+)-(\d+)\+(\d+)$')
WINDOW_SEED = 20261205
# A letter on both sides of a bare hyphen: pre-1950 spelling such as Hoàng-đệ.
HYPHEN = re.compile(r'[^\W\d_][-\u2010\u2011][^\W\d_]')
# CJK, Hangul, Kana, Thai, Cyrillic and the replacement character that leak in from bad OCR or copying.
SCRIPT_BAD = re.compile('[\u2e80-\u9fff\uac00-\ud7af\u3040-\u30ff\u0e00-\u0e7f\u0400-\u04ff\ufffd]')
VN_LETTERS = frozenset(
    'abcdefghijklmnopqrstuvwxyz'
    'àáảãạăằắẳẵặâầấẩẫậđèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵ')
TEEN = frozenset({'ko', 'dc', 'đc', 'j', 'k', 'vs', 'ntn', 'bt', 'mn'})
MIN_SYLLABLE_COUNT = 5
SYLLABLE_CACHE = Path(__file__).resolve().parent / 'data' / 'syllables.json'
_SYLLABLES = None
_RNG = random.Random(WINDOW_SEED)


def nfc(text):
    return unicodedata.normalize('NFC', text)


def norm(text):
    return re.sub(r'\s+', ' ', nfc(text)).strip()


def syllables_in(text):
    """Lowercased letter tokens, the unit the syllable inventory counts."""
    return [m.group(0).lower() for m in WORD.finditer(nfc(text))]


def use_syllables(words):
    """Install a valid-syllable set, returning it as a frozenset."""
    global _SYLLABLES
    _SYLLABLES = frozenset(words)
    return _SYLLABLES


def syllables(path=None):
    """Valid modern syllables, loaded once from the cache; empty when no cache exists."""
    global _SYLLABLES
    if _SYLLABLES is None:
        p = Path(path) if path else SYLLABLE_CACHE
        try:
            _SYLLABLES = frozenset(json.loads(p.read_text(encoding='utf-8')))
        except (OSError, ValueError):
            _SYLLABLES = frozenset()
    return _SYLLABLES


def script_ok(text):
    """False when a text carries CJK, Hangul, Kana, Thai, Cyrillic or a replacement character."""
    return not SCRIPT_BAD.search(text)


def native_target_ok(text, register=''):
    """False on pre-1950 hyphenation or on lowercase syllables the modern corpus never uses.

    Social registers return True: slang, teen code and typos are the voice there, not a defect.
    """
    if register in SOCIAL_REGISTERS:
        return True
    text = nfc(text)
    if HYPHEN.search(text):
        return False
    valid = syllables()
    for m in WORD.finditer(text):
        token = m.group(0)
        word = token.lower()
        if word in TEEN:
            return False
        if token != word:  # capitalised and mixed-case tokens are exempt
            continue
        if any(ch not in VN_LETTERS for ch in word):  # non-Vietnamese letters
            continue
        if valid and word not in valid:
            return False
    return True


def load_jsonl(path):
    """Stream rows of a jsonl file; a missing file yields nothing."""
    path = Path(path)
    if not path.exists():
        return
    with path.open(encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


class JsonlWriter:
    """Writes rows one per line and keeps the count."""

    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.f = self.path.open('w', encoding='utf-8')
        self.n = 0

    def write(self, row):
        self.f.write(json.dumps(row, ensure_ascii=False) + '\n')
        self.n += 1

    def close(self):
        self.f.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def _is_abbrev(text, pos):
    m = TOKEN_END.search(text[:pos])
    return bool(m) and m.group(1).lower() in ABBREV


def _starts(text, k):
    ch = text[k]
    return ch.isupper() or ch.isdigit() or bool(STARTER.match(ch))


def split_sentences(text):
    """Sentence strings of Vietnamese prose; abbreviations, decimals and closing quotes stay attached."""
    text = nfc(text).replace('\r\n', '\n').replace('\r', '\n')
    out, start = [], 0
    for m in BREAK.finditer(text):
        end = m.end()
        if end < len(text) and not text[end].isspace():
            continue
        if m.group(0)[0] == '.' and m.start() > 0 and text[m.start() - 1].isdigit() \
                and m.start() + 1 < len(text) and text[m.start() + 1].isdigit():
            continue
        if m.group(0)[0] == '.' and _is_abbrev(text, m.start()):
            continue
        k = end
        while k < len(text) and text[k] in ' \t\n':
            k += 1
        if k < len(text) and not _starts(text, k):
            continue
        piece = text[start:end].strip()
        if piece:
            out.append(piece)
        start = k
    tail = text[start:].strip()
    if tail:
        out.append(tail)
    return out


def sentence_windows(sents, max_n=MAX_WINDOW):
    """Consecutive non-overlapping windows of at most max_n sentences."""
    return [' '.join(sents[i:i + max_n]) for i in range(0, len(sents), max_n)]


def bigrams(text):
    s = norm(text).lower()
    return {s[i:i + 2] for i in range(len(s) - 1)}


def dice_sets(a, b):
    if not a or not b:
        return 0.0
    return 2 * len(a & b) / (len(a) + len(b))


def sim(a, b):
    return dice_sets(bigrams(a), bigrams(b))


def span_sets(sents):
    """Bigram sets for every 1- and 2-sentence span, keyed by (start, size)."""
    one = [bigrams(s) for s in sents]
    out = {}
    for i, b in enumerate(one):
        out[(i, 1)] = b
        if i + 1 < len(sents):
            boundary = {sents[i][-1:] + ' ', ' ' + sents[i + 1][:1]}
            out[(i, 2)] = b | one[i + 1] | boundary
    return out


def align(human, machine):
    """Ordered blocks (h0, h1, m0, m1) of 1:1, 1:2 and 2:1 matches; unaligned sentences are gaps."""
    n, m = len(human), len(machine)
    if not n or not m:
        return []
    hs, ms = span_sets(human), span_sets(machine)
    best = [[0.0] * (m + 1) for _ in range(n + 1)]
    back = [[None] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        for j in range(m + 1):
            base = best[i][j]
            for k, l in ((1, 1), (1, 2), (2, 1)):
                if i + k > n or j + l > m:
                    continue
                s = dice_sets(hs[(i, k)], ms[(j, l)])
                if s < MIN_SIM or base + s <= best[i + k][j + l] + 1e-12:
                    continue
                best[i + k][j + l] = base + s
                back[i + k][j + l] = (i, j, k, l)
            for ti, tj in ((i + 1, j), (i, j + 1)):
                if ti > n or tj > m:
                    continue
                if back[ti][tj] is not None and base <= best[ti][tj] + 1e-12:
                    continue
                if base > best[ti][tj]:
                    best[ti][tj] = base
                back[ti][tj] = (i, j, 0, 0)
    blocks, ci, cj = [], n, m
    while ci or cj:
        pi, pj, k, l = back[ci][cj]
        if k:
            blocks.append((pi, pi + k, pj, pj + l))
        ci, cj = pi, pj
    blocks.reverse()
    return blocks


def aligned_windows(human, machine, max_n=MAX_WINDOW, rng=None):
    """Runs of contiguous alignment blocks, cut into seeded windows of 1..max_n target sentences."""
    rng = rng or _RNG
    out, cur, ncur = [], None, 0
    want = rng.randint(1, max_n)

    def flush():
        nonlocal cur, ncur, want
        if cur:
            out.append(tuple(cur))
        cur, ncur, want = None, 0, rng.randint(1, max_n)

    for h0, h1, m0, m1 in align(human, machine):
        if cur is not None and (cur[1] != h0 or cur[3] != m0 or ncur + (h1 - h0) > max_n):
            flush()
        if cur is None:
            cur, ncur = [h0, h1, m0, m1], h1 - h0
        else:
            cur[1], cur[3] = h1, m1
            ncur += h1 - h0
        if ncur >= want:
            flush()
    flush()
    return out


def pair_windows(human_text, machine_text, max_n=MAX_WINDOW, rng=None):
    """Windows of a human text and the machine text that rewrites it, sentence-aligned."""
    human, machine = split_sentences(human_text), split_sentences(machine_text)
    out = []
    for h0, h1, m0, m1 in aligned_windows(human, machine, max_n, rng):
        out.append({'target': ' '.join(human[h0:h1]), 'draft': ' '.join(machine[m0:m1]),
                    'n_sent': h1 - h0})
    return out


def numbers(text):
    """Digit strings as a set, so 1.000, 1,000 and 1000 compare equal."""
    out = set()
    for m in NUM.finditer(text):
        digits = re.sub(r'\D', '', m.group(0))
        out.add(str(int(digits)) if digits else '0')
    return out


def names(text):
    """Runs of capitalised syllables that do not open a sentence, lowercased as a set."""
    out = set()
    for sent in split_sentences(text):
        words = list(WORD.finditer(sent))
        run, prev = [], None
        for idx, m in enumerate(words):
            word = sent[m.start():m.end()]
            cap = word[:1].isupper()
            if idx == 0 or not cap or word.lower() in CAP_STOP:
                if run:
                    out.add(' '.join(run).lower())
                run, prev = [], None
                continue
            if run and prev is not None and sent[prev:m.start()].strip():
                out.add(' '.join(run).lower())
                run = []
            run.append(word)
            prev = m.end()
        if run:
            out.add(' '.join(run).lower())
    return out


def chatter(text):
    """Why a draft is a chat answer or padded meta text instead of Vietnamese prose, or None."""
    if text.startswith(('Đây là', 'Dưới đây', 'Chắc chắn', '**')) or PREAMBLE.match(text):
        return 'preamble'
    if MULTI.search(text):
        return 'multiple-options'
    if '**' in text:
        return 'markdown'
    if BULLET.search(text):
        return 'list'
    if '\n\n' in text:
        return 'blank-line'
    return None


def edit_ratio(draft, target):
    if not draft and not target:
        return 0.0
    return 1.0 - SequenceMatcher(None, draft, target, autojunk=False).ratio()


def findings(text, register='narration'):
    return viet_scan.scan_text(text, register=register)


def tells(text, register='narration'):
    """Sorted unique viet_scan rule ids hit by a text."""
    return sorted({f['id'] for f in findings(text, register)})


def domain(url):
    host = urlparse(url or '').netloc.lower()
    return host[4:] if host.startswith('www.') else host


def register_for(source, url='', text='', group=''):
    if source in ('wikisource', 'vu-bang'):
        return 'ke'
    if source == 'news' or group in ('news', 'tech'):
        return 'bao'
    if group in ('blog', 'forum'):
        return group
    host = domain(url) or (group if group and '.' in group else '')
    if host in FORUMS or FORUM_URL.search(url or '') or FORUM_TEXT.search(text or ''):
        return 'forum'
    return 'blog'


def split_key(source, author, title, url):
    if source == 'web':
        return 'web|' + (domain(url) or author or title or '')
    return '|'.join((source, author or title or url or ''))


def split_for(source, author='', title='', url=''):
    """Deterministic 80/10/10 split; one author or domain never lands in two splits."""
    digest = hashlib.sha1(split_key(source, author, title, url).encode('utf-8')).hexdigest()
    h = int(digest[:8], 16) % 100
    return 'train' if h < 80 else 'dev' if h < 90 else 'test'


def own_voice_for(rid, screen):
    """Native-voice score for a paragraph id or a '+n' run id; the run takes its worst paragraph."""
    base = rid.split('#')[0]  # window ids carry a '#k' suffix
    if base in screen:
        return screen[base]
    m = RUN_ID.match(base)
    if not m:
        return None
    src, num, size = m.group(1), int(m.group(2)), int(m.group(3))
    scores = [screen[f'{src}-{num + k:06d}'] for k in range(size) if f'{src}-{num + k:06d}' in screen]
    return min(scores) if scores else None


def make_row(rid, target, draft, *, kind='reuse', register='', source='', lic='', url='', author='',
             title='', generator='', tells=(), target_tells=(), own_voice=None, split=None):
    """One row of the pair contract, keys in contract order."""
    return {
        'id': rid,
        'kind': kind,
        'register': register,
        'source': source,
        'license': lic,
        'url': url,
        'author': author,
        'generator': generator,
        'draft': draft,
        'target': target,
        'tells': sorted(set(tells)),
        'target_tells': sorted(set(target_tells)),
        'edit_ratio': round(edit_ratio(draft, target), 4),
        'n_sent': len(split_sentences(target)),
        'own_voice': own_voice,
        'split': split or split_for(source, author, title, url),
    }
