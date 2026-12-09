#!/usr/bin/env python3
"""LLM-voice drafts over human Vietnamese social text, for the unwrap dataset.

  python3 social/gen_social.py --clean data/social/clean.jsonl --out data/soc-pairs.jsonl \
      --n-posts 400 --n-comments 800 --seed 1 --concurrency 16 --budget-usd 8
  python3 social/gen_social.py --dry-run --n-posts 400 --n-comments 800

Every clean row is one human post (60-300 words) or comment (1-2 sentences). A model is asked to
write the text a strong LLM would have produced for the same content: every fact, number, name and
stance kept, no new claim added. The accepted draft becomes the draft side, the human text stays
the target side. Rows already in --out are skipped by id, so a rerun resumes. Test-split rows draw
from a held-out generator list that never appears in train/dev.
"""
import argparse
import json
import random
import re
import sys
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import common  # noqa: E402
import llm  # noqa: E402

POST = 'social-post'
COMMENT = 'social-comment'
REGISTERS = (POST, COMMENT)
KIND = 'soc'
SPLITS = ('train', 'dev', 'test')

DEFAULT_CHEAP = (
    'deepseek/deepseek-v4.1-flash',
    'z-ai/glm-5.3-flash',
    'google/gemma-4-31b-it',
    'qwen/qwen3.7-flash',
    'meta-llama/llama-3.3-70b-instruct',
)
DEFAULT_STRONG = (
    'google/gemini-3.6-flash',
)
DEFAULT_HELDOUT = (
    'moonshotai/kimi-k2.6',
    'qwen/qwen3.7-plus',
    'openai/gpt-6.1-terra',
)
# USD per 1M tokens, in/out, as published for OpenRouter.
PRICES = {
    'deepseek/deepseek-v4.1-flash': (0.05, 0.48),
    'openai/gpt-oss-120b': (0.09, 0.36),
    'z-ai/glm-5.3-flash': (0.22, 0.75),
    'google/gemma-4-31b-it': (0.20, 0.40),
    'qwen/qwen3.7-flash': (0.03, 0.13),
    'meta-llama/llama-3.3-70b-instruct': (0.59, 0.79),
    'anthropic/claude-sonnet-5.5': (2.0, 10.0),
    'openai/gpt-6.1-sol': (2.0, 10.0),
    'x-ai/grok-4.6': (2.0, 6.0),
    'google/gemini-3.6-flash': (0.75, 3.75),
    'moonshotai/kimi-k2.6': (0.95, 4.0),
    'qwen/qwen3.7-plus': (0.32, 1.28),
    'openai/gpt-6.1-terra': (1.0, 5.0),
}

POST_TOKENS = (1080, 450)  # measured prompt/draft tokens per post, used by --dry-run
COMMENT_TOKENS = (650, 90)  # same, per comment
MAX_TOKENS_POST = 1400  # hard ceiling; per-row caps leave room for a 1.6x draft, not for reasoning
MAX_TOKENS_COMMENT = 400
POST_CHARS_PER_TOKEN = 1.5  # the hungriest tokenizer seen on Vietnamese; caps stay above it
COMMENT_CHARS_PER_TOKEN = 1.5
ACCEPT_ASSUMED = 0.45  # share of paid calls that become pairs; --dry-run only
TEMP_POST = 0.85
TEMP_COMMENT = 0.9
LENGTH_RATIO = (0.6, 1.6)
MIN_EDIT = 0.25
REFS_PER_PROMPT = 3

# OpenRouter reasoning control. enabled:false is free and exact; six endpoints answer 400
# "Reasoning is mandatory" to it and only accept the minimal-effort form.
REASONING_OFF = {'enabled': False}
REASONING_MINIMAL = {'effort': 'minimal'}
REASONING_MANDATORY = frozenset({
    'openai/gpt-oss-120b',
    'z-ai/glm-5.3-flash',
    'anthropic/claude-sonnet-5.5',
    'openai/gpt-6.1-sol',
    'x-ai/grok-4.6',
    'google/gemini-3.6-flash',
})

COMMENT_CUES = (
    'một câu đồng ý gọn gàng ở đầu, kiểu "Tôi hoàn toàn đồng ý với quan điểm này"',
    'một vế hai chiều, công nhận mặt còn lại trước khi kết luận',
    'một lời chúc lịch sự ở cuối',
    'một câu hỏi tu từ',
    'một từ giảm nhẹ, kiểu "ở một mức độ nào đó"',
    'một câu mở bằng "Điều đáng chú ý là"',
    'một thành ngữ dịch từ tiếng Anh, kiểu "nhìn vào bức tranh lớn hơn"',
    'một câu cảm thán kèm emoji ở cuối',
    'một câu cảm ơn người viết, kiểu "Cảm ơn bạn đã chia sẻ"',
    'một câu tóm ý ngắn ở cuối',
    'một câu mở bằng "Theo mình thấy thì"',
    'một câu hỏi lại người đọc, kiểu "Mọi người nghĩ sao?"',
)
POST_CUES = (
    'một câu kiểu "đọc chậm một chút"',
    'một câu kiểu "ngồi im"',
    'một câu kiểu "nó là câu chuyện ..."',
    'một câu kiểu "chỗ mình thật sự nghĩ"',
    'một câu kiểu "điểm mấu chốt"',
    'một câu kiểu "bức tranh lớn hơn"',
    'một câu kiểu "hãy dừng lại một chút"',
    'một câu kiểu "đây không chỉ là X, đây là Y"',
    'một câu kiểu "câu chuyện thực sự nằm ở"',
    'một câu kiểu "cuối cùng thì"',
    'một câu kiểu "điều thú vị là"',
    'một câu kiểu "hãy cùng nhìn lại"',
)
CUE_PHRASES = ('quả thực', 'thật sự', 'quả thật')
SHARE_PHRASES = ('quả thực', 'thật sự')
COMMENT_CUE_SHARE = 0.04


def cue_hit(text):
    """True when a draft carries one of the over-used comment openers."""
    low = (text or '').lower()
    return any(phrase in low for phrase in CUE_PHRASES)


class CueShare:
    """Caps how often the over-used comment phrases may appear among accepted comments."""

    def __init__(self, limit, hits=0, total=0):
        self.limit = float(limit)
        self.hits = int(hits)
        self.total = int(total)

    def allow(self, draft):
        hit = any(phrase in (draft or '').lower() for phrase in SHARE_PHRASES)
        if hit and (self.hits + 1) / max(1, self.total + 1) > self.limit:
            return False
        self.total += 1
        self.hits += int(hit)
        return True


META_RE = re.compile(
    r'as an ai|với tư cách là (một )?(trợ lý|mô hình|ai)\b|'
    r'tôi là (một )?(trợ lý|mô hình ngôn ngữ|ai)\b|'
    r'(tôi|mình) không thể (giúp|viết|tạo|thực hiện|hoàn thành|đáp ứng|cung cấp)\b|'
    r'dưới đây là (bản|bài|phiên bản)\b|<bai-goc>|hãy viết lại', re.I)
MD_RE = re.compile(r'(?m)^\s{0,3}(?:#{1,6}\s|[-*+•]\s|\d+[.)]\s)')
FENCE_RE = re.compile(r'```')
BOLD_RE = re.compile(r'\*\*')
QUOTES = {'"': '"', '“': '”', '«': '»', '‘': '’', "'": "'"}
_WARNED_PRICES = set()


# ---------------------------------------------------------------- prompts

SYSTEM_POST = (
    'Bạn là một trợ lý AI mạnh, viết tiếng Việt trôi chảy, đang tạo ra một bài đăng mạng xã hội '
    'từ nội dung của người dùng.\n'
    'Nhiệm vụ không phải là làm câu chữ cho hay hơn, mà là tái tạo đúng thứ một mô hình ngôn ngữ '
    'lớn sẽ viết cho cùng nội dung: mạch lạc, chỉn chu, hơi quá gọn gàng.\n'
    'Viết lại bằng câu chữ của mình như thể đọc xong ý rồi kể lại: đổi cách mở bài, đổi trật tự '
    'các ý, gộp và tách câu, thay từ nối. Không giữ nguyên câu nào của bản gốc; ít nhất một phần '
    'tư số từ phải khác bản gốc.\n'
    'Giữ nguyên mọi dữ kiện, con số, tên riêng, quan điểm và thái độ của bản gốc. Chép nguyên văn '
    'từng con số và tên riêng, kể cả viết tắt và dấu gạch nối (NHNN, HNX-Index, GAS): không mở '
    'rộng, không đổi cách viết, không viết số thành chữ, không dịch. Không thêm dữ kiện, con số '
    'hay tên riêng mới. Không '
    'bình luận về việc viết, không xin lỗi.\n'
    'Giữ số đoạn và các chỗ xuống dòng, nhưng không giữ nguyên từng câu. Độ dài khoảng 80% đến '
    '140% bản gốc.\n'
    'Dùng thói quen của LLM một cách tự nhiên, không cường điệu, và đổi kiểu giữa các lần.\n'
    'Chỉ in ra văn bản cuối cùng, không kèm lời dẫn, không đặt trong ngoặc kép, không markdown.'
)

SYSTEM_COMMENT = (
    'Bạn là một trợ lý AI mạnh, viết tiếng Việt trôi chảy, đang tạo ra một bình luận mạng xã hội '
    'ngắn từ nội dung của người dùng.\n'
    'Nhiệm vụ không phải là làm câu chữ cho thân mật hơn, mà là tái tạo đúng thứ một mô hình '
    'ngôn ngữ lớn sẽ viết cho cùng nội dung: gọn, đúng ngữ pháp, lịch sự, hơi quá chỉn chu.\n'
    'Viết lại hẳn bằng câu chữ của mình: đảo vế, đổi chủ ngữ, gộp hoặc tách câu, đổi từ nối; '
    'không chỉ thay vài chữ. Không giữ nguyên câu nào; ít nhất một phần tư số từ phải khác bản '
    'gốc.\n'
    'Giữ nguyên ý, thái độ và mọi dữ kiện; chép nguyên văn từng con số và tên riêng, kể cả viết '
    'tắt; không viết số thành chữ. Không thêm dữ kiện, con số hay tên riêng mới. Không bình luận '
    'về việc viết, không xin lỗi.\n'
    'Mở hết teencode và tiếng lóng thành từ chuẩn. Viết lại thành 1-2 câu, độ dài khoảng 80% đến '
    '140% bản gốc.\n'
    'Chỉ in ra văn bản cuối cùng, không kèm lời dẫn, không đặt trong ngoặc kép, không markdown.'
)


def build_user(cand, refs, post, cue=None):
    """Instruction plus the human text and a few LLM-voice examples the model must not copy."""
    words = len(cand['text'].split())
    lo, hi = max(4, int(words * 0.8)), max(6, int(words * 1.4))
    if post:
        head = ('Dưới đây là một bài đăng mạng xã hội do người thật viết. '
                'Hãy viết lại thành bài đăng mà một mô hình ngôn ngữ lớn mạnh sẽ tạo ra cho '
                'cùng nội dung đó.')
        rules = [
            '- Viết lại bằng câu chữ của mình, không bám câu gốc: đổi cách mở bài, đảo trật tự '
            'các ý, gộp hoặc tách câu, thay từ nối; ít nhất một phần tư số từ phải khác bản gốc.',
            '- Giữ nguyên mọi dữ kiện, con số, tên riêng, quan điểm và thái độ của bản gốc; chép '
            'nguyên văn từng con số và tên riêng, kể cả viết tắt và dấu gạch nối (NHNN, '
            'HNX-Index, GAS); không mở rộng, không đổi cách viết, không viết số thành chữ, không '
            'thêm dữ kiện, con số hay tên mới.',
            f'- Độ dài khoảng {lo}-{hi} từ (bản gốc {words} từ).',
            '- Có thể giữ số đoạn và các chỗ xuống dòng, nhưng không giữ nguyên từng câu.',
            '- Viết như LLM: câu mở đầu dẫn dắt, đoạn chỉ một câu, cấu trúc "Không phải X. Là Y.", '
            'câu hỏi tu từ, câu hỏi gửi người đọc ở cuối, từ nối gọn gàng, vế sau giải thích quá '
            'kỹ, emoji ở cuối dòng hoặc làm dấu phân mục.',
            f'- Chỉ dùng đúng một cách nói dịch từ tiếng Anh sau đây, không thêm cách nào khác: '
            f'{cue}. Không chép nguyên văn câu ví dụ, chỉ dùng đúng cụm từ đó.',
            '- Đổi kiểu giữa các lần: mỗi bài chỉ dùng vài thói quen, không nhồi hết, không '
            'cường điệu thành caricature.',
        ]
    else:
        head = ('Dưới đây là một bình luận mạng xã hội ngắn do người thật viết. '
                'Hãy viết lại thành bình luận mà một mô hình ngôn ngữ lớn mạnh sẽ tạo ra cho '
                'cùng nội dung đó.')
        rules = [
            '- Viết lại hẳn bằng câu chữ của mình: đảo vế, đổi chủ ngữ, gộp hoặc tách câu, đổi '
            'từ nối; không chỉ thay vài chữ; ít nhất một phần tư số từ phải khác bản gốc.',
            '- Giữ nguyên ý, thái độ và mọi dữ kiện; chép nguyên văn từng con số và tên riêng, '
            'kể cả viết tắt; không viết số thành chữ; không thêm dữ kiện, con số hay tên riêng '
            'mới.',
            f'- Bản gốc là bình luận 1-2 câu; viết lại thành 1-2 câu chỉn chu, đúng ngữ pháp, '
            f'khoảng {lo}-{hi} từ (bản gốc {words} từ).',
            '- Mở hết teencode và tiếng lóng thành từ chuẩn (ko thành không, k thành không, '
            'vl thành rất).',
            '- Giọng lịch sự hoặc trung dung, hai chiều; không mở đầu bằng từ nhấn mạnh.',
            (f'- Thói quen LLM cho lần này, chỉ dùng đúng một và không thêm thói quen nào khác: '
             f'{cue}. Không chép nguyên văn câu ví dụ, chỉ dùng đúng cụm từ đó.' if cue else
             '- Lần này không dùng thói quen LLM nào: câu ngắn, tự nhiên, không mở đầu bằng từ '
             'nhấn mạnh, không câu hỏi tu từ.'),
        ]
    lines = [head, '', '<bai-goc>', cand['text'], '</bai-goc>', '', 'Yêu cầu:'] + rules
    if refs:
        lines += ['', 'Ví dụ về giọng LLM (chỉ để tham khảo cách viết; KHÔNG được chép lại câu '
                      'nào, không dùng lại các câu này trong bài):']
        lines += [f'{i}. {ref}' for i, ref in enumerate(refs, 1)]
    lines += ['', 'Chỉ in ra văn bản tiếng Việt đã viết lại, không thêm lời dẫn, không đặt trong '
                  'ngoặc kép.']
    return '\n'.join(lines)


def build_messages(cand, refs, cue=None):
    """[system, user] for one rewrite request."""
    post = cand['register'] == POST
    return [
        {'role': 'system', 'content': SYSTEM_POST if post else SYSTEM_COMMENT},
        {'role': 'user', 'content': build_user(cand, refs, post, cue)},
    ]


def load_refs(path):
    """The LLM-voice example lines; at least REFS_PER_PROMPT are required."""
    path = Path(path)
    try:
        raw = path.read_text(encoding='utf-8')
    except OSError as exc:
        raise SystemExit(f'cannot read --refs {path}: {exc}') from None
    refs = [line.strip() for line in raw.splitlines() if line.strip()]
    if len(refs) < REFS_PER_PROMPT:
        raise SystemExit(f'{path} needs at least {REFS_PER_PROMPT} non-empty lines')
    return refs


# ---------------------------------------------------------------- spend tracking

class Ledger:
    """One USD total shared by every per-model client; the cap stops new requests."""

    def __init__(self, usd=None):
        self.usd = None if usd is None else float(usd)
        self.spent_usd = 0.0
        self._lock = threading.Lock()

    def add(self, cost):
        with self._lock:
            self.spent_usd += float(cost)

    @property
    def exhausted(self):
        return self.usd is not None and self.spent_usd >= self.usd

    def check(self):
        if self.exhausted:
            raise llm.BudgetExceeded(
                f'budget ${self.usd:.4f} reached, spent ${self.spent_usd:.4f}')


class ModelBudget(llm.Budget):
    """Per-model price view over the shared ledger: usage.cost wins, the table is the fallback."""

    def __init__(self, ledger, price_in, price_out):
        super().__init__(None, price_in, price_out)
        self.ledger = ledger

    def add(self, usage):
        cost = super().add(usage)
        self.ledger.add(cost)
        return cost

    @property
    def exhausted(self):
        return self.ledger.exhausted

    def check(self):
        self.ledger.check()


class CacheState:
    """One on-disk LLM cache file, loaded once and shared by every per-model client."""

    def __init__(self, path):
        self.path = Path(path) if path else None
        self.rows = {}
        self.lock = threading.Lock()
        self.errors = 0
        if self.path is None or not self.path.exists():
            return
        try:
            with self.path.open(encoding='utf-8') as handle:
                for line in handle:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        row = json.loads(line)
                    except ValueError:
                        continue
                    key = row.get('key')
                    if key and isinstance(row.get('text'), str):
                        self.rows[key] = {'text': row['text'], 'usage': row.get('usage') or {}}
        except OSError:
            self.rows = {}

    def append(self, key, text, usage):
        if self.path is None:
            return
        line = json.dumps({'key': key, 'text': text, 'usage': usage}, ensure_ascii=False)
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.lock, self.path.open('a', encoding='utf-8') as handle:
                handle.write(line + '\n')
        except OSError:
            self.errors += 1


class TrackedClient(llm.Client):
    """A client for one model that charges the shared ledger and shares one cache."""

    def __init__(self, ledger, cache, model, price_in, price_out):
        super().__init__(model=model, cache_path=None, budget_usd=None,
                         price_in=price_in, price_out=price_out)
        self.ledger = ledger
        self.cache = cache
        self.budget = ModelBudget(ledger, price_in, price_out)
        self._cache = cache.rows
        self.cache_path = cache.path

    def _append_cache(self, key, text, usage):
        self.cache.append(key, text, usage)

    def set_reasoning(self, body):
        """Pin the OpenRouter reasoning control for this model; the cache key follows it."""
        extra = dict(self.extra)
        extra['reasoning'] = dict(body)
        self.extra = extra
        self.extra_key = json.dumps(extra, sort_keys=True, separators=(',', ':'),
                                    ensure_ascii=False)


class ClientPool:
    """Lazily one client per model id, all sharing the ledger and the cache."""

    def __init__(self, ledger, cache, prices):
        self.ledger = ledger
        self.cache = cache
        self.prices = prices
        self._clients = {}
        self._lock = threading.Lock()

    def get(self, model):
        with self._lock:
            client = self._clients.get(model)
            if client is None:
                price_in, price_out = price_of(model)
                client = TrackedClient(self.ledger, self.cache, model, price_in, price_out)
                client.set_reasoning(reasoning_for(model))
                self._clients[model] = client
            return client

    @property
    def clients(self):
        return list(self._clients.values())

    def force_minimal(self, model):
        """An endpoint refused enabled:false; switch that model to its minimal effort once."""
        with self._lock:
            client = self._clients.get(model)
        if client is not None:
            client.set_reasoning(REASONING_MINIMAL)


def reasoning_for(model):
    """The cheapest reasoning setting this model accepts; six endpoints refuse enabled:false."""
    return REASONING_MINIMAL if model in REASONING_MANDATORY else REASONING_OFF


def price_of(model):
    """(in, out) USD per 1M tokens; unknown ids are treated as free after one note."""
    pair = PRICES.get(model)
    if pair is not None:
        return pair
    if model not in _WARNED_PRICES:
        _WARNED_PRICES.add(model)
        print(f'note: no price for {model}, estimating it as free')
    return 0.0, 0.0


# ---------------------------------------------------------------- input and sampling

def clean_text(raw):
    """NFC text without null bytes; paragraph breaks survive, so posts keep their shape."""
    text = common.nfc(str(raw or '')).replace('\x00', '')
    text = text.replace('\r\n', '\n').replace('\r', '\n')
    text = re.sub(r'[ \t]+\n', '\n', text)
    text = re.sub(r'\n{3,}', '\n\n', text)
    return text.strip()


def load_clean(path, splits):
    """Clean rows of the wanted splits, de-duplicated by id and lightly cleaned."""
    rows, seen = [], set()
    for row in common.load_jsonl(path):
        if not isinstance(row, dict):
            continue
        rid = row.get('id')
        text = clean_text(row.get('text'))
        if not rid or rid in seen or not text:
            continue
        if (row.get('split') or '') not in splits:
            continue
        if row.get('register') not in REGISTERS:
            continue
        if len(text.split()) < 3:
            continue
        seen.add(rid)
        kept = dict(row)
        kept['text'] = text
        rows.append(kept)
    return rows


def round_robin(groups):
    """One row per source in turn, so every source contributes evenly."""
    sources = list(groups)
    idx = {source: 0 for source in sources}
    while True:
        emitted = False
        for source in sources:
            bucket = groups[source]
            if idx[source] < len(bucket):
                yield bucket[idx[source]]
                idx[source] += 1
                emitted = True
        if not emitted:
            return


def select_pools(rows, seed, exclude=()):
    """register -> rows, balanced across sources by a seeded round-robin, duplicates dropped."""
    groups = defaultdict(lambda: defaultdict(list))
    for row in rows:
        groups[row['register']][row.get('source') or ''].append(row)
    seen = set(exclude)
    pools = {}
    for register in REGISTERS:
        table = groups.get(register, {})
        sources = sorted(table)
        rng = random.Random(f'{seed}|{register}')
        rng.shuffle(sources)
        ordered_sources = {}
        for source in sources:
            bucket = table[source]
            rng.shuffle(bucket)
            ordered_sources[source] = bucket
        ordered = []
        for row in round_robin(ordered_sources):
            key = common.norm(row['text'])
            if not key or key in seen:
                continue
            seen.add(key)
            ordered.append(row)
        if ordered:
            pools[register] = ordered
    return pools


# ---------------------------------------------------------------- limits and filters

def name_fault(draft, target):
    """True when a target name loses a token in the draft, or the draft invents one.

    Token presence, not capitalisation runs: the same name moved to the start of a sentence, or
    written HNX-Index instead of HNX INDEX, must not fail the pair; a dropped or new name must.
    """
    target_words = {word.lower() for word in common.WORD.findall(target)}
    draft_words = {word.lower() for word in common.WORD.findall(draft)}
    syllables = common.syllables()
    for run in common.names(target):
        toks = run.split()
        if all(tok in syllables for tok in toks):
            continue  # an all-caps headline word ("CẢNH BÁO", "MÙA TẾT") is vocabulary, not a name
        if any(tok not in draft_words for tok in toks):
            return True
    for run in common.names(draft):
        toks = run.split()
        if all(tok in syllables for tok in toks):
            continue
        if any(tok not in target_words for tok in toks):
            return True
    return False


def token_cap(text, post):
    """Completion cap sized to the source: room for a 1.6x draft, no room for extra output."""
    per_char = POST_CHARS_PER_TOKEN if post else COMMENT_CHARS_PER_TOKEN
    slack, floor = (90, 240) if post else (70, 120)
    ceiling = MAX_TOKENS_POST if post else MAX_TOKENS_COMMENT
    return max(floor, min(ceiling, int(len(text) / per_char) + slack))


def filter_reason(draft, target, register):
    """Why a draft cannot become a pair, or None; every check is a hard requirement."""
    if not draft:
        return 'empty'
    if not common.script_ok(draft):
        return 'script'
    if FENCE_RE.search(draft) or BOLD_RE.search(draft):
        return 'markdown'
    if register == COMMENT and MD_RE.search(draft):
        return 'markdown'
    stripped = draft.strip()
    if len(stripped) >= 2 and stripped[0] in QUOTES and stripped[-1] == QUOTES[stripped[0]]:
        return 'quoted'
    if META_RE.search(draft):
        return 'meta'
    if common.numbers(draft) != common.numbers(target):
        return 'numbers'
    if name_fault(draft, target):
        return 'names'
    ratio = len(draft.split()) / max(1, len(target.split()))
    if not LENGTH_RATIO[0] <= ratio <= LENGTH_RATIO[1]:
        return 'length'
    if common.norm(draft) == common.norm(target):
        return 'same'
    if common.edit_ratio(draft, target) < MIN_EDIT:
        return 'edit'
    return None


def pick_models(split, cheap, strong, heldout, strong_frac, rng):
    """Shuffled generator pool for one attempt; test rows only draw from the held-out list."""
    if split == 'test':
        pool = list(heldout) or list(cheap) + list(strong)
    elif strong and rng.random() < strong_frac:
        pool = list(strong)
    else:
        pool = list(cheap) or list(strong)
    rng.shuffle(pool)
    return pool


# ---------------------------------------------------------------- output

class AppendWriter:
    """Appends accepted rows as they land, so a crash keeps everything already paid for."""

    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        self.n = 0

    def write(self, row):
        line = json.dumps(row, ensure_ascii=False) + '\n'
        with self.lock, self.path.open('a', encoding='utf-8') as handle:
            handle.write(line)
            self.n += 1


def compact(path):
    """Rewrite the file deduped by id and sorted, so reruns converge on one stable file."""
    path = Path(path)
    rows = {}
    for row in common.load_jsonl(path):
        if isinstance(row, dict) and row.get('id'):
            rows[row['id']] = row
    tmp = path.with_suffix('.tmp')
    with common.JsonlWriter(tmp) as writer:
        for rid in sorted(rows):
            writer.write(rows[rid])
    tmp.replace(path)
    return len(rows)


# ---------------------------------------------------------------- estimation

def mean_price(models):
    models = list(models)
    if not models:
        return 0.0, 0.0
    pairs = [price_of(model) for model in models]
    return (sum(p[0] for p in pairs) / len(pairs), sum(p[1] for p in pairs) / len(pairs))


def blend_price(cheap, strong, strong_frac):
    cheap_in, cheap_out = mean_price(cheap)
    if not strong:
        return cheap_in, cheap_out
    strong_in, strong_out = mean_price(strong)
    return ((1 - strong_frac) * cheap_in + strong_frac * strong_in,
            (1 - strong_frac) * cheap_out + strong_frac * strong_out)


def estimate_usd(samples, args):
    """Expected spend at the token assumptions; test rows use the held-out price."""
    train_in, train_out = blend_price(args.cheap, args.strong, args.strong_frac)
    test_in, test_out = mean_price(list(args.heldout) or list(args.cheap) + list(args.strong))
    total = 0.0
    for row in samples:
        is_test = row['split'] == 'test'
        price_in, price_out = (test_in, test_out) if is_test else (train_in, train_out)
        tokens_in, tokens_out = POST_TOKENS if row['register'] == POST else COMMENT_TOKENS
        total += (tokens_in * price_in + tokens_out * price_out) / 1_000_000
    return total


# ---------------------------------------------------------------- commands

def dry_run(args):
    """Sample counts and the estimated bill from the price table; no model is called."""
    splits = parse_splits(args.splits)
    rows = load_clean(args.clean, splits)
    if not rows:
        raise SystemExit(f'no clean rows in {args.clean} for splits {",".join(splits)}')
    pools = select_pools(rows, args.seed)
    samples = []
    for register, wanted in ((POST, args.n_posts), (COMMENT, args.n_comments)):
        samples.extend(pools.get(register, [])[:max(0, wanted)])
    if not samples:
        raise SystemExit('nothing to sample: set --n-posts/--n-comments')
    print(f'dry-run: clean rows {len(rows)}  pools posts {len(pools.get(POST, []))}  '
          f'comments {len(pools.get(COMMENT, []))}')
    print(f'  sample {sum(1 for r in samples if r["register"] == POST)} posts, '
          f'{sum(1 for r in samples if r["register"] == COMMENT)} comments')
    print(f'  source {dict(sorted(Counter(r.get("source") for r in samples).items()))}')
    print(f'  register {dict(Counter(r["register"] for r in samples))}')
    print(f'  split {dict(Counter(r["split"] for r in samples))}')
    print(f'  models cheap {len(args.cheap)} strong {len(args.strong)} '
          f'heldout {len(args.heldout)} ({args.strong_frac:g} strong)')
    one = estimate_usd(samples, args)
    print(f'  estimated ${one:.4f} for one paid call per pair at {POST_TOKENS[0]}/{POST_TOKENS[1]} '
          f'tokens per post and {COMMENT_TOKENS[0]}/{COMMENT_TOKENS[1]} per comment')
    print(f'  at {ACCEPT_ASSUMED:.0%} acceptance: ${one / ACCEPT_ASSUMED:.4f}; no calls made')
    return 0


def generate(args):
    splits = parse_splits(args.splits)
    rows = load_clean(args.clean, splits)
    if not rows:
        raise SystemExit(f'no clean rows in {args.clean} for splits {",".join(splits)}')
    refs = load_refs(args.refs)

    existing = [row for row in common.load_jsonl(args.out)
                if isinstance(row, dict) and row.get('id')]
    done_ids = {row['id'] for row in existing}
    have = Counter(row.get('register') for row in existing)
    want = {POST: max(0, args.n_posts - have[POST]),
            COMMENT: max(0, args.n_comments - have[COMMENT])}
    if not any(want.values()):
        print(f'nothing to do: {args.out} already holds {have[POST]} posts and '
              f'{have[COMMENT]} comments')
        return 0
    share = CueShare(COMMENT_CUE_SHARE,
                     hits=sum(1 for row in existing if row.get('register') == COMMENT
                              and cue_hit(row.get('draft') or '')),
                     total=have[COMMENT])
    exclude = {common.norm(row.get('target') or '') for row in existing if row.get('target')}
    pools = select_pools(rows, args.seed, exclude)
    for register in REGISTERS:
        available = len(pools.get(register, ()))
        if want[register] > available:
            print(f'note: only {available} {register} rows available, {want[register]} wanted')

    cap = None if args.budget_usd <= 0 else args.budget_usd
    ledger = Ledger(cap)
    cache = CacheState(args.cache)
    clients = ClientPool(ledger, cache, PRICES)
    writer = AppendWriter(args.out)
    stats = {'sampled': 0, 'attempts': 0, 'drops': Counter(), 'errors': Counter(),
             'budget_stop': False, 'refusals': 0, 'reasoning_retry': 0,
             'model_attempts': Counter(), 'model_drops': Counter()}
    accepted = Counter()
    new_rows = []
    stop = threading.Event()
    error_limit = max(20, args.concurrency * 2)
    temperature = {POST: TEMP_POST, COMMENT: TEMP_COMMENT}

    def ask(model, messages, post, cap):
        """One draft; an endpoint that rejects enabled:false switches to minimal effort once."""
        client = clients.get(model)
        kwargs = {'model': model, 'temperature': temperature[POST if post else COMMENT],
                  'max_tokens': cap}
        try:
            return client.chat(messages, **kwargs)
        except llm.LLMError as exc:
            if 'reasoning is mandatory' not in str(exc).lower():
                raise
            clients.force_minimal(model)
            stats['reasoning_retry'] += 1
            return client.chat(messages, **kwargs)

    def full():
        return accepted[POST] >= want[POST] and accepted[COMMENT] >= want[COMMENT]

    def make_pair(cand, draft, model):
        client = clients.get(model)
        return common.make_row(
            f'{KIND}-{cand["id"]}', cand['text'], draft, kind=KIND,
            register=cand['register'], source=cand.get('source') or '',
            lic=cand.get('license') or '', url=cand.get('url') or '',
            author=cand.get('author') or '', generator=client.generator(),
            tells=common.tells(draft, 'chat'),
            target_tells=common.tells(cand['text'], 'chat'),
            own_voice=False, split=cand['split'])

    def work(cand):
        drops, errors, attempts = Counter(), Counter(), 0
        order = random.Random(f'{args.seed}|{cand["id"]}|order')
        picks = pick_models(cand['split'], args.cheap, args.strong, args.heldout,
                            args.strong_frac, order)
        if not picks:
            return {'row': None, 'drops': drops, 'errors': errors, 'attempts': 0,
                    'reason': 'no-model'}
        for attempt in range(args.max_attempts):
            attempts += 1
            model = picks[attempt % len(picks)]
            stats['model_attempts'][model] += 1
            rng = random.Random(f'{args.seed}|{cand["id"]}|{attempt}')
            post = cand['register'] == POST
            cue = rng.choice(POST_CUES) if post else (
                None if rng.random() < 0.40 else rng.choice(COMMENT_CUES))
            style = rng.sample(refs, min(REFS_PER_PROMPT, len(refs)))
            messages = build_messages(cand, style, cue)
            try:
                text, _usage = ask(model, messages, post, token_cap(cand['text'], post))
            except llm.BudgetExceeded:
                return {'row': None, 'drops': drops, 'errors': errors, 'attempts': attempts,
                        'budget': True}
            except llm.LLMError as exc:
                errors[str(exc)[:80]] += 1
                continue
            draft = text.strip()
            reason = filter_reason(draft, cand['text'], cand['register'])
            if reason:
                drops[reason] += 1
                stats['model_drops'][f'{model}|{reason}'] += 1
                if reason == 'meta':
                    return {'row': None, 'drops': drops, 'errors': errors,
                            'attempts': attempts, 'refusal': True}
                continue
            return {'row': make_pair(cand, draft, model), 'drops': drops,
                    'errors': errors, 'attempts': attempts, 'model': model}
        return {'row': None, 'drops': drops, 'errors': errors, 'attempts': attempts,
                'exhausted': True}

    pool_iters = {register: iter(pools.get(register, [])) for register in REGISTERS}
    pool_done = set()
    turn = [0]
    max_inflight = max(1, args.concurrency) * 2
    started = time.monotonic()
    cap_note = 'none' if cap is None else f'${cap:.2f}'
    print(f'start: {want[POST]} posts + {want[COMMENT]} comments wanted  '
          f'{len(args.cheap)} cheap / {len(args.strong)} strong ({args.strong_frac:g}) / '
          f'{len(args.heldout)} heldout  budget {cap_note}', flush=True)

    with ThreadPoolExecutor(max_workers=max(1, args.concurrency)) as executor:
        futures, submitted, inflight = set(), {}, Counter()

        def next_register():
            """Posts and comments take turns, and a register with its quota queued is skipped."""
            for _ in REGISTERS:
                register = REGISTERS[turn[0]]
                turn[0] = (turn[0] + 1) % len(REGISTERS)
                if (register not in pool_done
                        and accepted[register] + inflight[register] < want[register]):
                    return register
            return None

        def fill():
            while not stop.is_set() and len(futures) < max_inflight and not full():
                failed = sum(stats['errors'].values())
                if failed >= error_limit:
                    stop.set()
                    print(f'stopped: {failed} request errors')
                    return
                register = next_register()
                if register is None:
                    return
                try:
                    cand = next(pool_iters[register])
                except StopIteration:
                    pool_done.add(register)
                    continue
                if cand['id'] in done_ids:
                    continue
                future = executor.submit(work, cand)
                futures.add(future)
                submitted[future] = cand
                inflight[register] += 1

        fill()
        while futures and not stop.is_set():
            finished, _pending = wait(futures, return_when=FIRST_COMPLETED)
            for future in finished:
                futures.discard(future)
                cand = submitted.pop(future)
                inflight[cand['register']] -= 1
                stats['sampled'] += 1
                try:
                    result = future.result()
                except Exception:
                    stop.set()
                    raise
                stats['attempts'] += result.get('attempts', 0)
                stats['drops'].update(result.get('drops') or {})
                stats['errors'].update(result.get('errors') or {})
                if result.get('refusal'):
                    stats['refusals'] += 1
                if stats['sampled'] % 20 == 0:
                    rate = sum(accepted.values()) / max(1, stats['sampled'])
                    print(f'progress {stats["sampled"]:5d} sampled  {accepted[POST]:4d}p '
                          f'{accepted[COMMENT]:4d}c  {rate:.0%} rows  {stats["attempts"]:5d} '
                          f'attempts  ${ledger.spent_usd:.4f}  {time.monotonic() - started:.0f}s',
                          flush=True)
                if result.get('budget'):
                    stats['budget_stop'] = True
                    stop.set()
                    continue
                row = result.get('row')
                if row is None or full():
                    continue
                if accepted[row['register']] >= want[row['register']]:
                    continue
                if row['register'] == COMMENT and not share.allow(row['draft']):
                    stats['drops']['cue-cap'] += 1
                    continue
                writer.write(row)
                new_rows.append(row)
                accepted[row['register']] += 1
                done_ids.add(cand['id'])
            if full():
                stop.set()
            fill()

    total = compact(args.out)
    print(f'social pairs: {total} rows in {args.out} ({len(new_rows)} new)')
    if stats['budget_stop']:
        print(f'  budget stop at ${ledger.spent_usd:.4f} of ${cap:.2f}')
    print(f'  sampled {stats["sampled"]}  attempts {stats["attempts"]}')
    if stats['drops']:
        print(f'  drops {dict(stats["drops"])}')
    if stats['errors']:
        print(f'  errors {dict(stats["errors"])}')
    report = [row for row in common.load_jsonl(args.out) if isinstance(row, dict)]
    print(f'  register {dict(Counter(row.get("register") for row in report))}')
    print(f'  source {dict(Counter(row.get("source") for row in report))}')
    print(f'  split {dict(Counter(row.get("split") for row in report))}')
    print(f'  generator {dict(Counter(row.get("generator") for row in report))}')
    used = clients.clients
    tokens_in = sum(client.budget.prompt_tokens for client in used)
    tokens_out = sum(client.budget.completion_tokens for client in used)
    print(f'  totals: calls {sum(c.calls for c in used)}  cache-hits {sum(c.hits for c in used)}'
          f'  cost ${ledger.spent_usd:.4f}  tokens {tokens_in}+{tokens_out}')
    if cache.errors:
        print(f'  cache write errors {cache.errors}')
    if stats['refusals']:
        print(f'  refusal rows stopped early {stats["refusals"]}')
    if stats['reasoning_retry']:
        print(f'  reasoning fallbacks {stats["reasoning_retry"]}')
    by_model = defaultdict(Counter)
    for row in new_rows:
        by_model[row.get('generator') or ''][row['register']] += 1
    if clients.clients:
        print('  per model: accepted  tries  accept  out-tokens  cost  $/pair  main reject')
        pairs = 0
        for client in sorted(clients.clients, key=lambda c: c.budget.spent_usd / max(1, c.calls)):
            name = client.generator()
            posts = by_model.get(name, Counter())[POST]
            comments = by_model.get(name, Counter())[COMMENT]
            n = posts + comments
            pairs += n
            per = client.budget.spent_usd / n if n else 0.0
            tries = stats['model_attempts'].get(client.model, 0)
            reasons = {key.split('|', 1)[1]: count for key, count in stats['model_drops'].items()
                       if key.startswith(client.model + '|')}
            top = max(reasons, key=reasons.get) if reasons else '-'
            accept = n / tries if tries else 0.0
            print(f'    {client.model:<38} {posts:4d}p {comments:4d}c  {tries:4d}  {accept:5.0%}  '
                  f'{client.budget.completion_tokens:7d}  ${client.budget.spent_usd:.4f}  '
                  f'${per:.5f}  {top}')
        overall = ledger.spent_usd / pairs if pairs else 0.0
        accepted_n = sum(accepted.values())
        print(f'  accepted {pairs} new pairs for ${ledger.spent_usd:.4f} = ${overall:.5f} per pair'
              f'  (rows {accepted_n}/{stats["sampled"]} = '
              f'{accepted_n / max(1, stats["sampled"]):.0%})')
    return 0


def parse_models(raw):
    out = []
    for part in (raw or '').split(','):
        name = part.strip()
        if name and name not in out:
            out.append(name)
    return out


def parse_splits(raw):
    out = [part.strip() for part in (raw or '').split(',') if part.strip()]
    bad = [part for part in out if part not in SPLITS]
    if bad:
        raise SystemExit('unknown split(s): ' + ', '.join(bad))
    if not out:
        raise SystemExit('--splits is empty')
    return tuple(dict.fromkeys(out))


def build_parser():
    parser = argparse.ArgumentParser(
        description='LLM-voice drafts over human Vietnamese social text.',
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--clean', default=str(ROOT / 'data' / 'social' / 'clean.jsonl'))
    parser.add_argument('--out', default=str(ROOT / 'data' / 'soc-pairs.jsonl'))
    parser.add_argument('--refs', default=str(HERE / 'llm_voice_refs.txt'))
    parser.add_argument('--cache', default=str(llm.DEFAULT_CACHE))
    parser.add_argument('--n-posts', type=int, default=0)
    parser.add_argument('--n-comments', type=int, default=0)
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--concurrency', type=int, default=32)
    parser.add_argument('--budget-usd', type=float, default=8.0)
    parser.add_argument('--splits', default='train,dev,test')
    parser.add_argument('--max-attempts', type=int, default=2)
    parser.add_argument('--strong-frac', type=float, default=0.10)
    parser.add_argument('--cheap-models', default=','.join(DEFAULT_CHEAP))
    parser.add_argument('--strong-models', default=','.join(DEFAULT_STRONG))
    parser.add_argument('--heldout-models', default=','.join(DEFAULT_HELDOUT))
    parser.add_argument('--dry-run', action='store_true')
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    args.cheap = parse_models(args.cheap_models)
    args.strong = parse_models(args.strong_models)
    args.heldout = parse_models(args.heldout_models)
    if args.concurrency < 1:
        raise SystemExit('--concurrency must be positive')
    if args.max_attempts < 1:
        raise SystemExit('--max-attempts must be positive')
    if not 0.0 <= args.strong_frac <= 1.0:
        raise SystemExit('--strong-frac must be within 0..1')
    if args.n_posts < 0 or args.n_comments < 0:
        raise SystemExit('--n-posts and --n-comments must not be negative')
    if 'test' in parse_splits(args.splits) and not args.heldout:
        raise SystemExit('test rows need --heldout-models, so eval drafts never come from train')
    if args.dry_run:
        return dry_run(args)
    if args.n_posts + args.n_comments < 1:
        raise SystemExit('set --n-posts and/or --n-comments, or use --dry-run')
    return generate(args)


if __name__ == '__main__':
    sys.exit(main())
