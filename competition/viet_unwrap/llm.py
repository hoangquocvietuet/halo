"""OpenAI-compatible chat client for synthetic-data generation: stdlib only.

Env config (never printed or written): LLM_BASE_URL, LLM_API_KEY, LLM_MODEL, LLM_EXTRA_JSON,
LLM_TIMEOUT. Every successful call is cached on disk keyed by sha1(model + extra body + roles +
prompts), so a rerun skips paid work; retries use exponential backoff and a per-run USD budget
stops new calls. When the provider reports usage.cost, that cost wins over the price estimate.
"""
import hashlib
import json
import os
import random
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from urllib.parse import urlparse

DEFAULT_BASE_URL = 'https://openrouter.ai/api/v1'
DEFAULT_CACHE = Path(__file__).resolve().parent / 'data' / 'llm-cache.jsonl'
RETRY_STATUS = {408, 409, 425, 429, 500, 502, 503, 504}
MAX_BACKOFF = 60.0


class LLMError(RuntimeError):
    """A request that failed after retries, or a malformed response."""


class BudgetExceeded(LLMError):
    """The run's USD budget is spent; no new request may start."""


class _Retryable(Exception):
    """An internal signal for an empty completion that is worth retrying."""


def _env_float(name, default):
    try:
        return float(os.environ[name])
    except (KeyError, ValueError):
        return default


class Budget:
    """Spend tracker for one run; prices are USD per 1M tokens."""

    def __init__(self, usd=None, price_in=0.0, price_out=0.0):
        self.usd = None if usd is None else float(usd)
        self.price_in = float(price_in or 0.0)
        self.price_out = float(price_out or 0.0)
        self.spent_usd = 0.0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self._lock = threading.Lock()

    def add(self, usage):
        prompt = int(usage.get('prompt_tokens') or 0)
        completion = int(usage.get('completion_tokens') or 0)
        reported = usage.get('cost')
        if isinstance(reported, (int, float)) and not isinstance(reported, bool):
            cost = float(reported)
        else:
            cost = (prompt * self.price_in + completion * self.price_out) / 1_000_000
        with self._lock:
            self.prompt_tokens += prompt
            self.completion_tokens += completion
            self.spent_usd += cost
        return cost

    @property
    def exhausted(self):
        return self.usd is not None and self.spent_usd >= self.usd

    def check(self):
        if self.exhausted:
            raise BudgetExceeded(
                f'budget ${self.usd:.4f} reached, spent ${self.spent_usd:.4f}')


def _cache_key(model, messages, extra_key=''):
    digest = hashlib.sha1()
    digest.update(model.encode('utf-8'))
    for message in messages:
        digest.update(b'\x00')
        digest.update(str(message.get('role', '')).encode('utf-8'))
        digest.update(b':')
        digest.update(str(message.get('content', '')).encode('utf-8'))
    if extra_key:
        digest.update(b'\x00extra:')
        digest.update(extra_key.encode('utf-8'))
    return digest.hexdigest()


def _extra_body(raw):
    """Parsed LLM_EXTRA_JSON and its canonical cache-key form; empty is allowed."""
    raw = (raw or '').strip()
    if not raw:
        return {}, ''
    try:
        extra = json.loads(raw)
    except ValueError as exc:
        raise LLMError(f'LLM_EXTRA_JSON is not valid JSON: {exc}') from None
    if not isinstance(extra, dict):
        raise LLMError('LLM_EXTRA_JSON must be a JSON object')
    canonical = json.dumps(extra, sort_keys=True, separators=(',', ':'), ensure_ascii=False)
    return extra, canonical


def _usage(data, messages, text):
    usage = data.get('usage') or {}
    prompt = usage.get('prompt_tokens', usage.get('input_tokens'))
    completion = usage.get('completion_tokens', usage.get('output_tokens'))
    if not isinstance(prompt, int):
        prompt = max(1, (len(''.join(str(m.get('content', '')) for m in messages)) + 2) // 3)
    if not isinstance(completion, int):
        completion = max(1, (len(text) + 2) // 3)
    out = {'prompt_tokens': prompt, 'completion_tokens': completion}
    reported = usage.get('cost')
    if isinstance(reported, (int, float)) and not isinstance(reported, bool):
        out['cost'] = float(reported)
    return out


def _backoff(attempt, retry_after=None):
    if retry_after:
        try:
            return min(MAX_BACKOFF, max(0.0, float(retry_after)))
        except (TypeError, ValueError):
            pass
    return min(MAX_BACKOFF, 2.0 ** attempt) * (0.8 + 0.4 * random.random())


class Client:
    """Thread-safe client for one model/endpoint; share it across worker threads."""

    def __init__(self, *, model=None, base_url=None, api_key=None, cache_path=DEFAULT_CACHE,
                 budget_usd=None, price_in=0.0, price_out=0.0, timeout=None, max_retries=5):
        self.base_url = (base_url or os.environ.get('LLM_BASE_URL') or DEFAULT_BASE_URL).rstrip('/')
        self.api_key = api_key if api_key is not None else os.environ.get('LLM_API_KEY', '')
        self.model = model or os.environ.get('LLM_MODEL', '')
        self.extra, self.extra_key = _extra_body(os.environ.get('LLM_EXTRA_JSON', ''))
        self.cache_path = Path(cache_path) if cache_path else None
        self.budget = Budget(budget_usd, price_in, price_out)
        self.timeout = float(timeout if timeout is not None else _env_float('LLM_TIMEOUT', 120.0))
        self.max_retries = max(0, int(max_retries))
        self.calls = 0
        self.hits = 0
        self.cache_errors = 0
        self._cache = {} if self.cache_path is not None else None
        self._lock = threading.Lock()
        self._load_cache()

    def _load_cache(self):
        if self.cache_path is None or not self.cache_path.exists():
            return
        with self.cache_path.open(encoding='utf-8') as handle:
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
                    self._cache[key] = {'text': row['text'], 'usage': row.get('usage') or {}}

    def _append_cache(self, key, text, usage):
        if self.cache_path is None:
            return
        line = json.dumps({'key': key, 'text': text, 'usage': usage}, ensure_ascii=False)
        try:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            with self.cache_path.open('a', encoding='utf-8') as handle:
                handle.write(line + '\n')
        except OSError:
            # The cache is an optimization; a read-only cache must not kill paid work.
            self.cache_errors += 1

    @property
    def service(self):
        host = urlparse(self.base_url).netloc or self.base_url
        host = host.rsplit('@', 1)[-1]
        return host.split(':')[0] or 'local'

    def generator(self, model=None):
        return f'{self.service}: {model or self.model}'

    def chat(self, messages, *, model=None, temperature=0.7, max_tokens=1024, seed=None):
        """Return (text, usage). Cached replies are free; otherwise the budget is checked first."""
        model = model or self.model
        if not model:
            raise LLMError('no model: set LLM_MODEL or pass model=')
        key = _cache_key(model, messages, self.extra_key)
        if self._cache is not None:
            with self._lock:
                hit = self._cache.get(key)
            if hit is not None:
                with self._lock:
                    self.hits += 1
                return hit['text'], dict(hit['usage'])
        self.budget.check()
        payload = {
            'model': model,
            'messages': messages,
            'temperature': float(temperature),
            'max_tokens': int(max_tokens),
            'stream': False,
        }
        if seed is not None:
            payload['seed'] = int(seed)
        payload.update(self.extra)
        text, usage = self._post(payload)
        with self._lock:
            self.calls += 1
        self.budget.add(usage)
        if self._cache is not None:
            with self._lock:
                self._cache[key] = {'text': text, 'usage': usage}
                self._append_cache(key, text, usage)
        return text, usage

    def _post(self, payload):
        url = self.base_url + '/chat/completions'
        body = json.dumps(payload, ensure_ascii=False).encode('utf-8')
        headers = {'Content-Type': 'application/json'}
        if self.api_key:
            headers['Authorization'] = 'Bearer ' + self.api_key
        last = None
        for attempt in range(self.max_retries + 1):
            self.budget.check()
            retry_after = None
            try:
                request = urllib.request.Request(url, data=body, headers=headers, method='POST')
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    raw = response.read()
                data = json.loads(raw.decode('utf-8'))
                choices = data.get('choices') or []
                text = ((choices[0].get('message') or {}).get('content') or '').strip() if choices else ''
                if not text:
                    raise _Retryable('empty completion')
                return text, _usage(data, payload['messages'], text)
            except _Retryable as exc:
                last = LLMError(str(exc))
            except urllib.error.HTTPError as exc:
                detail = exc.read(400).decode('utf-8', 'replace')
                last = LLMError(f'HTTP {exc.code}: {detail}')
                if exc.code not in RETRY_STATUS:
                    raise last
                retry_after = exc.headers.get('Retry-After') if exc.headers else None
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                last = LLMError(f'network error: {exc}')
            except ValueError as exc:
                last = LLMError(f'bad response: {exc}')
            if attempt >= self.max_retries:
                break
            time.sleep(_backoff(attempt, retry_after))
        raise last if last is not None else LLMError('request failed')


_default_client = None
_default_lock = threading.Lock()


def chat(messages, *, model=None, temperature=0.7, max_tokens=1024, seed=None):
    """Module-level convenience wrapper around one env-configured Client."""
    global _default_client
    if _default_client is None:
        with _default_lock:
            if _default_client is None:
                _default_client = Client()
    return _default_client.chat(
        messages, model=model, temperature=temperature, max_tokens=max_tokens, seed=seed)
