#!/usr/bin/env python3
"""Mine LLM-vs-human Vietnamese writing patterns for the natural-rewrite research.

CLI:
    python3 research/natural/mine_patterns.py \
        --texts research/natural/llm-texts.jsonl \
        --prompts research/natural/prompts.jsonl \
        --splits dsel,engine,deval \
        --out-json research/natural/patterns.json \
        --out-md research/natural/patterns.md

Streams llm-texts.jsonl and prompts.jsonl, uses only the requested splits
(dsel, engine, deval; dev and holdout are refused), and writes:

  patterns.json  Fightin' Words n-gram markers, skeletons and document features.
  patterns.md    numbered review tables for the owner.

Flags: --length-match downsamples within each register and syllable-length bin;
--count tokens runs Fightin' Words on token counts instead of document counts.

Conventions: an n-gram is a sequence of syllables with punctuation kept as
separate tokens; the default mines document frequencies, --count tokens mines
token counts. Paragraphs are non-empty lines. Features ending in _per_100 are
rates per 100 syllables; n-gram rates are per 1000 syllables. The output is
deterministic for the same inputs.
"""
import argparse
import bisect
import json
import math
import random
import re
import statistics
import sys
import time
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT))
import common  # noqa: E402

ALLOWED_SPLITS = ('dsel', 'engine', 'deval')
ALPHA0 = 1000.0
NGRAM_ORDERS = (1, 2, 3, 4)
SKELETON_ORDERS = (3, 4, 5, 6)
Z_MIN = 3.0
GEN_Z = 1.96
MIN_DF = 20
MIN_DF_SKELETON = 30
TOP_NGRAM = 400
TOP_HUMAN_NGRAM = 200
TOP_SKELETON = 200
MD_HUMAN_NGRAM = 60
CONTEXT_TOKENS = 12
FUNCTION_WORDS = 300
TOPIC_MIN_REGISTERS = 3
LENGTH_SEED = 0
RATE_SCALE = 1000.0
LENGTH_BINS = ((0, 30), (30, 60), (60, 120), (120, 250), (250, None))
ABBREV = frozenset({'ko', 'k', 'kh', 'đc', 'dc', 'vs', 'mn', 'ae', 'j', 'r', 'ng', 'cx', 'bt', 'hok'})
PARTICLES = frozenset({'nhé', 'nha', 'nhỉ', 'à', 'á', 'ạ', 'đấy', 'thôi', 'luôn',
                       'ha', 'hen', 'nè', 'mà', 'chứ'})
PRONOUNS = (
    ('minh', ('mình',)),
    ('toi', ('tôi',)),
    ('to', ('tớ',)),
    ('tui', ('tui',)),
    ('em', ('em',)),
    ('anh', ('anh',)),
    ('chi', ('chị',)),
    ('ban', ('bạn',)),
    ('cac_ban', ('các', 'bạn')),
    ('chung_ta', ('chúng', 'ta')),
    ('ta', ('ta',)),
    ('moi_nguoi', ('mọi', 'người')),
)
ADDRESS_OPENERS = (
    ('xin', 'chào'), ('chào',), ('hi',), ('hello',), ('mọi', 'người'),
    ('các', 'bạn'), ('cả', 'nhà'), ('ae',), ('mn',), ('mng',), ('bạn',),
    ('anh', 'chị', 'em'),
)
CTA_CUES = ('hãy', 'nhớ', 'thử', 'comment', 'cmt', 'chia sẻ', 'đăng ký', 'inbox',
            'ib', 'liên hệ', 'cho mình biết', 'cho em biết', 'bạn nghĩ',
            'mọi người nghĩ', 'like', 'share', 'ghé', 'xem thêm')
CTA_RE = re.compile(
    r'(?<!\w)(?:' + '|'.join(re.escape(cue) for cue in sorted(CTA_CUES, key=len, reverse=True)) + r')(?!\w)',
    re.I,
)
SUMMARY_RE = re.compile(r'(?<!\w)(?:tóm lại|nhìn chung|nói chung|tổng kết)(?!\w)', re.I)
LATIN = re.compile(r'^[A-Za-z]+$')
TOKEN = re.compile(r'[^\W\d_]+|[^\w\s]+', re.UNICODE)
REPEAT = re.compile(r'([^\W\d_])\1{2,}', re.UNICODE)
EMOJI = re.compile('[\U0001F000-\U0001FAFF\u2600-\u27BF\u2B00-\u2BFF]')
DASH_HYPHEN = re.compile(r'(?<=\s)-(?=\s)')


def tick_factory():
    """A timer printer shared by the stages of one run."""
    start = time.perf_counter()

    def tick(message):
        print('[mine_patterns] ' + message + f' ({time.perf_counter() - start:.1f}s)', flush=True)

    return tick


def tokenize(text):
    """Lowercased NFC tokens: letter runs, plus punctuation runs as single tokens."""
    return [match.group(0).lower() for match in TOKEN.finditer(common.nfc(text))]


def is_punct(token):
    """True when the token carries no letter or digit (a punctuation or emoji run)."""
    return not any(char.isalnum() for char in token)


def ngram_keys(tokens, n):
    for i in range(len(tokens) - n + 1):
        yield ' '.join(tokens[i:i + n])


def _z_value(ya, na, yb, nb):
    """Fightin' Words log-odds z with an informative Dirichlet prior.

    ya/yb are document frequencies, na/nb document counts. A term present in
    every document would zero its denominator, so it is clamped to one document.
    """
    total = na + nb
    prior = ALPHA0 * (ya + yb) / total
    a = ya + prior
    b = yb + prior
    da = max(na + ALPHA0 - a, 1.0)
    db = max(nb + ALPHA0 - b, 1.0)
    delta = math.log(a / da) - math.log(b / db)
    variance = 1.0 / a + 1.0 / b
    return delta / math.sqrt(variance)


def _sign(value):
    return (value > 1e-9) - (value < -1e-9)


def load_docs(texts_path, prompts_path, splits):
    """LLM texts and deduped human texts for the requested splits, streamed then kept as strings."""
    chosen = set(splits)
    humans = {}
    for row in common.load_jsonl(prompts_path):
        if row.get('split') not in chosen:
            continue
        text = (row.get('human_text') or '').strip()
        if not text:
            continue
        human_id = row.get('human_id') or row.get('id') or ''
        if human_id and human_id not in humans:
            humans[human_id] = {'text': text, 'register': row.get('register') or ''}
    llm_docs = []
    for row in common.load_jsonl(texts_path):
        if row.get('split') not in chosen:
            continue
        text = (row.get('text') or '').strip()
        if not text:
            continue
        llm_docs.append({
            'text': text,
            'register': row.get('register') or '',
            'generator': row.get('generator') or 'unknown',
        })
        human_id = row.get('human_id') or ''
        human_text = (row.get('human_text') or '').strip()
        if human_id and human_text and human_id not in humans:
            humans[human_id] = {'text': human_text, 'register': row.get('register') or ''}
    human_docs = [{'text': item['text'], 'register': item['register']} for item in humans.values()]
    return llm_docs, human_docs


def syllable_count(text):
    return sum(1 for token in tokenize(text) if not is_punct(token))


def annotate_syllables(docs):
    """Store each document's syllable count once, for length bins and rate denominators."""
    for doc in docs:
        doc['syllables'] = syllable_count(doc['text'])
    return sum(doc['syllables'] for doc in docs)


def length_bin(count):
    for index, (low, high) in enumerate(LENGTH_BINS):
        if count >= low and (high is None or count < high):
            return index
    return len(LENGTH_BINS) - 1


def length_match(llm_docs, human_docs, seed=LENGTH_SEED):
    """Per register and length bin, keep the smaller side's count on both sides."""
    rng = random.Random(seed)
    llm_by_register = defaultdict(list)
    human_by_register = defaultdict(list)
    for doc in llm_docs:
        llm_by_register[doc['register']].append(doc)
    for doc in human_docs:
        human_by_register[doc['register']].append(doc)
    matched_llm = []
    matched_human = []
    report = []
    for reg in sorted(set(llm_by_register) | set(human_by_register)):
        llm_bins = defaultdict(list)
        human_bins = defaultdict(list)
        for doc in llm_by_register.get(reg, []):
            llm_bins[length_bin(doc['syllables'])].append(doc)
        for doc in human_by_register.get(reg, []):
            human_bins[length_bin(doc['syllables'])].append(doc)
        kept_llm = []
        kept_human = []
        for index in range(len(LENGTH_BINS)):
            llm_bin = llm_bins.get(index, [])
            human_bin = human_bins.get(index, [])
            size = min(len(llm_bin), len(human_bin))
            if size <= 0:
                continue
            kept_llm.extend(rng.sample(llm_bin, size))
            kept_human.extend(rng.sample(human_bin, size))
        report.append((reg, len(llm_by_register.get(reg, [])),
                       len(human_by_register.get(reg, [])), len(kept_llm)))
        matched_llm.extend(kept_llm)
        matched_human.extend(kept_human)
    return matched_llm, matched_human, report


def _update_counts(docs, df_counter, count_counter, n, freq=None, punct=None):
    """Fill document frequencies and optional token counts; return the n-gram token total."""
    total = 0
    for doc in docs:
        tokens = tokenize(doc['text'])
        total += max(0, len(tokens) - n + 1)
        if count_counter is None:
            df_counter.update(set(ngram_keys(tokens, n)))
        else:
            counts = Counter(ngram_keys(tokens, n))
            df_counter.update(counts.keys())
            count_counter.update(counts)
        if freq is None:
            continue
        for token in tokens:
            if is_punct(token):
                if punct is not None:
                    punct.add(token)
            else:
                freq[token] += 1
    return total


def count_pooled(llm_docs, human_docs, n, mode, freq=None, punct=None):
    """Document frequencies always; token counts too when Fightin' Words runs on tokens."""
    llm_df = Counter()
    human_df = Counter()
    llm_tok = Counter() if mode == 'tokens' else None
    human_tok = Counter() if mode == 'tokens' else None
    llm_units = _update_counts(llm_docs, llm_df, llm_tok, n, freq=freq, punct=punct)
    human_units = _update_counts(human_docs, human_df, human_tok, n, freq=freq, punct=punct)
    return llm_df, human_df, llm_tok, human_tok, llm_units, human_units


def _update_skeleton_counts(docs, df_counter, token_counter, n, function_words):
    total = 0
    for doc in docs:
        _, units = skeleton_units(doc['text'], n, function_words)
        total += len(units)
        if token_counter is None:
            df_counter.update({key for key, _, _ in units})
        else:
            counts = Counter(key for key, _, _ in units)
            df_counter.update(counts.keys())
            token_counter.update(counts)
    return total


def count_skeletons(llm_docs, human_docs, n, function_words, mode):
    llm_df = Counter()
    human_df = Counter()
    llm_tok = Counter() if mode == 'tokens' else None
    human_tok = Counter() if mode == 'tokens' else None
    llm_units = _update_skeleton_counts(llm_docs, llm_df, llm_tok, n, function_words)
    human_units = _update_skeleton_counts(human_docs, human_df, human_tok, n, function_words)
    return llm_df, human_df, llm_tok, human_tok, llm_units, human_units


def fightin_candidates(llm_counts, human_counts, df_llm, df_human, n_llm, n_human):
    """Pooled z from the chosen counts; df floors stay on document frequencies."""
    llm_marks = {}
    human_marks = {}
    for term, ya in llm_counts.items():
        if df_llm.get(term, 0) < MIN_DF:
            continue
        yb = human_counts.get(term, 0)
        z = _z_value(ya, n_llm, yb, n_human)
        if z >= Z_MIN:
            llm_marks[term] = z
    for term, yb in human_counts.items():
        if df_human.get(term, 0) < MIN_DF:
            continue
        ya = llm_counts.get(term, 0)
        z = _z_value(ya, n_llm, yb, n_human)
        if z <= -Z_MIN:
            human_marks[term] = z
    return llm_marks, human_marks


def context_at(tokens, start, end, limit=CONTEXT_TOKENS):
    """At most `limit` raw tokens around a match span."""
    span = end - start
    if span >= limit:
        return ' '.join(tokens[start:start + limit])
    extra = limit - span
    low = max(0, start - extra // 2)
    high = min(len(tokens), low + limit)
    low = max(0, high - limit)
    return ' '.join(tokens[low:high])


def ngram_units(text, n):
    tokens = tokenize(text)
    units = []
    for i in range(len(tokens) - n + 1):
        units.append((' '.join(tokens[i:i + n]), i, i + n))
    return tokens, units


def skeleton_items(tokens, function_words):
    """(mapped token, raw start, raw end) with content runs collapsed to one '_'."""
    items = []
    for i, token in enumerate(tokens):
        mapped = token if (token in function_words or is_punct(token)) else '_'
        if mapped == '_' and items and items[-1][0] == '_':
            items[-1] = ('_', items[-1][1], i + 1)
            continue
        items.append((mapped, i, i + 1))
    return items


def skeleton_units(text, n, function_words):
    tokens = tokenize(text)
    items = skeleton_items(tokens, function_words)
    units = []
    for i in range(len(items) - n + 1):
        window = items[i:i + n]
        key = ' '.join(item[0] for item in window)
        units.append((key, window[0][1], window[-1][2]))
    return tokens, units


def collect_stats(llm_docs, human_docs, cand_terms, unit_fn, mode, syllables_llm, syllables_human):
    """Counts, rates and first contexts for candidate terms, under the chosen count mode."""
    token_mode = mode == 'tokens'
    gen_counts = defaultdict(Counter)
    reg_llm = defaultdict(Counter)
    reg_hum = defaultdict(Counter)
    gen_docs = Counter()
    reg_docs_llm = Counter()
    reg_docs_hum = Counter()
    reg_units_llm = Counter()
    reg_units_hum = Counter()
    llm_df = Counter()
    llm_tok = Counter()
    hum_df = Counter()
    hum_tok = Counter()
    ctx_llm = {}
    ctx_hum = {}
    for doc in llm_docs:
        tokens, units = unit_fn(doc['text'])
        gen = doc['generator']
        reg = doc['register']
        gen_docs[gen] += 1
        reg_docs_llm[reg] += 1
        reg_units_llm[reg] += len(units)
        counts = Counter()
        first = {}
        for key, start, end in units:
            if key in cand_terms:
                counts[key] += 1
                if key not in first:
                    first[key] = (start, end)
        gen_counter = gen_counts[gen]
        reg_counter = reg_llm[reg]
        for key, occurrences in counts.items():
            llm_df[key] += 1
            llm_tok[key] += occurrences
            # Stability stays df-based: one model repeating a phrase cannot fake agreement.
            gen_counter[key] += 1
            if token_mode:
                reg_counter[key] += occurrences
            else:
                reg_counter[key] += 1
        for key, (start, end) in first.items():
            if key not in ctx_llm:
                ctx_llm[key] = context_at(tokens, start, end)
    for doc in human_docs:
        tokens, units = unit_fn(doc['text'])
        reg = doc['register']
        reg_docs_hum[reg] += 1
        reg_units_hum[reg] += len(units)
        counts = Counter()
        first = {}
        for key, start, end in units:
            if key in cand_terms:
                counts[key] += 1
                if key not in first:
                    first[key] = (start, end)
        reg_counter = reg_hum[reg]
        for key, occurrences in counts.items():
            hum_df[key] += 1
            hum_tok[key] += occurrences
            if token_mode:
                reg_counter[key] += occurrences
            else:
                reg_counter[key] += 1
        for key, (start, end) in first.items():
            if key not in ctx_hum:
                ctx_hum[key] = context_at(tokens, start, end)
    return {
        'mode': mode,
        'gen_counts': gen_counts,
        'gen_docs': gen_docs,
        'reg_llm': reg_llm,
        'reg_hum': reg_hum,
        'reg_docs_llm': reg_docs_llm,
        'reg_docs_hum': reg_docs_hum,
        'reg_units_llm': reg_units_llm,
        'reg_units_hum': reg_units_hum,
        'llm_df': llm_df,
        'llm_tok': llm_tok,
        'hum_df': hum_df,
        'hum_tok': hum_tok,
        'n_human': len(human_docs),
        'syllables_llm': syllables_llm,
        'syllables_human': syllables_human,
        'generators': sorted(gen_docs),
        'registers': sorted(set(reg_docs_llm) | set(reg_docs_hum)),
        'ctx_llm': ctx_llm,
        'ctx_hum': ctx_hum,
    }


def gen_agree(term, stats, direction):
    """Generators whose own text-vs-all-humans df z passes the 1.96 threshold on the right side.

    Stability stays document-frequency based even when pooled z runs on token counts: a
    generator repeating a phrase many times must not fake cross-model agreement.
    """
    agree = 0
    yb = stats['hum_df'].get(term, 0)
    n_human = stats['n_human']
    for gen in stats['generators']:
        n_llm = stats['gen_docs'].get(gen, 0)
        if n_llm <= 0:
            continue
        ya = stats['gen_counts'][gen].get(term, 0)
        if ya == 0 and yb == 0:
            continue
        z = _z_value(ya, n_llm, yb, n_human)
        if direction > 0:
            if z >= GEN_Z:
                agree += 1
        elif z <= -GEN_Z:
            agree += 1
    return agree


def register_spread(term, stats):
    spread = 0
    for reg in stats['registers']:
        if stats['reg_llm'][reg].get(term, 0) or stats['reg_hum'][reg].get(term, 0):
            spread += 1
    return spread


def z_by_register(term, stats):
    out = {}
    token_mode = stats['mode'] == 'tokens'
    for reg in stats['registers']:
        if token_mode:
            n_llm = stats['reg_units_llm'].get(reg, 0)
            n_human = stats['reg_units_hum'].get(reg, 0)
        else:
            n_llm = stats['reg_docs_llm'].get(reg, 0)
            n_human = stats['reg_docs_hum'].get(reg, 0)
        if n_llm <= 0 or n_human <= 0:
            continue
        ya = stats['reg_llm'][reg].get(term, 0)
        yb = stats['reg_hum'][reg].get(term, 0)
        if ya == 0 and yb == 0:
            continue
        out[reg] = _z_value(ya, n_llm, yb, n_human)
    return out


def make_entry(term, n, z, agree, stats):
    return {
        'ngram': term,
        'n': int(n),
        'z': round(float(z), 4),
        'z_by_register': {reg: round(float(value), 4)
                          for reg, value in z_by_register(term, stats).items()},
        'gens_agree': int(agree),
        'df_llm': int(stats['llm_df'].get(term, 0)),
        'df_human': int(stats['hum_df'].get(term, 0)),
        'rate_llm': round(RATE_SCALE * stats['llm_tok'].get(term, 0)
                          / max(stats['syllables_llm'], 1), 3),
        'rate_human': round(RATE_SCALE * stats['hum_tok'].get(term, 0)
                            / max(stats['syllables_human'], 1), 3),
    }


def mine_ngram_order(llm_docs, human_docs, n, generators, mode, syllables_llm, syllables_human,
                     freq=None, punct=None):
    llm_df, human_df, llm_tok, human_tok, llm_units, human_units = count_pooled(
        llm_docs, human_docs, n, mode, freq=freq, punct=punct)
    if mode == 'tokens':
        llm_counts, human_counts = llm_tok, human_tok
        n_llm, n_human = llm_units, human_units
    else:
        llm_counts, human_counts = llm_df, human_df
        n_llm, n_human = len(llm_docs), len(human_docs)
    llm_marks, human_marks = fightin_candidates(
        llm_counts, human_counts, llm_df, human_df, n_llm, n_human)
    del llm_counts, human_counts, llm_tok, human_tok, llm_df, human_df
    terms = set(llm_marks)
    terms.update(human_marks)
    llm_out, human_out = [], []
    empty = {'llm': {}, 'hum': {}}
    if not terms:
        return llm_out, human_out, empty
    stats = collect_stats(llm_docs, human_docs, terms, lambda text: ngram_units(text, n),
                          mode, syllables_llm, syllables_human)
    need = max(0, len(generators) - 1)
    for term, z in llm_marks.items():
        if all(is_punct(part) for part in term.split(' ')):
            continue
        if n == 1 and register_spread(term, stats) < TOPIC_MIN_REGISTERS:
            continue
        agree = gen_agree(term, stats, 1)
        if agree < need:
            continue
        llm_out.append(make_entry(term, n, z, agree, stats))
    for term, z in human_marks.items():
        if all(is_punct(part) for part in term.split(' ')):
            continue
        if n == 1 and register_spread(term, stats) < TOPIC_MIN_REGISTERS:
            continue
        agree = gen_agree(term, stats, -1)
        if agree < need:
            continue
        human_out.append(make_entry(term, n, z, agree, stats))
    return llm_out, human_out, {'llm': stats['ctx_llm'], 'hum': stats['ctx_hum']}


def build_function_words(freq, punct):
    ranked = sorted(freq.items(), key=lambda item: (-item[1], item[0]))[:FUNCTION_WORDS]
    words = {word for word, _ in ranked}
    words.update(punct)
    return words


def mine_skeletons(llm_docs, human_docs, function_words, generators, contexts, mode,
                   syllables_llm, syllables_human):
    n_llm = len(llm_docs)
    n_human = len(human_docs)
    need = max(0, len(generators) - 1)
    out = []
    for n in SKELETON_ORDERS:
        llm_df, human_df, llm_tok, human_tok, llm_units, human_units = count_skeletons(
            llm_docs, human_docs, n, function_words, mode)
        if mode == 'tokens':
            llm_counts, human_counts = llm_tok, human_tok
            total_llm, total_human = llm_units, human_units
        else:
            llm_counts, human_counts = llm_df, human_df
            total_llm, total_human = n_llm, n_human
        candidates = {}
        for term, ya in llm_counts.items():
            if llm_df.get(term, 0) < MIN_DF_SKELETON:
                continue
            yb = human_counts.get(term, 0)
            z = _z_value(ya, total_llm, yb, total_human)
            if z >= Z_MIN:
                candidates[term] = z
        del llm_counts, human_counts, llm_tok, human_tok, llm_df, human_df
        if not candidates:
            continue
        stats = collect_stats(
            llm_docs, human_docs, set(candidates),
            lambda text: skeleton_units(text, n, function_words),
            mode, syllables_llm, syllables_human,
        )
        contexts['llm'].update(stats['ctx_llm'])
        contexts['hum'].update(stats['ctx_hum'])
        for term, z in candidates.items():
            parts = term.split(' ')
            if all(part == '_' for part in parts):
                continue
            if all(part != '_' and is_punct(part) for part in parts):
                continue
            agree = gen_agree(term, stats, 1)
            if agree < need:
                continue
            entry = make_entry(term, n, z, agree, stats)
            entry['skeleton'] = term
            out.append(entry)
    out.sort(key=lambda entry: (-entry['z'], -entry['df_llm'], entry['skeleton']))
    return out[:TOP_SKELETON]


def fold_letters(token):
    """A token with diacritics stripped, so 'quáaa' exposes its repeated a run."""
    decomposed = unicodedata.normalize('NFD', token.lower())
    return ''.join(char for char in decomposed if not unicodedata.combining(char))


def count_phrase(tokens, phrase):
    length = len(phrase)
    if length == 1:
        target = phrase[0]
        return sum(1 for token in tokens if token == target)
    count = 0
    for i in range(len(tokens) - length + 1):
        if tuple(tokens[i:i + length]) == phrase:
            count += 1
    return count


def opens_address(tokens):
    for opener in ADDRESS_OPENERS:
        size = len(opener)
        if len(tokens) >= size and tuple(tokens[:size]) == opener:
            return True
    return False


def closes_cta(sentence):
    value = sentence.strip()
    return value.endswith('?') or bool(CTA_RE.search(value))


def build_features(text):
    raw_text = common.nfc(text)
    tokens = tokenize(raw_text)
    syllables = [token for token in tokens if not is_punct(token)]
    n_syllables = len(syllables)
    per_100 = 100.0 / max(n_syllables, 1)
    sentences = common.split_sentences(raw_text) or [raw_text.strip()]
    sentence_tokens = []
    for sentence in sentences:
        sentence_tokens.append([token for token in tokenize(sentence) if not is_punct(token)])
    n_sentences = float(max(len(sentences), 1))
    lengths = [len(item) for item in sentence_tokens]
    lines = [line.strip() for line in raw_text.split('\n') if line.strip()]
    n_lines = float(max(len(lines), 1))
    bullets = sum(1 for line in lines if common.BULLET.match(line))
    dashes = (raw_text.count('\u2014') + raw_text.count('\u2013')
              + raw_text.count('\u2212') + len(DASH_HYPHEN.findall(raw_text)))
    latin = sum(1 for token in syllables
                if len(token) >= 2 and LATIN.match(token) and token not in ABBREV)
    abbreviations = sum(1 for token in syllables if token in ABBREV)
    repeats = sum(1 for token in syllables if REPEAT.search(fold_letters(token)))
    particles = sum(1 for item in sentence_tokens if item and item[-1] in PARTICLES)
    features = {
        'sent_len_mean': sum(lengths) / n_sentences,
        'sent_len_sd': statistics.pstdev(lengths) if len(lengths) > 1 else 0.0,
        'sents_per_para': len(sentences) / n_lines,
        'para_count': float(len(lines)),
        'commas_per_sent': raw_text.count(',') / n_sentences,
        'colons_per_sent': raw_text.count(':') / n_sentences,
        'semicolons_per_sent': raw_text.count(';') / n_sentences,
        'dashes_per_sent': dashes / n_sentences,
        'bullet_line_rate': bullets / n_lines,
        'qmark_per_sent': raw_text.count('?') / n_sentences,
        'exclaim_per_sent': raw_text.count('!') / n_sentences,
        'emoji_per_100': len(EMOJI.findall(raw_text)) * per_100,
        'latin_per_100': latin * per_100,
        'abbrev_per_100': abbreviations * per_100,
        'repeat_letter_per_100': repeats * per_100,
        'particle_per_100': particles * per_100,
    }
    for name, phrase in PRONOUNS:
        features['pron_' + name + '_per_100'] = count_phrase(syllables, phrase) * per_100
    first_tokens = sentence_tokens[0][:6] if sentence_tokens else []
    features['opens_address'] = 1.0 if opens_address(first_tokens) else 0.0
    features['closes_cta'] = 1.0 if closes_cta(sentences[-1] if sentences else '') else 0.0
    features['summary_opener'] = 1.0 if SUMMARY_RE.search(' '.join(sentences[:2])) else 0.0
    return features


def cliffs_delta(a_values, b_values):
    """P(a > b) - P(a < b) over the two samples, ties contributing zero."""
    if not a_values or not b_values:
        return 0.0
    ordered = sorted(b_values)
    size = len(ordered)
    total = len(a_values) * size
    score = 0
    for value in a_values:
        lower = bisect.bisect_left(ordered, value)
        upper = bisect.bisect_right(ordered, value)
        score += lower - (size - upper)
    return score / total


def feature_report(llm_docs, human_docs, generators):
    llm_values = [build_features(doc['text']) for doc in llm_docs]
    human_values = [build_features(doc['text']) for doc in human_docs]
    names = list(llm_values[0])
    llm_by_register = defaultdict(list)
    human_by_register = defaultdict(list)
    llm_by_generator = defaultdict(list)
    for values, doc in zip(llm_values, llm_docs):
        llm_by_register[doc['register']].append(values)
        llm_by_generator[doc['generator']].append(values)
    for values, doc in zip(human_values, human_docs):
        human_by_register[doc['register']].append(values)
    registers = sorted(set(llm_by_register) | set(human_by_register))
    rows = []
    for name in names:
        pooled_a = [values[name] for values in llm_values]
        pooled_b = [values[name] for values in human_values]
        delta = cliffs_delta(pooled_a, pooled_b)
        by_register = {}
        for reg in registers:
            reg_a = [values[name] for values in llm_by_register.get(reg, [])]
            reg_b = [values[name] for values in human_by_register.get(reg, [])]
            if reg_a and reg_b:
                by_register[reg] = cliffs_delta(reg_a, reg_b)
        pooled_sign = _sign(delta)
        agree = 0
        for gen in generators:
            gen_a = [values[name] for values in llm_by_generator.get(gen, [])]
            if gen_a and _sign(cliffs_delta(gen_a, pooled_b)) == pooled_sign:
                agree += 1
        rows.append({
            'name': name,
            'llm_median': round(statistics.median(pooled_a), 4),
            'human_median': round(statistics.median(pooled_b), 4),
            'cliffs_delta': round(delta, 4),
            'by_register': {reg: round(value, 4) for reg, value in by_register.items()},
            'gens_agree': agree,
        })
    rows.sort(key=lambda row: (-abs(row['cliffs_delta']), row['name']))
    return rows


def esc(value):
    return str(value).replace('|', '\\|').replace('\n', ' ')


def render_md(payload, contexts, stats_line):
    lines = []
    add = lines.append
    add('# Mined LLM-vs-human Vietnamese patterns')
    add('')
    add('Trả lời "Có" hoặc "Không" cho từng dòng được đánh số (ví dụ: 1 Có, 2 Không).')
    add('')
    add(stats_line)
    add('')
    add("`z` is the Fightin' Words log-odds z (positive = LLM marker, negative = human marker); "
        '`gens` counts the generators whose own document-frequency z passes +/-1.96. Rates are '
        'occurrences per 1000 syllables. Each context is at most 12 tokens around the first LLM '
        'occurrence, or a human occurrence when the LLM side never uses it.')
    add('')
    number = [0]

    def row_number():
        number[0] += 1
        return number[0]

    def reg_cell(z_register, human):
        items = [(reg, value) for reg, value in z_register.items() if abs(value) > 1e-9]
        items.sort(key=lambda item: item[1] if human else -item[1])
        if not items:
            return '-'
        return ', '.join(f'{reg} {value:+.1f}' for reg, value in items[:2])

    def ctx_cell(term):
        if term in contexts['llm']:
            return contexts['llm'][term]
        if term in contexts['hum']:
            return '(human) ' + contexts['hum'][term]
        return '-'

    def feature_reg_cell(by_register):
        items = sorted(by_register.items(), key=lambda item: -abs(item[1]))[:2]
        if not items:
            return '-'
        return '; '.join(f'{reg} {value:+.2f}' for reg, value in items)

    add('## LLM n-grams')
    add('')
    add('| # | ngram | n | z | rate/1k LLM | rate/1k human | top registers (z) | gens | context |')
    add('|---:|---|---:|---:|---:|---:|---|---:|---|')
    for entry in payload['llm_ngrams'][:80]:
        add(f"| {row_number()} | {esc(entry['ngram'])} | {entry['n']} | {entry['z']:.2f} | "
            f"{entry['rate_llm']:.2f} | {entry['rate_human']:.2f} | "
            f"{reg_cell(entry['z_by_register'], False)} | {entry['gens_agree']} | "
            f"{esc(ctx_cell(entry['ngram']))} |")
    add('')
    add('## Skeletons')
    add('')
    add('| # | skeleton | n | z | rate/1k LLM | rate/1k human | top registers (z) | gens | context |')
    add('|---:|---|---:|---:|---:|---:|---|---:|---|')
    for entry in payload['skeletons'][:40]:
        add(f"| {row_number()} | {esc(entry['skeleton'])} | {entry['n']} | {entry['z']:.2f} | "
            f"{entry['rate_llm']:.2f} | {entry['rate_human']:.2f} | "
            f"{reg_cell(entry['z_by_register'], False)} | {entry['gens_agree']} | "
            f"{esc(ctx_cell(entry['skeleton']))} |")
    add('')
    add('## Human n-grams')
    add('')
    add('| # | ngram | n | z | rate/1k LLM | rate/1k human | top registers (z) | gens | context |')
    add('|---:|---|---:|---:|---:|---:|---|---:|---|')
    for entry in payload['human_ngrams'][:MD_HUMAN_NGRAM]:
        add(f"| {row_number()} | {esc(entry['ngram'])} | {entry['n']} | {entry['z']:.2f} | "
            f"{entry['rate_llm']:.2f} | {entry['rate_human']:.2f} | "
            f"{reg_cell(entry['z_by_register'], True)} | {entry['gens_agree']} | "
            f"{esc(ctx_cell(entry['ngram']))} |")
    add('')
    add('## Document features')
    add('')
    add("| # | feature | LLM median | human median | Cliff's d | registers (largest d) | gens |")
    add('|---:|---|---:|---:|---:|---|---:|')
    for entry in payload['features']:
        add(f"| {row_number()} | {entry['name']} | {entry['llm_median']:.2f} | "
            f"{entry['human_median']:.2f} | {entry['cliffs_delta']:+.2f} | "
            f"{feature_reg_cell(entry['by_register'])} | {entry['gens_agree']} |")
    add('')
    return '\n'.join(lines) + '\n'


def main():
    parser = argparse.ArgumentParser(description='Mine LLM-vs-human Vietnamese writing patterns.')
    parser.add_argument('--texts', default=str(HERE / 'llm-texts.jsonl'))
    parser.add_argument('--prompts', default=str(HERE / 'prompts.jsonl'))
    parser.add_argument('--splits', default=','.join(ALLOWED_SPLITS))
    parser.add_argument('--out-json', default=str(HERE / 'patterns.json'))
    parser.add_argument('--out-md', default=str(HERE / 'patterns.md'))
    parser.add_argument('--length-match', action='store_true',
                        help='downsample within each register and length bin before mining')
    parser.add_argument('--count', choices=('docs', 'tokens'), default='docs',
                        help="Fightin' Words input: document frequencies or token counts")
    args = parser.parse_args()

    splits = [part.strip() for part in args.splits.split(',') if part.strip()]
    splits = list(dict.fromkeys(splits))
    refused = [split for split in splits if split not in ALLOWED_SPLITS]
    if refused:
        parser.error('refusing splits outside ' + ','.join(ALLOWED_SPLITS) + ': ' + ','.join(refused))
    if not splits:
        parser.error('no splits given')

    tick = tick_factory()
    llm_docs, human_docs = load_docs(args.texts, args.prompts, splits)
    if not llm_docs:
        raise SystemExit(f'no LLM rows for splits {",".join(splits)} in {args.texts}')
    if not human_docs:
        raise SystemExit(f'no human rows for splits {",".join(splits)} in {args.prompts}')
    llm_syllables = annotate_syllables(llm_docs)
    human_syllables = annotate_syllables(human_docs)
    if args.length_match:
        llm_docs, human_docs, match_report = length_match(llm_docs, human_docs)
        for reg, before_llm, before_human, matched in match_report:
            tick(f'length-match {reg}: LLM {before_llm} -> {matched}, '
                 f'human {before_human} -> {matched}')
        if not llm_docs:
            raise SystemExit('length matching left no LLM documents')
        if not human_docs:
            raise SystemExit('length matching left no human documents')
        llm_syllables = sum(doc['syllables'] for doc in llm_docs)
        human_syllables = sum(doc['syllables'] for doc in human_docs)
    generators = sorted({doc['generator'] for doc in llm_docs})
    registers = sorted({doc['register'] for doc in llm_docs} | {doc['register'] for doc in human_docs})
    tick(f'loaded {len(llm_docs)} LLM docs and {len(human_docs)} human docs; '
         f'{len(generators)} generators, {len(registers)} registers')

    freq = Counter()
    punct = set()
    contexts = {'llm': {}, 'hum': {}}
    llm_ngrams = []
    human_ngrams = []
    for n in NGRAM_ORDERS:
        llm_part, human_part, order_contexts = mine_ngram_order(
            llm_docs, human_docs, n, generators, args.count,
            llm_syllables, human_syllables,
            freq=freq if n == 1 else None,
            punct=punct if n == 1 else None,
        )
        llm_ngrams.extend(llm_part)
        human_ngrams.extend(human_part)
        contexts['llm'].update(order_contexts['llm'])
        contexts['hum'].update(order_contexts['hum'])
        tick(f'scanned {n}-grams: {len(llm_part)} LLM and {len(human_part)} human keepers')
    llm_ngrams.sort(key=lambda entry: (-entry['z'], -entry['df_llm'], entry['ngram']))
    human_ngrams.sort(key=lambda entry: (entry['z'], -entry['df_human'], entry['ngram']))
    llm_ngrams = llm_ngrams[:TOP_NGRAM]
    human_ngrams = human_ngrams[:TOP_HUMAN_NGRAM]
    tick(f'kept {len(llm_ngrams)} LLM and {len(human_ngrams)} human n-grams')

    function_words = build_function_words(freq, punct)
    del freq, punct
    skeletons = mine_skeletons(llm_docs, human_docs, function_words, generators, contexts,
                               args.count, llm_syllables, human_syllables)
    tick(f'mined {len(skeletons)} skeletons over {len(function_words)} function tokens')

    features = feature_report(llm_docs, human_docs, generators)
    tick(f'reported {len(features)} document features')

    params = {
        'splits': splits,
        'llm_docs': len(llm_docs),
        'human_docs': len(human_docs),
        'generators': generators,
        'registers': registers,
        'alpha0': ALPHA0,
        'ngram_orders': list(NGRAM_ORDERS),
        'skeleton_orders': list(SKELETON_ORDERS),
        'z_min': Z_MIN,
        'gen_z': GEN_Z,
        'min_df': MIN_DF,
        'min_df_skeleton': MIN_DF_SKELETON,
        'top_ngram': TOP_NGRAM,
        'top_skeleton': TOP_SKELETON,
        'function_words': FUNCTION_WORDS,
        'topic_min_registers': TOPIC_MIN_REGISTERS,
        'context_tokens': CONTEXT_TOKENS,
        'length_match': bool(args.length_match),
        'length_seed': LENGTH_SEED,
        'count': args.count,
        'top_human_ngram': TOP_HUMAN_NGRAM,
        'syllables_llm': llm_syllables,
        'syllables_human': human_syllables,
    }
    payload = {
        'llm_ngrams': llm_ngrams,
        'human_ngrams': human_ngrams,
        'skeletons': skeletons,
        'features': features,
        'params': params,
    }
    stats_line = (f'- LLM documents: {len(llm_docs)}; human documents: {len(human_docs)} '
                  f'(deduped by human_id); generators: {len(generators)}; '
                  f'registers: {len(registers)}; splits: {", ".join(splits)}.')
    out_json = Path(args.out_json)
    out_md = Path(args.out_md)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
    out_md.write_text(render_md(payload, contexts, stats_line), encoding='utf-8')
    tick(f'wrote {out_json} and {out_md}')


if __name__ == '__main__':
    main()
