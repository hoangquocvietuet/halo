#!/usr/bin/env python3
"""Synthetic pairs for unwrap: T1 assistant drafts from English notes, T2 injected scanner tells.

  python3 gen_synthetic.py t1 --n 1000 --out data/t1-pairs.jsonl
  python3 gen_synthetic.py t2 --n 1000 --out data/t2-pairs.jsonl
  python3 gen_synthetic.py estimate --n 1000 --price-in 0.15 --price-out 0.60
  python3 gen_synthetic.py dry-run

T1 samples clean human windows, asks a teacher for compact English fact notes, then asks it to
write the Vietnamese paragraph as a typical helpful assistant would. T2 samples a clean human
window and asks the teacher to inject exactly one pattern from the catalogue. The target is
always the untouched human window. Rows follow the pair contract in common.make_row.
"""
import argparse
import json
import math
import random
import re
import sys
import threading
from collections import Counter, defaultdict
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import common  # noqa: E402
import llm  # noqa: E402
import viet_scan  # noqa: E402
from common import native_target_ok  # noqa: E402

DEFAULT_DATA = Path('/root/video-projects/docu-studio/skill/docu-video/viet/evals/corpus/data')
DEFAULT_REF = Path('/root/personal-projects/viet-tu-nhien/references')
REGISTERS = ('ke', 'bao', 'blog', 'forum')
REGISTER_DESC = {
    'ke': 'story or history narration, told aloud',
    'bao': 'news report, factual and neutral',
    'blog': 'personal blog, first person, reflective',
    'forum': 'forum post, conversational, replying to a thread',
}
MIN_VOICE = 0.75
MIN_CHARS = 40
LENGTH_RATIO = (0.6, 1.6)
EDIT_RANGE = (0.03, 0.60)
SHARE_CAP = 0.20
MAX_NOTE_TOKENS = 400
MAX_DRAFT_TOKENS = 640
ID_RE = re.compile(r'[A-G]\d+[a-z]?')
SECTION_RE = re.compile(r'^\*\*\s*((?:[A-G]\d+[a-z]?)(?:\s*/\s*[A-G]\d+[a-z]?)*)')
BULLET_ID_RE = re.compile(r'^-\s+([A-G]\d+[a-z]?)\s')
PAIR_RE = re.compile(r'`([^`]+)`\s*(?:→|->)\s*`([^`]+)`')


# ---------------------------------------------------------------- pattern catalogue

def _clean_cell(cell):
    cell = cell.strip()
    for mark in ('**(viết lại)**', '**(minh họa)**', '**(minh hoạ)**'):
        cell = cell.replace(mark, '')
    return cell.strip().strip('`').strip()


def _usable_pair(bad, good):
    if len(bad) < 8 or len(good) < 8:
        return False
    if bad in ('—', '-', '…') or good in ('—', '-', '…'):
        return False
    if good.startswith('(') or good.lower().startswith('rewrite'):
        return False
    return bad != good


def parse_patterns(path):
    """id -> name, English source, why, and usable bad/natural pairs from the catalogue table."""
    out = {}
    for line in Path(path).read_text(encoding='utf-8').splitlines():
        stripped = line.strip()
        if not stripped.startswith('|'):
            continue
        cells = [cell.strip() for cell in stripped.strip('|').split('|')]
        if len(cells) < 6 or not ID_RE.fullmatch(cells[0]):
            continue
        pid = cells[0]
        row = out.setdefault(pid, {
            'id': pid,
            'name': cells[1],
            'en': cells[2].strip().strip('*').strip(),
            'why': cells[5],
            'examples': [],
        })
        bad, good = _clean_cell(cells[3]), _clean_cell(cells[4])
        if _usable_pair(bad, good):
            row['examples'].append((bad, good))
    return out


def parse_pairs(path):
    """id -> extra bad/natural pairs from pairs.md; ambiguous multi-id sections are skipped."""
    out = defaultdict(list)
    current = None
    for line in Path(path).read_text(encoding='utf-8').splitlines():
        stripped = line.strip()
        header = SECTION_RE.match(stripped)
        if header and stripped.startswith('**'):
            ids = ID_RE.findall(header.group(1))
            current = ids[0] if len(ids) == 1 else None
            inline = PAIR_RE.search(stripped)
            if inline and current:
                bad, good = _clean_cell(inline.group(1)), _clean_cell(inline.group(2))
                if _usable_pair(bad, good):
                    out[current].append((bad, good))
            continue
        if not stripped.startswith('-'):
            continue
        pair = PAIR_RE.search(stripped)
        if not pair:
            continue
        body = stripped[1:].lstrip()
        explicit = BULLET_ID_RE.match(stripped)
        if explicit:
            pid = explicit.group(1)
        elif current and body.startswith('`'):
            pid = current
        else:
            pid = None
        if not pid:
            continue
        bad, good = _clean_cell(pair.group(1)), _clean_cell(pair.group(2))
        if _usable_pair(bad, good):
            out[pid].append((bad, good))
    return out


def injectable_patterns(patterns_path, pairs_path):
    """Patterns with a scanner rule and at least one example the scanner actually flags."""
    table = parse_patterns(patterns_path)
    extra = parse_pairs(pairs_path)
    scanner_ids = {pid for pid, _, _, _ in viet_scan.PATTERNS}
    out, skipped = [], []
    for pid in sorted(set(table) & scanner_ids):
        row = table[pid]
        examples, seen = [], set()
        for pair in row['examples'] + extra.get(pid, []):
            if pair in seen:
                continue
            bad, _ = pair
            if pid in common.tells(bad):
                examples.append(pair)
                seen.add(pair)
            if len(examples) >= 2:
                break
        if not examples:
            skipped.append(pid)
            continue
        out.append({'id': pid, 'name': row['name'], 'en': row['en'], 'why': row['why'],
                    'examples': examples})
    return out, skipped


def print_injectable(rows):
    print(f'injectable patterns ({len(rows)}): ' + ', '.join(row['id'] for row in rows))
    for row in rows:
        bad, good = row['examples'][0]
        print(f"  {row['id']} {row['name']}")
        print(f'    bad:  {bad}')
        print(f'    good: {good}')


# ---------------------------------------------------------------- sampling

def _row_meta(row):
    return (row.get('source') or '', row.get('author') or '', row.get('title') or '',
            row.get('url') or '', row.get('license') or '')


def collect_candidates(data_dir, registers, per_register, seed):
    """Clean train-split human windows, one per paragraph, balanced across registers."""
    data_dir = Path(data_dir)
    corpus = data_dir / 'corpus.jsonl'
    if not corpus.exists():
        raise SystemExit(f'no corpus.jsonl under {data_dir}')
    screen = {row.get('id'): row.get('own_voice')
              for row in common.load_jsonl(data_dir / 'screen.jsonl')}
    rng = random.Random(seed)
    buckets = {register: [] for register in registers}
    for row in common.load_jsonl(corpus):
        text = row.get('text') or ''
        if not text:
            continue
        source, author, title, url, _lic = _row_meta(row)
        split = row.get('split') or common.split_for(source, author, title, url)
        if split != 'train':
            continue
        register = common.register_for(source, url, text, row.get('group', ''))
        if register not in buckets:
            continue
        own = screen.get(row.get('id'))
        if own is not None and own < MIN_VOICE:
            continue
        buckets[register].append(row)
    out = {}
    for register in registers:
        rows = buckets[register]
        rng.shuffle(rows)
        windows, seen = [], set()
        for row in rows:
            if len(windows) >= per_register:
                break
            sents = common.split_sentences(row.get('text') or '')
            if not sents:
                continue
            n_sent = min(rng.randint(1, common.MAX_WINDOW), len(sents))
            start = rng.randint(0, len(sents) - n_sent)
            window = ' '.join(sents[start:start + n_sent]).strip()
            if len(window) < MIN_CHARS or window in seen:
                continue
            if common.tells(window):
                continue
            if not native_target_ok(window):
                continue
            source, author, title, url, lic = _row_meta(row)
            windows.append({
                'rid': row.get('id') or f'{register}-{len(windows)}',
                'start': start,
                'text': window,
                'n_sent': n_sent,
                'register': register,
                'source': source,
                'author': author,
                'title': title,
                'url': url,
                'license': lic,
                'own_voice': screen.get(row.get('id')),
            })
            seen.add(window)
        out[register] = windows
    return out


def round_robin(pools, registers):
    idx = {register: 0 for register in registers}
    while True:
        emitted = False
        for register in registers:
            if idx[register] < len(pools.get(register, ())):
                yield pools[register][idx[register]]
                idx[register] += 1
                emitted = True
        if not emitted:
            return


def take(iterator, limit):
    out = []
    for item in iterator:
        out.append(item)
        if len(out) >= limit:
            break
    return out


# ---------------------------------------------------------------- prompts

STAGE1_SYSTEM = (
    'You turn Vietnamese prose into compact English fact notes for a writer.\n'
    'Rules:\n'
    '- Keep every fact: dates, numbers, places, people, organisations, titles and quoted phrases.\n'
    '- Copy numbers and proper names exactly as written; keep Vietnamese quotes in quotation marks.\n'
    '- Do not add, infer, merge or drop anything. No opinions, no headings, no preamble.\n'
    '- Output one to three short lines of notes.'
)

STAGE2_SYSTEM = (
    'You are a typical helpful AI assistant writing Vietnamese from English notes.\n'
    'Style: fluent, slightly formal, complete sentences, neutral and polite, like ordinary assistant '
    'prose. No deliberate mistakes, no slang, no jokes, no literary imitation.\n'
    'Content: keep every number, name, date and quoted phrase from the notes; add nothing and drop '
    'nothing. Write about the same length the notes imply. One plain paragraph: no title, no bullets, '
    'no markdown, no preamble, no closing offer.'
)

INJECT_SYSTEM = (
    'You rewrite Vietnamese text. Add exactly one instance of the listed English-shaped pattern and '
    'change nothing else.\n'
    '- Keep every fact, number, name, date and quoted phrase.\n'
    '- Keep the other sentences and the original wording as close as possible.\n'
    '- Same sentence count, one plain paragraph, no preamble, no markdown.\n'
    '- Do not add or remove information.'
)


def stage1_messages(window, register):
    user = (f'Register: {register} ({REGISTER_DESC[register]})\n'
            f'Vietnamese text:\n{window}')
    return [{'role': 'system', 'content': STAGE1_SYSTEM},
            {'role': 'user', 'content': user}]


def stage2_messages(notes, register, n_sent):
    user = (f'Register: {register} ({REGISTER_DESC[register]})\n'
            f'Expected length: about {n_sent} sentence(s).\n'
            f'English notes:\n{notes}\n\n'
            'Write the Vietnamese paragraph.')
    return [{'role': 'system', 'content': STAGE2_SYSTEM},
            {'role': 'user', 'content': user}]


def inject_messages(window, pattern, register, n_sent):
    lines = [f"Pattern {pattern['id']}: {pattern['name']}",
             f"English source: {pattern['en']}",
             f"Why it sounds translated: {pattern['why']}"]
    for k, (bad, good) in enumerate(pattern['examples'][:2], 1):
        lines.append(f'Translated example {k} (shows the pattern): {bad}')
        lines.append(f'Natural version {k} (do NOT write this): {good}')
    lines += [f'Register: {register} ({REGISTER_DESC[register]})',
              f'Expected length: about {n_sent} sentence(s).',
              'Vietnamese paragraph to rewrite:',
              window,
              'Write the rewritten paragraph with exactly one instance of the pattern.']
    return [{'role': 'system', 'content': INJECT_SYSTEM},
            {'role': 'user', 'content': '\n'.join(lines)}]


# ---------------------------------------------------------------- workers and filters

def notes_keep_facts(notes, target):
    """True when every number and proper name of the human window survives in the notes."""
    if not common.numbers(target) <= common.numbers(notes):
        return False
    lowered = notes.lower()
    return all(name in lowered for name in common.names(target))


def run_t1(cand, client, model):
    messages = stage1_messages(cand['text'], cand['register'])
    notes, _ = client.chat(messages, model=model, temperature=0.2,
                           max_tokens=MAX_NOTE_TOKENS)
    notes = notes.strip()
    result = {'cand': cand, 'stage1': False, 'stage2': False}
    if not notes:
        result['reason1'] = 'empty-notes'
        return result
    if not notes_keep_facts(notes, cand['text']):
        result['reason1'] = 'notes-names'
        return result
    result['stage1'] = True
    messages = stage2_messages(notes, cand['register'], cand['n_sent'])
    draft, _ = client.chat(messages, model=model, temperature=0.7,
                           max_tokens=MAX_DRAFT_TOKENS)
    result['draft'] = draft.strip()
    result['stage2'] = bool(result['draft'])
    return result


def run_t2(cand, pattern, client, model):
    messages = inject_messages(cand['text'], pattern, cand['register'], cand['n_sent'])
    draft, _ = client.chat(messages, model=model, temperature=0.8,
                           max_tokens=MAX_DRAFT_TOKENS)
    return {'cand': cand, 'pattern': pattern['id'], 'draft': draft.strip(),
            'stage1': True, 'stage2': True}


def filter_reason(draft, target, injected=None):
    """Why a pair must be dropped, or None; every check is a hard requirement."""
    if not draft or not draft.strip():
        return 'empty'
    if common.chatter(draft):
        return 'chatter'
    if common.numbers(draft) != common.numbers(target):
        return 'numbers'
    if common.names(draft) != common.names(target):
        return 'names'
    ratio = len(draft.split()) / max(1, len(target.split()))
    if not LENGTH_RATIO[0] <= ratio <= LENGTH_RATIO[1]:
        return 'length'
    ratio = common.edit_ratio(draft, target)
    if not EDIT_RANGE[0] <= ratio <= EDIT_RANGE[1]:
        return 'edit'
    if draft.strip() == target.strip():
        return 'same'
    hits = common.tells(draft)
    if not hits:
        return 'no-tell'
    if injected and injected not in hits:
        return 'no-injected'
    return None


def make_pair_row(result, kind, generator):
    cand = result['cand']
    draft = result['draft']
    return common.make_row(
        f"{kind}-{cand['rid']}#{cand['start']}", cand['text'], draft, kind=kind,
        register=cand['register'], source=cand['source'], lic=cand['license'],
        url=cand['url'], author=cand['author'], title=cand['title'], generator=generator,
        tells=common.tells(draft), target_tells=common.tells(cand['text']),
        own_voice=cand['own_voice'])


# ---------------------------------------------------------------- share cap and outputs

def apply_share_cap(rows, injected):
    """Drop rows until no tell id owns more than SHARE_CAP of the final set."""
    dropped = 0
    while rows:
        cap = max(1, int(len(rows) * SHARE_CAP))
        counts = Counter(tell for row in rows for tell in row['tells'])
        over = [(count, pid) for pid, count in counts.items() if count > cap]
        if not over:
            break
        _count, pid = max(over)
        candidates = [i for i, row in enumerate(rows) if pid in row['tells']]
        # Prefer rows whose only tell is the dominant one, then rows actually injected with it.
        candidates.sort(key=lambda i: (len(rows[i]['tells']) > 1,
                                       injected.get(rows[i]['id'], '') != pid, i))
        rows.pop(candidates[0])
        dropped += 1
    return rows, dropped


def record_generated_with(path, service, model, roles):
    """Merge this run's roles into a JSON list, deduped by (service, model, role)."""
    path = Path(path)
    rows = []
    if path.exists():
        with path.open(encoding='utf-8') as handle:
            loaded = json.load(handle)
        if not isinstance(loaded, list):
            raise ValueError(f'{path} must hold a JSON list')
        rows = [row for row in loaded if isinstance(row, dict)]
    seen, deduped = set(), []
    for row in rows:
        key = (row.get('service'), row.get('model'), row.get('role'))
        if key in seen:
            continue
        seen.add(key)
        deduped.append(row)
    for role in roles:
        key = (service, model, role)
        if key not in seen:
            deduped.append({'service': service, 'model': model, 'role': role})
            seen.add(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as handle:
        json.dump(deduped, handle, ensure_ascii=False, indent=2)
        handle.write('\n')


def print_totals(client=None):
    """Actual per-run calls and cost; usage.cost is already preferred by Budget."""
    if client is None:
        print('totals: calls 0  cost $0.0000')
        return
    print(f'totals: calls {client.calls}  cache-hits {client.hits}  '
          f'cost ${client.budget.spent_usd:.4f}  '
          f'tokens {client.budget.prompt_tokens}+{client.budget.completion_tokens}')


def print_report(kind, stats, rows, injected, dropped, attempts, available):
    print(f'{kind}: windows sampled {stats["sampled"]} '
          f'(attempts {attempts}, clean pool {available})')
    print(f'  after stage 1 {stats["stage1"]}  ({dict(stats["drop1"])})')
    print(f'  after stage 2 {stats["stage2"]}')
    print(f'  after filters {stats["filters"]}  ({dict(stats["drops"])})')
    if kind == 't1':
        print(f'  t1-notell {stats["notell"]}')
    print(f'  after cap {len(rows)}  (dropped {dropped})')
    print(f'  register {dict(Counter(row["register"] for row in rows))}')
    if kind == 't2':
        print(f'  injected {dict(Counter(injected[row["id"]] for row in rows if row["id"] in injected))}')
    print(f'  tells {dict(Counter(tell for row in rows for tell in row["tells"]))}')
    print(f'  split {dict(Counter(row["split"] for row in rows))}')
    if stats['errors']:
        print(f'  errors {dict(stats["errors"])}')
    if stats.get('first_error'):
        print(f'  first error: {stats["first_error"]}')


# ---------------------------------------------------------------- commands

def generate(kind, args):
    if args.n < 1:
        raise SystemExit('--n must be positive')
    registers = parse_registers(args.registers)
    max_attempts = args.max_attempts or max(args.n * 4, 20)
    per_register = math.ceil(max_attempts / len(registers)) + 8
    pools = collect_candidates(args.data_dir, registers, per_register, args.seed)
    available = sum(len(pools[register]) for register in registers)
    if not available:
        raise SystemExit('no clean human windows found')

    patterns = []
    if kind == 't2':
        patterns, skipped = injectable_patterns(args.patterns, args.pairs)
        if not patterns:
            raise SystemExit('no injectable pattern id: check patterns.md/pairs.md and viet_scan.py')
        print_injectable(patterns)
        if skipped:
            print('skipped ids (no example triggers the scanner): ' + ', '.join(skipped))

    client = llm.Client(cache_path=args.cache, budget_usd=args.budget_usd,
                        price_in=args.price_in, price_out=args.price_out)
    if not client.model:
        raise SystemExit('set LLM_MODEL (and LLM_BASE_URL/LLM_API_KEY for the teacher)')
    generator = client.generator()
    model = client.model
    rows, injected, notell_rows = [], {}, []
    stats = {'sampled': 0, 'stage1': 0, 'stage2': 0, 'filters': 0, 'notell': 0,
             'errors': Counter(), 'drops': Counter(), 'drop1': Counter(),
             'first_error': ''}
    stop = threading.Event()
    candidates = round_robin(pools, registers)
    attempts = 0
    pending = set()
    submitted = {}

    def work(cand, pid):
        if kind == 't1':
            return run_t1(cand, client, model)
        return run_t2(cand, patterns[pid % len(patterns)], client, model)

    with ThreadPoolExecutor(max_workers=max(1, args.concurrency)) as pool:
        def fill():
            nonlocal attempts
            while (not stop.is_set() and len(pending) < max(1, args.concurrency) * 2
                   and attempts < max_attempts and len(rows) < args.n):
                try:
                    cand = next(candidates)
                except StopIteration:
                    break
                pid = attempts % len(patterns) if patterns else 0
                attempts += 1
                future = pool.submit(work, cand, pid)
                pending.add(future)
                submitted[future] = (cand, pid)

        fill()
        while pending and not stop.is_set() and len(rows) < args.n:
            done, pending = wait(pending, return_when=FIRST_COMPLETED)
            for future in done:
                cand, _pid = submitted.pop(future)
                stats['sampled'] += 1
                try:
                    result = future.result()
                except llm.BudgetExceeded:
                    stats['errors']['budget'] += 1
                    stop.set()
                    continue
                except llm.LLMError as exc:
                    stats['errors']['llm'] += 1
                    if not stats['first_error']:
                        stats['first_error'] = str(exc)[:200]
                    if stats['errors']['llm'] >= max(10, args.concurrency):
                        stop.set()
                    continue
                except Exception:
                    stop.set()
                    raise
                if not result.get('stage1'):
                    stats['drop1'][result.get('reason1', 'stage1')] += 1
                    continue
                stats['stage1'] += 1
                if not result.get('stage2'):
                    stats['drop1']['empty-draft'] += 1
                    continue
                stats['stage2'] += 1
                reason = filter_reason(result['draft'], cand['text'], result.get('pattern'))
                if reason:
                    if reason == 'no-tell' and kind == 't1':
                        stats['notell'] += 1
                        notell_rows.append(make_pair_row(result, kind, generator))
                    else:
                        stats['drops'][reason] += 1
                    continue
                stats['filters'] += 1
                if len(rows) >= args.n:
                    continue
                row = make_pair_row(result, kind, generator)
                rows.append(row)
                if kind == 't2':
                    injected[row['id']] = result['pattern']
            fill()

    rows.sort(key=lambda row: row['id'])
    rows, dropped = apply_share_cap(rows, injected)
    with common.JsonlWriter(args.out) as writer:
        for row in rows:
            writer.write(row)
    notell_path = Path(args.out).with_name('t1-notell.jsonl')
    if kind == 't1':
        notell_rows.sort(key=lambda row: row['id'])
        with common.JsonlWriter(notell_path) as writer:
            for row in notell_rows:
                writer.write(row)
    status = 0
    try:
        record_generated_with(HERE / 'data' / 'generated_with.json', client.service, client.model,
                              ['t1-notes', 't1-draft'] if kind == 't1' else ['t2-inject'])
    except (OSError, ValueError) as exc:
        print(f'error: generated_with.json not updated: {exc}')
        status = 1
    print_report(kind, stats, rows, injected, dropped, attempts, available)
    print(f'wrote {len(rows)} rows to {args.out}')
    if kind == 't1':
        print(f'wrote {len(notell_rows)} no-tell rows to {notell_path}')
    print_totals(client)
    return status


def estimate(args):
    registers = parse_registers(args.registers)
    sample_target = min(max(args.n, 20), 200)
    per_register = math.ceil(sample_target / len(registers)) + 5
    pools = collect_candidates(args.data_dir, registers, per_register, args.seed)
    windows = take(round_robin(pools, registers), sample_target)
    if not windows:
        raise SystemExit('no clean human windows found')
    patterns, _skipped = injectable_patterns(args.patterns, args.pairs)
    if not patterns:
        raise SystemExit('no injectable pattern id')

    t1_in = t1_out = 0
    for window in windows:
        first = stage1_messages(window['text'], window['register'])
        notes_chars = max(40, int(0.6 * len(window['text'])))
        second = stage2_messages('x' * notes_chars, window['register'], window['n_sent'])
        t1_in += sum(len(m['content']) for m in first) + sum(len(m['content']) for m in second)
        t1_out += notes_chars + len(window['text'])

    t2_in = t2_out = 0
    for i, window in enumerate(windows):
        messages = inject_messages(window['text'], patterns[i % len(patterns)],
                                   window['register'], window['n_sent'])
        t2_in += sum(len(m['content']) for m in messages)
        t2_out += len(window['text'])

    scale = args.n / len(windows)
    table = [
        ('t1', 2 * args.n, round(t1_in / 3 * scale), round(t1_out / 3 * scale)),
        ('t2', args.n, round(t2_in / 3 * scale), round(t2_out / 3 * scale)),
    ]
    print(f'rough estimate for {args.n} pairs per kind '
          f'(sampled from {len(windows)} clean windows; tokens = prompt chars / 3)')
    for kind, calls, tokens_in, tokens_out in table:
        cost = (tokens_in * args.price_in + tokens_out * args.price_out) / 1_000_000
        print(f'  {kind}: calls {calls}  input {tokens_in} tok  output {tokens_out} tok  '
              f'cost ${cost:.4f}')
    print('assumptions: stage-1 notes = 0.6x window chars; prices are USD per 1M tokens; '
          'no retries or rejected drafts counted.')
    print_totals()
    return 0


def dry_run(args):
    registers = parse_registers(args.registers)
    pools = collect_candidates(args.data_dir, registers, 4, args.seed)
    windows = take(round_robin(pools, registers), 3)
    if len(windows) < 3:
        pools = collect_candidates(args.data_dir, registers, 20, args.seed)
        windows = take(round_robin(pools, registers), 3)
    if not windows:
        raise SystemExit('no clean human windows found')
    patterns, skipped = injectable_patterns(args.patterns, args.pairs)
    if not patterns:
        raise SystemExit('no injectable pattern id')

    for i, window in enumerate(windows, 1):
        print(f'--- t1 prompt set {i}/{len(windows)} ---')
        for message in stage1_messages(window['text'], window['register']):
            print(f"[{message['role']}]\n{message['content']}")
        print('[stage 2 follows the stage-1 English notes; prompt shape:]')
        for message in stage2_messages('(stage-1 English fact notes for the text above)',
                                       window['register'], window['n_sent']):
            print(f"[{message['role']}]\n{message['content']}")
    for i, window in enumerate(windows, 1):
        pattern = patterns[(i - 1) % len(patterns)]
        print(f'--- t2 prompt {i}/{len(windows)} (pattern {pattern["id"]}) ---')
        for message in inject_messages(window['text'], pattern, window['register'],
                                       window['n_sent']):
            print(f"[{message['role']}]\n{message['content']}")
    if skipped:
        print('skipped ids (no example triggers the scanner): ' + ', '.join(skipped))
    print_totals()
    return 0


def parse_registers(spec):
    registers = [part.strip() for part in (spec or '').split(',') if part.strip()]
    if not registers:
        registers = list(REGISTERS)
    unknown = [register for register in registers if register not in REGISTER_DESC]
    if unknown:
        raise SystemExit(f'unknown register(s): {", ".join(unknown)}; choose from '
                         f'{", ".join(REGISTERS)}')
    return registers


def add_sampling_args(parser):
    parser.add_argument('--data-dir', default=str(DEFAULT_DATA), help='corpus data directory')
    parser.add_argument('--patterns', default=str(DEFAULT_REF / 'patterns.md'))
    parser.add_argument('--pairs', default=str(DEFAULT_REF / 'pairs.md'))
    parser.add_argument('--seed', type=int, default=1, help='window sampling seed')
    parser.add_argument('--registers', default=','.join(REGISTERS))


def add_generation_args(parser, kind):
    add_sampling_args(parser)
    parser.add_argument('--n', type=int, required=True, help='pairs to keep')
    parser.add_argument('--out', default=str(HERE / 'data' / f'{kind}-pairs.jsonl'))
    parser.add_argument('--concurrency', type=int, default=16)
    parser.add_argument('--max-attempts', type=int, default=0,
                        help='candidate windows to try (0 = 4 x --n)')
    parser.add_argument('--cache', default=str(HERE / 'data' / 'llm-cache.jsonl'))
    parser.add_argument('--budget-usd', type=float, default=None)
    parser.add_argument('--price-in', type=float, default=0.0, help='USD per 1M input tokens')
    parser.add_argument('--price-out', type=float, default=0.0, help='USD per 1M output tokens')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='cmd', required=True)
    for kind in ('t1', 't2'):
        add_generation_args(sub.add_parser(kind), kind)
    estimate_parser = sub.add_parser('estimate')
    add_sampling_args(estimate_parser)
    estimate_parser.add_argument('--n', type=int, default=1000)
    estimate_parser.add_argument('--price-in', type=float, default=0.0)
    estimate_parser.add_argument('--price-out', type=float, default=0.0)
    dry = sub.add_parser('dry-run')
    add_sampling_args(dry)
    args = parser.parse_args(argv)
    if args.cmd == 't1':
        return generate('t1', args)
    if args.cmd == 't2':
        return generate('t2', args)
    if args.cmd == 'estimate':
        return estimate(args)
    if args.cmd == 'dry-run':
        return dry_run(args)
    parser.error(f'unknown command {args.cmd}')
    return 1


if __name__ == '__main__':
    sys.exit(main())
