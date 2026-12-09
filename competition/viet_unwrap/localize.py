"""Localised targets (v4): the draft plus only the human edits that hit a scanner tell or an LLM marker.

Implements LOCALIZE_SPEC.md for to_halo.py --localize. reuse/soc/t1 targets become the draft with the
overlapping hunks of the human rewrite spliced in; rows without such a hunk, with drifting numbers or
names, or with an out-of-range length are dropped. t2 and keep rows pass through untouched.
"""
import collections
import difflib
import re
import statistics
import sys
import unicodedata
from pathlib import Path

HERE = Path(__file__).resolve().parent
for extra in (HERE, HERE / 'eval'):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))
import common  # noqa: E402
import viet_scan  # noqa: E402
from score import scan_register  # noqa: E402

TOK = re.compile(r'\S+|\s+')
WORD = re.compile(r'[^\W\d_]+')
CLAUSE_END = re.compile(r'[,.;:!?…\n]')
LOCALIZED_KINDS = ('reuse', 'soc', 't1')  # t2 is already minimal, keep is the no-op row
SIZES = (1, 2, 3)
MIN_DF = 15
RATIO = 4.0
KEEP_RATE_MAX = 0.5
LENGTH_BOUNDS = (0.7, 1.3)  # v2's shortened targets taught shortening
MERGE = 'ws'  # join hunks split only by whitespace, else compounds break at the seam


def nfc(text):
    return unicodedata.normalize('NFC', text or '')


def toks(text):
    return [(m.group(0), m.start(), m.end()) for m in TOK.finditer(text)]


def scan_spans(draft, register=''):
    """Char spans of the scanner's findings on the draft, at the scorer's register mapping."""
    return [(f['start'], f['end']) for f in viet_scan.scan_text(draft, register=scan_register(register))]


def word_ngrams(text, n):
    """Lowercased word n-grams with char spans; a run never crosses anything but whitespace."""
    words = list(WORD.finditer(text))
    out = []
    for i in range(len(words) - n + 1):
        run = words[i:i + n]
        if any(text[run[k].end():run[k + 1].start()].strip() for k in range(n - 1)):
            continue
        out.append((' '.join(w.group(0).lower() for w in run), run[0].start(), run[-1].end()))
    return out


def marker_spans(draft, markers, sizes=SIZES):
    """Char spans of mined LLM-voice n-grams present in the draft."""
    return [(start, end) for n in sizes for gram, start, end in word_ngrams(draft, n)
            if gram in markers]


def to_clauses(text, spans):
    """Widen each span to its punctuation-delimited clause: (prev , . ; : ! ? … or newline, next one]."""
    out = []
    for a, b in spans:
        left = max((m.end() for m in CLAUSE_END.finditer(text, 0, a)), default=0)
        right = CLAUSE_END.search(text, b)
        out.append((left, right.start() if right else len(text)))
    return out


def mine_markers(pairs, keep_texts=(), sizes=SIZES, min_df=MIN_DF, ratio=RATIO,
                 keep_rate_max=KEEP_RATE_MAX):
    """LLM-voice n-grams: frequent in the drafts, rare in their human targets and in human keep rows.

    pairs: (draft, target) of the train non-keep rows. keep_texts: the human keep rows of the same
    split; a gram whose document rate there exceeds keep_rate_max times its draft rate is a topic,
    not a tic. Document frequency counts each gram once per row.
    """
    draft_df, target_df, keep_df = collections.Counter(), collections.Counter(), collections.Counter()
    for draft, target in pairs:
        for n in sizes:
            draft_df.update({gram for gram, _, _ in word_ngrams(nfc(draft), n)})
            target_df.update({gram for gram, _, _ in word_ngrams(nfc(target), n)})
    for text in keep_texts:
        for n in sizes:
            keep_df.update({gram for gram, _, _ in word_ngrams(nfc(text), n)})
    n_draft, n_keep = max(1, len(pairs)), max(1, len(keep_texts))
    out = {}
    for gram, count in draft_df.items():
        if count < min_df or count / (target_df.get(gram, 0) + 1) < ratio:
            continue
        if keep_rate_max is not None and keep_texts \
                and keep_df.get(gram, 0) / n_keep > keep_rate_max * count / n_draft:
            continue
        out[gram] = {'df_draft': count, 'df_target': target_df.get(gram, 0),
                     'df_keep': keep_df.get(gram, 0)}
    return out


def hunks(draft, target, merge=MERGE):
    """Non-equal difflib runs as (i1, i2, j1, j2) token ranges, neighbours joined per `merge`."""
    dt, tt = toks(draft), toks(target)
    matcher = difflib.SequenceMatcher(None, [tok for tok, _, _ in dt], [tok for tok, _, _ in tt],
                                      autojunk=False)
    out = []
    for op, i1, i2, j1, j2 in matcher.get_opcodes():
        if op == 'equal':
            continue
        if out and merge is not None:
            pi1, pi2, pj1, pj2 = out[-1]
            gap = [tok for tok, _, _ in dt[pi2:i1]]
            words = sum(1 for tok in gap if not tok.isspace())
            if (merge == 'ws' and words == 0) or (isinstance(merge, int) and words <= merge):
                out[-1] = (pi1, i2, pj1, j2)
                continue
        out.append((i1, i2, j1, j2))
    return dt, tt, out


def hunk_span(dt, i1, i2, text_len):
    """Char span of a hunk's draft side; an insertion is the zero-width point at the next token."""
    if i1 < i2:
        return dt[i1][1], dt[i2 - 1][2]
    pos = dt[i1][1] if i1 < len(dt) else text_len
    return pos, pos


def kept_hunks(dt, all_hunks, spans, text_len):
    """Hunks whose draft span overlaps a scan or marker span; an insertion must land strictly inside."""
    out = []
    for hunk in all_hunks:
        start, end = hunk_span(dt, hunk[0], hunk[1], text_len)
        if any(start < b and end > a for a, b in spans):
            out.append(hunk)
    return out


def assemble(dt, tt, keep):
    """Draft tokens with each kept hunk's draft range replaced by its target range; the rest verbatim."""
    parts, pos = [], 0
    for i1, i2, j1, j2 in keep:
        parts.append(''.join(tok for tok, _, _ in dt[pos:i1]))
        parts.append(''.join(tok for tok, _, _ in tt[j1:j2]))
        pos = i2
    parts.append(''.join(tok for tok, _, _ in dt[pos:]))
    return ''.join(parts)


def localise(draft, target, spans, merge=MERGE, widen='none'):
    """Draft with only the hunks overlapping a span replaced by the target's side.

    widen='clause' grows every span to its punctuation-delimited clause first, as the v4b seam fix
    does. Returns (localised text, kept hunks, all hunks).
    """
    if widen == 'clause':
        spans = to_clauses(draft, spans)
    dt, tt, all_hunks = hunks(draft, target, merge)
    keep = kept_hunks(dt, all_hunks, spans, len(draft))
    return assemble(dt, tt, keep), keep, all_hunks


def facts_ok(text, draft):
    return common.numbers(text) == common.numbers(draft) and common.names(text) == common.names(draft)


def touches_facts(tokens):
    """A hunk holding a digit or a capital letter may move a number or a name."""
    return any(ch.isdigit() or ch.isupper() for tok, _, _ in tokens for ch in tok)


def _drop(drops, detail, reason):
    if detail is not None:
        detail['reason'] = reason
    if drops is not None:
        drops[reason] = drops.get(reason, 0) + 1
    return None


def _words(tokens):
    return sum(1 for tok, _, _ in tokens if not tok.isspace())


def localize_row(draft, target, markers, register='', drops=None, detail=None, merge=MERGE,
                 widen='none'):
    """Localised target of one non-keep row, or None with the reason counted in `drops`.

    `detail`, when given, receives the drop reason, or the kept-hunk word sizes and the localised,
    human and length ratios of a kept row. widen='clause' grows each span to its clause first.
    """
    draft, target = nfc(draft), nfc(target)
    spans = scan_spans(draft, register) + marker_spans(draft, markers)
    if not spans:
        return _drop(drops, detail, 'loc_no_span')
    if widen == 'clause':
        spans = to_clauses(draft, spans)
    dt, tt, all_hunks = hunks(draft, target, merge)
    keep = kept_hunks(dt, all_hunks, spans, len(draft))
    if not keep:
        return _drop(drops, detail, 'loc_no_hunk')
    loc = assemble(dt, tt, keep)
    if not facts_ok(loc, draft):
        keep = [h for h in keep if not touches_facts(dt[h[0]:h[1]] + tt[h[2]:h[3]])]
        loc = assemble(dt, tt, keep)
        if not keep or not facts_ok(loc, draft):
            return _drop(drops, detail, 'loc_facts')
    if common.norm(loc) == common.norm(draft):
        return _drop(drops, detail, 'loc_unchanged')
    ratio = len(loc) / max(1, len(draft))
    if not LENGTH_BOUNDS[0] <= ratio <= LENGTH_BOUNDS[1]:
        return _drop(drops, detail, 'loc_length')
    if detail is not None:
        detail.update({
            'hunks': [max(_words(dt[i1:i2]), _words(tt[j1:j2])) for i1, i2, j1, j2 in keep],
            'edit': common.edit_ratio(draft, loc),
            'edit_human': common.edit_ratio(draft, target),
            'length': ratio,
        })
    return loc


def localize_items(items, markers, split, drops=None, widen='none'):
    """Rewrite reuse/soc/t1 targets; t2 and keep rows pass through unchanged.

    items: (row, draft, target) as to_halo.py's clean() returns them. Returns (items, records), a
    record being (split, kind, draft, target, localised or None, detail) for every localised kind.
    widen: 'none' or 'clause', passed through to localize_row.
    """
    out, records = [], []
    for row, draft, target in items:
        kind = row.get('kind') or ''
        if kind not in LOCALIZED_KINDS:
            out.append((row, draft, target))
            continue
        detail = {}
        loc = localize_row(draft, target, markers, row.get('register') or '', drops, detail,
                           widen=widen)
        records.append((split, kind, draft, target, loc, detail))
        if loc is not None:
            out.append((row, draft, loc))
    return out, records


def percentile(values, q):
    """Linear-interpolated percentile, rounded for the report."""
    if not values:
        return 0.0
    ordered = sorted(values)
    pos = (len(ordered) - 1) * q
    lo = int(pos)
    hi = min(lo + 1, len(ordered) - 1)
    return round(ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo), 3)


def summary(records, markers, drops=None, params=None):
    """report.json block: outcome counts, edit ratios and kept-hunk sizes of the localised rows."""
    rows_in, rows_kept = collections.Counter(), collections.Counter()
    by_kind, edit_rates, lengths, hunk_words = {}, {}, [], []
    for split, kind, draft, target, loc, detail in records:
        rows_in[split] += 1
        cell = by_kind.setdefault(split, {}).setdefault(
            kind, {'in': 0, 'kept': 0, '_edit': [], '_human': [], '_length': []})
        cell['in'] += 1
        if loc is None:
            reason = detail.get('reason')
            if reason:
                cell[reason[4:]] = cell.get(reason[4:], 0) + 1
            continue
        rows_kept[split] += 1
        cell['kept'] += 1
        edit, human = common.edit_ratio(draft, loc), common.edit_ratio(draft, target)
        length = len(loc) / max(1, len(draft))
        cell['_edit'].append(edit)
        cell['_human'].append(human)
        cell['_length'].append(length)
        loc_rates, human_rates = edit_rates.setdefault(split, ([], []))
        loc_rates.append(edit)
        human_rates.append(human)
        lengths.append(length)
        hunk_words.extend(detail.get('hunks') or [])
    for cells in by_kind.values():
        for cell in cells.values():
            for key, name in (('_edit', 'edit_localized'), ('_human', 'edit_human'),
                              ('_length', 'length_p50')):
                values = cell.pop(key)
                cell[name] = round(statistics.median(values), 3) if values else None
    return {
        'params': params or {},
        'markers': len(markers),
        'markers_by_n': {str(n): count for n, count in sorted(
            collections.Counter(len(gram.split()) for gram in markers).items())},
        'rows_in': dict(rows_in),
        'rows_kept': dict(rows_kept),
        'by_kind': by_kind,
        'dropped': {key: n for key, n in sorted(drops.items())
                    if key.startswith('loc_')} if drops else {},
        'mean_edit': {split: {'localized': round(statistics.mean(edits), 3),
                              'human': round(statistics.mean(human), 3)}
                      for split, (edits, human) in edit_rates.items()},
        'length_ratio': {'p5': percentile(lengths, 0.05), 'p50': percentile(lengths, 0.5),
                         'p95': percentile(lengths, 0.95)},
        'kept_hunks': {'n': len(hunk_words), 'p50': percentile(hunk_words, 0.5),
                       'p90': percentile(hunk_words, 0.9),
                       'max': max(hunk_words) if hunk_words else 0},
    }
