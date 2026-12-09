#!/usr/bin/env python3
"""Build a blind A/B sheet from social pairs: the human original (target) against its LLM draft.

Rows of data/soc-pairs.verified.jsonl are filtered by split and register, sampled round-robin
over source and then over generator within separate social-post and social-comment quotas, and
written as <out-dir>/soc-sheet.md, soc-sheet.key.json and soc-sheet.jsonl. Only the key records
which side is the draft.
"""
import argparse
import json
import random
import sys
from collections import Counter, deque
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from common import load_jsonl  # noqa: E402

REGISTERS = ('social-post', 'social-comment')
SIDES = ('A', 'B')


def warn(message):
    print(f'warning: {message}', file=sys.stderr)


def eligible(rows, splits):
    """Rows usable in the sheet: social pair, wanted split, draft and target differ."""
    out = []
    for row in rows:
        if row.get('kind') != 'soc' or row.get('register') not in REGISTERS:
            continue
        if splits and row.get('split') not in splits:
            continue
        draft, target = (row.get('draft') or '').strip(), (row.get('target') or '').strip()
        if not draft or not target or draft == target:
            continue
        out.append(row)
    return out


def stratified(rows, quota, rng):
    """One row per source per pass, rotating generators inside each source."""
    by_source = {}
    for row in rows:
        by_source.setdefault(row.get('source') or '', {}).setdefault(
            row.get('generator') or '', []).append(row)
    sources = sorted(by_source)
    rng.shuffle(sources)
    order, queues = {}, {}
    for source in sources:
        names = sorted(by_source[source])
        rng.shuffle(names)
        order[source] = names
        queues[source] = {}
        for name in names:
            rng.shuffle(by_source[source][name])
            queues[source][name] = deque(by_source[source][name])
    cursor = {source: 0 for source in sources}
    picks = []
    while len(picks) < quota:
        moved = False
        for source in sources:
            if len(picks) >= quota:
                break
            names = order[source]
            for step in range(len(names)):
                i = (cursor[source] + step) % len(names)
                queue = queues[source][names[i]]
                if queue:
                    picks.append(queue.popleft())
                    cursor[source] = (i + 1) % len(names)
                    moved = True
                    break
        if not moved:
            break
    return picks


def one_line(text):
    return ' '.join(str(text).split())


def write_sheet(out_dir, picks, rng):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    n_items = sum(len(rows) for rows in picks.values())
    lines = [
        '# Bản che mắt: so sánh hai bản văn mạng xã hội',
        '',
        f'Có {n_items} mục. Mỗi mục có hai bản A và B: một bản do người viết, một bản do AI viết '
        'lại; thứ tự được xếp ngẫu nhiên và không bản nào được đánh dấu.',
        'Chỉ đọc tệp này. Không mở, tìm hay tham khảo bất kỳ tệp nào khác.',
        'Văn người viết trên mạng xã hội có thể sai chính tả, viết tắt, thiếu dấu hoặc xuống dòng '
        'tùy ý — đó là chuyện bình thường, không phải lỗi cần trừ điểm.',
        '',
        'Trả lời mỗi mục đúng một dòng, theo mẫu:',
        '`N: A|B, Có|Không, Có|Không`',
        '',
        '1. Bản nào đọc giống do người viết hơn là do AI viết? Chọn A hoặc B.',
        '2. Hai bản có cùng thông tin không (số liệu, tên riêng, sự kiện, ý chính)? `Có` khi giữ '
        'nguyên thông tin; `Không` khi có ý được thêm hoặc bị mất. Nếu `Không`, ghi vắn tắt vài '
        'chữ nêu chỗ khác nhau sau dấu `;` ở cuối dòng.',
        '3. Ở bản bạn không chọn, có cụm nào đọc như dịch sát từ tiếng Anh hoặc như thói quen của '
        'AI không? `Có` hoặc `Không`.',
        '',
        'Ví dụ: `1: B, Có, Không`',
        '',
    ]
    key, meta, n = {}, [], 0
    for register, rows in picks.items():
        for row in rows:
            n += 1
            draft_side = rng.choice(SIDES)
            draft, target = one_line(row['draft']), one_line(row['target'])
            a, b = (draft, target) if draft_side == 'A' else (target, draft)
            lines += [f'## Mục {n}.', f'A: {a}', f'B: {b}', '']
            key[str(n)] = {'id': row['id'], 'draft_side': draft_side}
            meta.append({'id': row['id'], 'register': register,
                         'source': row.get('source') or '',
                         'generator': row.get('generator') or ''})
    (out_dir / 'soc-sheet.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    (out_dir / 'soc-sheet.key.json').write_text(
        json.dumps(key, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
    with (out_dir / 'soc-sheet.jsonl').open('w', encoding='utf-8') as handle:
        for row in meta:
            handle.write(json.dumps(row, ensure_ascii=False) + '\n')
    return {'items': n, 'by_register': dict(Counter(row['register'] for row in meta))}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--pairs', default='data/soc-pairs.verified.jsonl',
                    help='verified social pairs jsonl')
    ap.add_argument('--n-posts', type=int, default=30, help='social-post items to sample')
    ap.add_argument('--n-comments', type=int, default=30, help='social-comment items to sample')
    ap.add_argument('--seed', type=int, default=7, help='sampling and side-assignment seed')
    ap.add_argument('--out-dir', default='results/judge',
                    help='dir for soc-sheet.md, soc-sheet.key.json and soc-sheet.jsonl')
    ap.add_argument('--splits', default='train,dev', help='comma-separated splits to read')
    args = ap.parse_args(argv)

    pairs = Path(args.pairs)
    if not pairs.is_file():
        sys.exit(f'missing {pairs}')
    splits = {part.strip() for part in args.splits.split(',') if part.strip()}
    quotas = {'social-post': args.n_posts, 'social-comment': args.n_comments}
    by_register = {}
    for row in eligible(load_jsonl(pairs), splits):
        by_register.setdefault(row['register'], []).append(row)
    rng = random.Random(args.seed)
    picks = {}
    for register in REGISTERS:
        picks[register] = stratified(by_register.get(register, []), quotas[register], rng)
        if len(picks[register]) < quotas[register]:
            warn(f'{register}: {len(picks[register])}/{quotas[register]} items, candidates ran out')
    if not any(picks.values()):
        sys.exit(f'no eligible social pairs in {pairs}')
    summary = write_sheet(args.out_dir, picks, rng)
    print(f"{summary['items']} items -> {Path(args.out_dir) / 'soc-sheet.md'} "
          f"({summary['by_register']}); judges answer: N: A|B, Có|Không, Có|Không")
    return 0


if __name__ == '__main__':
    sys.exit(main())
