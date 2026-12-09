#!/usr/bin/env python3
"""Rebuild holdout3 prompts excluding every human text that appears in data/halo-v6/train.jsonl."""
import json, re, sys
from collections import Counter, defaultdict
from pathlib import Path
HERE = Path(__file__).resolve().parent
NATURAL = HERE.parent
ROOT = NATURAL.parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(NATURAL))
import common, make_prompts

def load(p): return [json.loads(l) for l in open(p, encoding='utf-8') if l.strip()]
def as_text(v):
    if isinstance(v,str): return v
    if isinstance(v,list): return '\n'.join(as_text(x) for x in v)
    if isinstance(v,dict): return as_text(v.get('content') or '')
    return ''
norm = lambda s: re.sub(r'\s+',' ',s).strip()

train = norm('\n'.join(as_text(r.get('prompt')) for r in load(ROOT/'data/halo-v6/train.jsonl')))
used = {r['human_id'] for r in load(HERE/'used.jsonl')}
used |= {r['human_id'] for r in load(NATURAL/'modeb/holdout2/items.jsonl')}
items, dropped = make_prompts.gather(make_prompts.PoolGuard(ROOT/'data/eval-pool.jsonl'))
for it in items: it['split'] = make_prompts.split_of(it['base'], 13)
pool = [it for it in items if it['split']=='holdout' and it['id'] not in used]
clean = [it for it in pool if norm(it['text']) not in train]
print('pool after used:', len(pool), 'after train filter:', len(clean))
groups = defaultdict(list)
for it in clean: groups[it['register']].append(it)
for reg in make_prompts.REGISTERS:
    print(' ', reg, len(groups.get(reg, [])))
picked = make_prompts.pick_register(groups, 200, 13, 'holdout')
posts = [it for it in clean if it['register']=='social-post' and 6 <= len(it['text'].split()) <= 250]
rng = __import__('random').Random(13)
rows = [make_prompts.build_prompt(it, 13, posts, rng) for it in picked]
with open(HERE/'prompts3.jsonl','w',encoding='utf-8') as f:
    for r in rows: f.write(json.dumps(r,ensure_ascii=False)+'\n')
print('wrote', len(rows), 'tasks', dict(Counter(r['task'] for r in rows)),
      'registers', dict(Counter(r['register'] for r in rows)))
