#!/usr/bin/env python3
"""Generate prompts for clean-pool items still missing drafts (core registers + social-comment fill)."""
import hashlib, json, random, re, sys
from collections import Counter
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
train = norm('\n'.join(as_text(r.get('prompt')) for p in ('data/halo-v6/train.jsonl','data/halo-v7/train.jsonl') for r in load(ROOT/p)))
used = {r['human_id'] for r in load(HERE/'used.jsonl')}
used |= {r['human_id'] for r in load(NATURAL/'modeb/holdout2/items.jsonl')}
items, _ = make_prompts.gather(make_prompts.PoolGuard(ROOT/'data/eval-pool.jsonl'))
for it in items: it['split'] = make_prompts.split_of(it['base'], 13)
pool = [it for it in items if it['split']=='holdout' and it['id'] not in used]
clean = [it for it in pool if norm(it['text']) not in train]
with open(HERE/'clean-pool-ids.jsonl','w',encoding='utf-8') as f:
    for it in clean: f.write(json.dumps({'id':it['id'],'register':it['register']},ensure_ascii=False)+'\n')
prompt_ids = {r['human_id'] for r in load(HERE/'prompts.jsonl')} | {r['human_id'] for r in load(HERE/'prompts2.jsonl')}
core = ('bao','blog','forum','ke','social-post')
missing_core = [it for it in clean if it['register'] in core and it['id'] not in prompt_ids]
sc_pool = sorted([it for it in clean if it['register']=='social-comment' and it['id'] not in prompt_ids],
                 key=lambda it: hashlib.md5(('holdout3-sc|'+it['id']).encode()).hexdigest())[:20]
picked = missing_core + sc_pool
posts = [it for it in clean if it['register']=='social-post' and 6 <= len(it['text'].split()) <= 250]
rng = random.Random(13)
rows = [make_prompts.build_prompt(it, 13, posts, rng) for it in picked]
def s01(*parts):
    raw='|'.join(map(str,parts)).encode()
    return int.from_bytes(hashlib.blake2b(raw,digest_size=8).digest(),'big')/2**64
sail=[r for r in rows if s01('generator-h',13,r['id'])<0.5]
phi=[r for r in rows if s01('generator-h',13,r['id'])>=0.5]
for name,data in (('sail',sail),('phi',phi)):
    with open(HERE/f'prompts3-{name}.jsonl','w',encoding='utf-8') as f:
        for r in data: f.write(json.dumps(r,ensure_ascii=False)+'\n')
print('picked', len(rows), 'registers', dict(Counter(r['register'] for r in rows)), 'sail', len(sail), 'phi', len(phi))
