#!/usr/bin/env python3
"""Assemble the clean holdout3: all clean core-register rows, social-comment fill to 120."""
import hashlib, json, re, sys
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
core = ('bao','blog','forum','ke','social-post')
train = norm('\n'.join(as_text(r.get('prompt')) for p in ('data/halo-v6/train.jsonl','data/halo-v7/train.jsonl') for r in load(ROOT/p)))
clean_ids = {r['id'] for r in load(HERE/'clean-pool-ids.jsonl')}
rows = [r for r in load(HERE/'llm-texts-all2.jsonl') if r['human_id'] in clean_ids]
core_rows = [r for r in rows if r['register'] in core]
sc_rows = sorted([r for r in rows if r['register']=='social-comment'], key=lambda r: r['id'])
need = max(0, 120 - len(core_rows))
gen_target = Counter(r['generator'] for r in core_rows)
picked = []
pool = {'sail': [r for r in sc_rows if 'Sailor' in r['generator']],
        'phi': [r for r in sc_rows if 'Sailor' not in r['generator']]}
while len(picked) < need and (pool['sail'] or pool['phi']):
    sail_total = gen_target['sail/Sailor2-20B-Chat'] + sum(1 for r in picked if 'Sailor' in r['generator'])
    phi_total = gen_target['microsoft/phi-4'] + sum(1 for r in picked if 'Sailor' not in r['generator'])
    order = ('sail','phi') if sail_total <= phi_total else ('phi','sail')
    for name in order:
        if pool[name] and len(picked) < need:
            picked.append(pool[name].pop(0)); break
    else:
        break
final = core_rows + picked
final.sort(key=lambda r: (core.index(r['register']) if r['register'] in core else 9, r['id']))
with open(HERE/'clean-120.jsonl','w',encoding='utf-8') as f:
    for r in final:
        f.write(json.dumps({'id':r['id'],'register':r['register'],'task':r['task'],'generator':r['generator'],'draft':r['text'],'human_text':r['human_text']},ensure_ascii=False)+'\n')
final2 = load(HERE/'clean-120.jsonl')
md5 = hashlib.md5((HERE/'clean-120.jsonl').read_bytes()).hexdigest()
hits = sum(1 for r in final2 if norm(r['human_text']) in train)
print('core', len(core_rows), 'sc picked', len(picked), 'rows', len(final2), 'md5', md5, 'train hits', hits)
print('registers', dict(sorted(Counter(r['register'] for r in final2).items())))
print('generators', dict(sorted(Counter(r['generator'] for r in final2).items())))
