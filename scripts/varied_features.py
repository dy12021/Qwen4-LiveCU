"""Encode the additional grammar. Use the same fixed AuT and reject duplicates."""
from sequence_features import *
rows=[]
seen=set()
for fn in ('sequence','conversation','guard'):
    seen.update(x['sha'] for x in json.loads((ROOT/f'data/{fn}.json').read_text('utf8')))
for r in json.loads((ROOT/'data/varied-plan.json').read_text('utf8'))['utterances']:
    assert r['voice']!='Yaoyao' and r['split'] in ('train','dev')
    x=trim(read(ROOT/r['file']))
    h=hashlib.sha256(x.tobytes()).hexdigest()
    if h in seen or len(x)>106400:continue
    seen.add(h)
    rows.append(dict(r,id=len(rows),sha=h,samples=len(x)))
print('usable',len(rows),collections.Counter(v['group'] for v in rows))
(ROOT/'data/varied.json').write_text(json.dumps(rows,ensure_ascii=False),'utf8')
enc=AuT('cuda:1')
for i in (0,1):
    if not (ROOT/f'data/varied-feat-{i}.npz').exists():extract(rows,i,enc,'varied')
