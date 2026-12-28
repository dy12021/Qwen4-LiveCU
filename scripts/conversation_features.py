"""Encode only training and development conversation phrases. Never load a blind waveform here."""
from sequence_features import *
plan=json.loads((ROOT/'data/conversation-plan.json').read_text('utf8'))['utterances']
base=json.loads((ROOT/'data/sequence.json').read_text('utf8'))
ban={r['sha'] for r in base}
skip={r['text'] for r in base}
rows=[]
for r in plan:
    if r['split']=='blind':continue
    x=trim(read(ROOT/r['file']))
    h=hashlib.sha256(x.tobytes()).hexdigest()
    if h in ban:continue
    assert r['text'] not in skip and r['voice'] in ('Huihui','Kangkang')
    ban.add(h)
    rows.append(dict(r,id=len(rows),sha=h,samples=len(x)))
assert all(min(r['units'])>0 for r in rows)
print('usable',len(rows),collections.Counter(v['split'] for v in rows))
(ROOT/'data/conversation.json').write_text(json.dumps(rows,ensure_ascii=False),'utf8')
enc=AuT('cuda:1')
for i in [0,1]:
    if not (ROOT/f'data/dialog-feat-{i}.npz').exists():extract(rows,i,enc,'dialog')
