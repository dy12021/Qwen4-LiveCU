"""Use frozen embeddings from the same verified AuT; do not open any held-out human sound."""
from sequence_features import *
plan=json.loads((ROOT/'data/guard-plan.json').read_text('utf8'))['utterances']
rows=[];seen=set()
for r in plan:
    x=trim(read(ROOT/r['file']))
    h=hashlib.sha256(x.tobytes()).hexdigest()
    if h in seen:continue
    seen.add(h)
    rows.append(dict(r,id=len(rows),sha=h,samples=len(x)))
assert not {v['text'] for v in rows if v['split']=='guard_dev'}&{v['text'] for v in rows if v['split']=='guard_train'}
(ROOT/'data/guard.json').write_text(json.dumps(rows,ensure_ascii=False),'utf8')
# aug 9 and 10 were deliberately left unused by the main training set.
for r in rows:
    if r['split']=='guard_train':r['split']='train'
enc=AuT('cuda:1')
def features(aug):
    order=sorted([i for i,r in enumerate(rows) if not aug or r['split']=='train'],key=lambda i:rows[i]['samples'])
    data=[]
    for j in range(0,len(order),32):
        m=[]
        for i in order[j:j+32]:
            x=trim(read(ROOT/rows[i]['file']))
            if aug:
                rng=np.random.default_rng(8927+i)
                x=resample_poly(x,int(rng.integers(88,114)),100).astype('f4')
                x=np.clip(x*rng.uniform(.25,1.35)+rng.standard_normal(len(x),dtype='f4')*x.std()*rng.uniform(.007,.1),-1,1).astype('f4')
            m.append(logmel(x))
        data.extend([s.cpu().half().numpy() for s in enc.features(m)])
        if j%2048==0:print(aug,j,len(order),flush=True)
    np.savez(ROOT/f'data/guard-feat-{aug}.npz',x=np.concatenate(data),lens=np.array(list(map(len,data))),ids=np.array(order))
features(0);features(1)
