"""Freeze AuT. Extract ordered features, Q4 token targets, and disjoint test metadata."""
from pathlib import Path
import sys,json,os,time,hashlib,collections
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from livecu.aut import *
from scipy.signal import resample_poly
torch.set_num_threads(2)
def dictionary(rows):
    home=Path(os.environ['LOCALAPPDATA'])
    sys.path[:0]=[str(home/'Strata/install/third_party/llama.cpp/gguf-py'),str(home/'Programs/Strata/control/tools')]
    import gguf
    from strata_tokenizer import Tokenizer
    cfg=json.loads((home/'Strata/install/strata-qwen4-35b-a3b-ud-q4_k_m.json').read_text('utf8'))
    model=cfg['args'][3];tok=Tokenizer.from_gguf(model)
    ts={s:tok.encode(s,parse_special=False) for s in set(r['target'] for r in rows)}
    # Include the token of every single-word control in the training dictionary, never a full answer key.
    known={i for r in rows if r['split']=='train' for i in ts[r['target']]}
    indices=sorted(known)
    rev={n:k+1 for k,n in enumerate(indices)}
    labels=['<pad>']+[tok.decode([i]) for i in indices]
    gg=gguf.GGUFReader(model)
    weight=next(v for v in gg.tensors if v.name=='token_embd.weight')
    E=gguf.quants.dequantize(weight.data[indices],weight.tensor_type)
    assert E.shape==(len(indices),2048) and np.isfinite(E).all()
    E=np.concatenate([np.zeros((1,2048),'f4'),E],axis=0)
    for r in rows:r['units']=[rev.get(n,-1) for n in ts[r['target']]]
    np.savez(ROOT/'models/sequence-targets.npz',tokens=np.asarray([-1]+indices),labels=np.asarray(labels),E=E)
    print(len(labels),'tokens, unseen units',collections.Counter(r['target'] for r in rows if -1 in r['units']),'max',max(len(r['units']) for r in rows),flush=True)
def extract(rows,aug,enc,prefix='seq'):
    out=ROOT/f'data/{prefix}-feat-{aug}.npz'
    which=[i for i,r in enumerate(rows) if not aug or r['split']=='train']
    order=sorted(which,key=lambda i:rows[i]['samples'])
    store={};start=time.perf_counter()
    def prepare(i):
        r=rows[i]
        x=read(ROOT/r['file'])
        if not aug:return logmel(trim(x))
        rng=np.random.default_rng(474721+aug*54931+i)
        x=trim(x,int(rng.integers(15,135)),int(rng.integers(10,220)))
        x=resample_poly(x,int(rng.integers(88,114)),100).astype('f4')
        if rng.random()<.65:
            d=int(rng.integers(170,870));x[d:]+=x[:-d].copy()*rng.uniform(.06,.35)
        x+=x.std()*rng.uniform(.008,.11)*rng.standard_normal(len(x),dtype='f4')
        return logmel(np.clip(x*rng.uniform(.25,1.35),-1,1).astype('f4'))
    for j in range(0,len(order),24):
        keys=order[j:j+24]
        feats=enc.features([prepare(i) for i in keys])
        for k,f in zip(keys,feats):store[k]=f.half().cpu().numpy()
        if j%1200==0:print('feat',aug,j,len(order),round(time.perf_counter()-start,1),'s',flush=True)
    sizes=np.array([len(store[i]) for i in which],dtype='i4')
    packed=np.concatenate([store.pop(i) for i in which])
    if not np.isfinite(packed).all():raise ValueError('invalid feature')
    np.savez(out,x=packed,ids=which,lens=sizes)
    print(out.name,'saved',packed.shape,'max',max(sizes),'elapsed',round(time.perf_counter()-start,2),flush=True)
if __name__=='__main__':
    plan=json.loads((ROOT/'data/seq-plan.json').read_text('utf8'))['utterances']
    rows=[];unique={}
    for i,r in enumerate(plan):
        p=ROOT/r['file']
        x=trim(read(p))
        h=hashlib.sha256(x.tobytes()).hexdigest()
        if h in unique:
            if unique[h]['target']!=r['target']:raise ValueError((r,unique[h]))
            continue
        unique[h]=r
        rows.append(dict(r,sha=h,id=len(rows),samples=len(x)))
    print('trimmed, unique',len(rows),'duplicates',len(plan)-len(rows))
    assert not {s['target'] for s in rows if s['group']=='pair' and s['split']=='test'}&{s['target'] for s in rows if s['split']=='train' and s['group']=='pair'}
    assert not {s['voice'] for s in rows if s['split']=='test'}&{s['voice'] for s in rows if s['split']=='train'}
    dictionary(rows)
    (ROOT/'data/sequence.json').write_text(json.dumps(rows,ensure_ascii=False),'utf8')
    if '--dict-only' not in sys.argv:
        enc=AuT('cuda:1')
        for a in [0,1]:
            if not (ROOT/f'data/seq-feat-{a}.npz').is_file():extract(rows,a,enc)
