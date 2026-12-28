"""Cache frozen AuT outputs once. Keep the original PCM and split ID attached to every record."""
import os,sys,time,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from livecu.aut import *
from scipy.signal import resample_poly
torch.set_num_threads(2)
data=json.loads((ROOT/'data/speech.json').read_text('utf8'))
def targets():
    home=Path(os.environ['LOCALAPPDATA'])
    sys.path[:0]=[str(home/'Strata/install/third_party/llama.cpp/gguf-py'),str(home/'Programs/Strata/control/tools')]
    import gguf
    from strata_tokenizer import Tokenizer
    cfg=json.loads((home/'Strata/install/strata-qwen4-35b-a3b-ud-q4_k_m.json').read_text('utf8'))
    model=cfg['args'][3];tok=Tokenizer.from_gguf(model)
    labels=list(data['vocab'])+['Other']
    ids=[tok.encode(s,parse_special=False) for s in labels]
    assert all(len(x)==1 for x in ids),[(k,row) for k,row in zip(labels,ids) if len(row)!=1]
    gg=gguf.GGUFReader(model)
    weight=next(v for v in gg.tensors if v.name=='token_embd.weight')
    E=gguf.quants.dequantize(weight.data[[i[0] for i in ids]],weight.tensor_type)
    assert E.shape==(len(labels),2048) and np.isfinite(E).all()
    np.savez(ROOT/'models/targets.npz',tokens=np.asarray(ids).reshape(-1),labels=np.asarray(labels),E=E)
    print('targets',len(labels),E.dtype,'norm',np.linalg.norm(E,axis=1).mean(),flush=True)
def clip(row,aug):
    x=read(ROOT/row['file'])
    if not aug:return trim(x)
    rng=np.random.default_rng(5742+row['id']+55591*aug)
    x=trim(x,int(rng.integers(25,165)),int(rng.integers(25,225)))
    x=resample_poly(x,int(rng.integers(88,114)),100).astype('f4')
    x*=rng.uniform(.25,1.5)
    if aug%2==0:
        d=int(rng.integers(105,600));x[d:]+=x[:-d].copy()*rng.uniform(.08,.32)
    x+=np.float32(np.std(x)*rng.uniform(.008,.1))*rng.standard_normal(x.size,dtype='f4')
    return np.clip(x,-1.,1.)
def extract(aug=0):
    rows=[v for v in data['rows'] if not aug or v['split']=='train']
    storage=np.zeros((len(rows),64,2048),dtype='f2'); lens=np.zeros(len(rows),dtype='i4')
    order=sorted(range(len(rows)),key=lambda i:rows[i]['samples'])
    start=time.perf_counter()
    for i in range(0,len(rows),16):
        group=order[i:i+16]
        features=enc.features([logmel(clip(rows[j],aug)) for j in group])
        for j,f in zip(group,features):
            n=len(f);assert n<=64
            storage[j,:n]=f.cpu().numpy();lens[j]=n
        if i%320==0:print(aug,i,len(rows),round(time.perf_counter()-start,1),'s',flush=True)
    assert np.isfinite(storage).all()
    np.savez(ROOT/f'data/aut{aug}.npz',x=storage[:,:max(lens)].copy(),lengths=lens,ids=np.array([row['id'] for row in rows]))
    print('stored',aug,len(rows),min(lens),max(lens),flush=True)
if __name__=='__main__':
    targets()
    if '--targets' in sys.argv:sys.exit()
    enc=AuT('cuda:1')
    for a in [0,1,2]:
        if not (ROOT/f'data/aut{a}.npz').exists():extract(a)
