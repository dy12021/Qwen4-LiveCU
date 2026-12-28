"""Fixed mapping from the SenseVoiceSmall CTC unit inventory to Qwen4's native embedding table.
Does not train on the evaluation phrases. The table is only used for a distribution over CTC units.
"""
import sys,os,collections
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from livecu.engine import *
sys.path.insert(0,str(local/'Strata/install/third_party/llama.cpp/gguf-py'))
import gguf
from strata_tokenizer import Tokenizer
if __name__=='__main__':
    model=config()['args'][3]
    tok=Tokenizer.from_gguf(model)
    pieces=[a.rsplit(' ',1) for a in (ROOT/'models/sense-tokens.txt').read_text('utf8').splitlines()]
    assert len(pieces)==25055 and all(int(t[1])==i for i,t in enumerate(pieces))
    mapped=[tok.encode(s.replace('▁',' '),parse_special=False) if 3<=i<24884 else [] for i,(s,_) in enumerate(pieces)]
    width=max(map(len,mapped))
    print(width,collections.Counter(map(len,mapped)),flush=True)
    indices=sorted(set(i for v in mapped for i in v))
    reverse={v:j for j,v in enumerate(indices)}
    code=np.full((len(pieces),width),-1,np.int32)
    for j,x in enumerate(mapped):code[j,:len(x)]=[reverse[t] for t in x]
    gg=gguf.GGUFReader(model)
    w=next(v for v in gg.tensors if v.name=='token_embd.weight')
    bank=np.empty((len(indices),2048),dtype='f4')
    for i in range(0,len(indices),512):
        bank[i:i+512]=gguf.quants.dequantize(w.data[indices[i:i+512]],w.tensor_type)
    assert np.isfinite(bank).all()
    np.savez(ROOT/'models/posterior.npz',codes=code,ids=np.array(indices),lens=np.array(list(map(len,mapped))),bank=bank.astype('f2'))
    print('bank',bank.shape)
