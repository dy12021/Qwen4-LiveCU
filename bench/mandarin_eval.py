"""Out-of-speaker and out-of-domain test. No training or threshold fitting here."""
from pathlib import Path
import sys,os,json,collections,time,hashlib
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.mandarin import decode,folder
from livecu.speech import *
from livecu.pcm import chunks
def pcm_events(x):
    found=[]
    seg=Segmenter(lambda t:1,lambda p:found.append(p) if p.final and not p.reason else None)
    for i,a in enumerate(chunks(np.pad(x,(1600,6400)))):seg.push(a,i*.020)
    seg.finish()
    return found
def evaluate(front,rows):
    out=[]
    for r in rows:
        x=decode(r)
        pieces=pcm_events(x)
        a=dict(id=r['id'],text=r['text'],target=r['target'],group=r['group'],segments=len(pieces))
        if len(pieces)==1:
            for mode in ('direct','free','word'):
                s=front.process(pieces[0].samples,mode)
                correct=(s.preview==r['target'] if mode!='free' else s.preview==r['text'])
                a[mode]=dict(preview=s.preview,decision=s.decision,exact=correct,accepted=s.executable,detail=s.detail)
        out.append(a)
    return out
if __name__=='__main__':
    rows=json.loads((folder/'index.json').read_text('utf8'))['rows']
    assert all((folder/r['file']).exists() for r in rows)
    guard='--guard' in sys.argv
    if guard:rows+=json.loads((folder/'negative.json').read_text('utf8'))
    front=Frontend(guard='domain-gate.safetensors' if guard else False,projector='bridge-sequence.safetensors')
    summary=[]
    results=evaluate(front,rows)
    for group in ['command','halt','noun']+(['new_negative'] if guard else []):
        group_rows=[r for r in results if r['group']==group]
        print(group,len(group_rows),'segments',collections.Counter(r['segments'] for r in group_rows))
        for mode in ['direct','free','word']:
            t=[r[mode] for r in group_rows if mode in r]
            stat=dict(group=group,mode=mode,n=len(group_rows),exact=sum(q['exact'] for q in t),accepted=sum(q['accepted'] for q in t),accepted_exact=sum(q['accepted'] and q['exact'] for q in t))
            summary.append(stat)
            print(stat,flush=True)
        print('unmatched',[(r['text'],r['direct']['preview'],r['direct']['decision']) for r in group_rows if 'direct' in r and not r['direct']['exact']][:16],flush=True)
    (ROOT/('results/mandarin-guard.json' if guard else 'results/mandarin.json')).write_text(json.dumps(dict(summary=summary,rows=results),ensure_ascii=False,indent=1),'utf8')
