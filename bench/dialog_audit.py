"""Measure disposition on all terminal segments using single-utterance AuT just like the console.
Select on dev only. Run --blind once after freezing the choice. Never issue a click in this script.
"""
import sys,json,collections,numpy as np,hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from livecu.aut import AuT,torch,ROOT
from livecu.sequence import SequenceBridge
from livecu.guard import DomainGate
from livecu.pcm import read,trim,chunks,FRAME
from livecu.speech import Segmenter
from scripts.mandarin import decode,folder
torch.set_num_threads(2)
tail_ms=int(sys.argv[2]) if len(sys.argv)>2 else 660
varied='--varied' in sys.argv
suffix=('' if tail_ms==320 else '-'+str(tail_ms))+('-varied' if varied else '')
def partition(phase):
    if phase=='independent':
        for r in json.loads((ROOT/'data/independent-plan.json').read_text('utf8'))['utterances']:
            yield 'independent',r,read(ROOT/r['file'])
        return
    if phase=='blind':
        for r in json.loads((ROOT/'data/conversation-plan.json').read_text('utf8'))['utterances']:
            if r['split']=='blind':yield 'blind',r,read(ROOT/r['file'])
        return
    if phase=='dev':
        for design in (('conversation','sequence','guard','varied') if varied else ('conversation','sequence','guard')):
            for r in json.loads((ROOT/f'data/{design}.json').read_text('utf8')):
                if r['split'].replace('guard_','')=='dev' or (design=='sequence' and r['split']=='train' and r['group']!='basic' and int(r['sha'][:6],16)%23==0):
                    yield design,r,read(ROOT/r['file'])
        return
    for f in ('index.json','negative.json'):
        d=json.loads((folder/f).read_text('utf8'))
        for r in d['rows'] if isinstance(d,dict) else d:
            yield 'human-'+r['group'],r,decode(r)
    for r in json.loads((ROOT/'data/sequence.json').read_text('utf8')):
        if r['split'] in ('extra','test'):yield r['split'],r,read(ROOT/r['file'])
def final_segments(x):
    x=trim(x,120,90)
    events=[]
    s=Segmenter(lambda t:1, lambda p:events.append(p) if p.final else None,tail_ms=tail_ms)
    for i,a in enumerate(chunks(np.pad(x,(0,(s.tail+1)*FRAME)))):s.push(a,i*.02)
    return events
def decision(net,x):
    h,d=net.project(x)
    return dict(label=d['preview'],ok=bool(d['min_cos']>=.73 and d['min_gap']>=.105 and d['length_score']>=.68 and d['aux_agrees'] and d['preview'] not in ('Stop','Other')),
                similarity=round(d['min_cos'],4))
def outcome(items,model,gate):
    return [item[model]['label'] for item in items if item[model]['ok'] and item[gate]>=.5]
def metrics(rows,mode):
    eligible=[r for r in rows if r['positive']]
    good=sum(r['actions'][mode]==[r['target']] for r in eligible)
    missed=sum(not r['actions'][mode] for r in eligible)
    errors=len(eligible)-good-missed
    bad=sum(bool(r['actions'][mode]) for r in rows if not r['positive'])
    return dict(total=len(rows),eligible=len(eligible),good=good,miss=missed,wrong=errors,false_permit=bad,score=good-2*(errors+bad))
def main(phase):
    assert phase in ('dev','blind','test','independent')
    path=ROOT/f'results/audit-{phase}{suffix}.json'
    target=None
    if phase!='dev':target=json.loads((ROOT/f'results/audit-dev{suffix}.json').read_text('utf8'))['chosen']
    device='cuda:0'
    models={'v1':'bridge-sequence.safetensors','v2':'bridge-dialog.safetensors','g1':'domain-balanced.safetensors','g2':'domain-dialog.safetensors'}
    if varied:models={'v2':'bridge-dialog.safetensors','v3':'bridge-varied.safetensors','g1':'domain-balanced.safetensors','g3':'domain-varied.safetensors'}
    digests={k:hashlib.sha256((ROOT/'models'/item).read_bytes()).hexdigest() for k,item in models.items()}
    if target:assert digests==json.loads((ROOT/f'results/audit-dev{suffix}.json').read_text('utf8'))['sha256']
    nets={k:SequenceBridge.open(device,v) for k,v in models.items() if k.startswith('v')}
    guards={k:DomainGate.open(device,v) for k,v in models.items() if k.startswith('g')}
    mode_list=[m+g for m in nets for g in guards]
    enc=AuT(device);rows=[]
    for group,r,raw in partition(phase):
        segments=final_segments(raw);items=[]
        for p in segments:
            if p.reason:continue
            x=enc(p.samples)
            items.append({**{m:decision(net,x) for m,net in nets.items()},**{g:net.score(x) for g,net in guards.items()}})
        record=dict(set=group,kind=r['group'],id=r['id'],text=r['text'],target=r['target'],positive=r['target'] not in ('Stop','Other'),
                    parts=len(segments),diagnostics=items,actions={k:outcome(items,k[:2],k[2:]) for k in mode_list})
        rows.append(record)
        if len(rows)%320==0:print('evaluated',phase,len(rows),flush=True)
    summary={}
    for group in sorted({r['set'] for r in rows})+['all']:
        subset=[r for r in rows if group=='all' or r['set']==group]
        summary[group]={k:metrics(subset,k) for k in mode_list}
        if phase=='dev':
            print(group,[(k,d['good'],d['wrong'],d['false_permit'],d['score']) for k,d in summary[group].items()],flush=True)
    if target is None:target=max(mode_list,key=lambda k:summary['all'][k]['score'])
    by_category={k:metrics([v for v in rows if v['kind']==k],target) for k in sorted({r['kind'] for r in rows})}
    print('model',target,flush=True)
    for group,details in summary.items():print(group,details[target],flush=True)
    if phase in ('blind','independent'):print('by category',by_category,flush=True)
    path.write_text(json.dumps(dict(phase=phase,tail_ms=tail_ms,sha256=digests,chosen=target,summary=summary,categories=by_category,rows=rows),ensure_ascii=False,indent=1),'utf8')
if __name__=='__main__':main(sys.argv[1] if len(sys.argv)>1 else 'dev')
