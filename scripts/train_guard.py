"""Train the open-set veto only. Fixed operating point p>=.5. No real evaluation samples loaded here."""
from pathlib import Path
import json,sys,collections,random
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from livecu.guard import *
from safetensors.torch import save_file
seed=2110;torch.manual_seed(seed);random.seed(seed);np.random.seed(seed)
device='cuda:1';torch.cuda.set_device(device)
torch.backends.cuda.matmul.allow_tf32=True;torch.set_num_threads(2)
model=DomainGate().to(device)
with np.load(ROOT/'models/sequence-targets.npz') as a:
    labels=a['labels'].tolist()
assert len(labels)==327
varied='--varied' in sys.argv
dialog='--dialog' in sys.argv or varied
balanced='--balanced' in sys.argv or dialog
X=[];base=[];size=[];active=[];aux=[];part=[];short=[];offset=0
filename='domain-balanced.safetensors' if balanced else 'domain-gate.safetensors'
if dialog:filename='domain-dialog.safetensors'
if varied:filename='domain-varied.safetensors'
from packed import packed
keys=['seq','guard']+(['dialog'] if dialog else [])+(['varied'] if varied else [])
data,spans=packed(ROOT,[(k,i) for k in keys for i in (0,1)],device)
files=dict(seq='sequence',dialog='conversation',guard='guard',varied='varied')
for key,aug,path,lens,ids in spans:
    rows=json.loads((ROOT/f'data/{files[key]}.json').read_text('utf8'))
    base.extend((offset+np.cumsum(lens)-lens).tolist());offset+=int(lens.sum())
    size.extend(lens.tolist())
    for i in ids:
        r=rows[i]
        positive=r['target'] not in ('Stop','Other')
        # In the third variant the veto models domain relevance. Polarity remains the projector's task.
        if varied and key!='guard' and r['group'] not in ('halt','other'):positive=True
        active.append(int(positive))
        short.append(positive and r['group']=='basic' and len(r['text'])<=4)
        aux.append(max(0,r['units'][0]) if key!='guard' else labels.index('Other'))
        split=r['split'].replace('guard_','')
        if split=='train' and key=='seq' and r['group']!='basic' and int(r['sha'][:6],16)%23==0:split='dev'
        part.append('skip' if aug==1 and split!='train' else split)
torch.cuda.empty_cache()
A,B,Y,U=[torch.tensor(v,device=device) for v in (base,size,active,aux)]
phase={k:np.array([j for j,name in enumerate(part) if k==name]) for k in ['train','dev','test','extra']}
sizes=np.array(size);train=phase['train']
if balanced:
    short_idx=train[np.asarray(short)[train]]
    print('upweight',len(short_idx),'internal short commands',flush=True)
    train=np.concatenate([train,np.repeat(short_idx,7 if dialog else 4)])
groups=[train[((sizes[train]+15)//16)==j] for j in sorted(set((sizes[train]+15)//16))]
assert sum(map(len,groups))==len(train)
def batch(ix):
    t=int((max(sizes[ix])+7)//8)*8;ids=torch.as_tensor(ix,device=device)
    n=B[ids]
    x=data[A[ids,None]+torch.arange(t,device=device)[None,:].clamp(max=n[:,None]-1)]
    return x.float(),n,Y[ids],U[ids]
@torch.no_grad()
def check(k):
    model.eval()
    scores=[];truth=[]
    for a in range(0,len(phase[k]),192):
        x,n,y,u=batch(phase[k][a:a+192])
        logit,_=model(x,n)
        scores.extend(logit.softmax(-1)[:,1].tolist());truth.extend(y.tolist())
    pos=np.array(truth)==1;test=np.array(scores)>=.5
    return dict(n=len(truth),positive=sum(truth),true_positive=int(np.sum(pos&test)),false_positive=int(np.sum((~pos)&test)),loss=float(np.mean(np.square(pos.astype(float)-scores))))
optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.035,fused=True)
batch_size=192;epochs=24
scheduler=torch.optim.lr_scheduler.OneCycleLR(optimizer,max_lr=.001,epochs=epochs,steps_per_epoch=sum((len(g)+batch_size-1)//batch_size for g in groups),pct_start=.11,div_factor=6)
best=(-1,-1.);log=[];start=time.perf_counter()
for epoch in range(1,epochs+1):
    model.train()
    batches=[]
    for g in groups:
        s=np.random.permutation(g)
        batches.extend([s[i:i+batch_size] for i in range(0,len(s),batch_size)])
    random.shuffle(batches)
    for ix in batches:
        x,n,y,u=batch(ix)
        x=x*(torch.rand(len(n),1,2048,device=device)>.06)*(torch.rand(len(n),x.shape[1],1,device=device)>.045)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            a,b=model(x,n)
        loss=F.cross_entropy(a.float(),y)+.35*F.cross_entropy(b.float(),u)
        optimizer.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.)
        optimizer.step();scheduler.step()
    stats=check('dev')
    rec=dict(epoch=epoch,dev=stats,seconds=round(time.perf_counter()-start,2))
    log.append(rec)
    score=(stats['true_positive']-2*stats['false_positive'],-stats['loss'])
    if score>best:
        best=score;chosen=epoch
        save_file({k:v.cpu().contiguous() for k,v in model.state_dict().items()},str(ROOT/'models'/filename),metadata={'epoch':str(epoch),'seed':str(seed),'selection':'dev'})
    print(epoch,stats,rec['seconds'],flush=True)
model=DomainGate.open(device,filename)
res=dict(seed=seed,epoch=chosen,parameters=sum(x.numel() for x in model.parameters()),train_samples=len(train),log=log,evaluation={k:check(k) for k in ('dev','test','extra')})
print(res['evaluation'])
(ROOT/('results/guard-varied.json' if varied else 'results/guard-dialog.json' if dialog else 'results/guard-balanced.json' if balanced else 'results/guard.json')).write_text(json.dumps(res,indent=1),'utf8')
