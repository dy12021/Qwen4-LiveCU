"""Fit the bridge only. Split and content checks are strict. Holdout metrics are computed after model selection."""
from pathlib import Path
import sys,os,random,json,time
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
from livecu.bridge import *
from safetensors.torch import save_file
joint='--joint' in sys.argv
ckpt='bridge-local.safetensors' if joint else 'bridge.safetensors'
seed=4921
torch.manual_seed(seed);np.random.seed(seed)
torch.set_num_threads(2)
torch.backends.cuda.matmul.allow_tf32=True
device='cuda:1'
rows=json.loads((ROOT/'data/speech.json').read_text('utf8'))['rows']
assert len(set(x['sha'] for x in rows))==len(rows)
assert not set(x['voice'] for x in rows if x['split']=='train')&set(x['voice'] for x in rows if x['split']=='test')
net=AudioBridge().to(device)
print('parameters',sum(x.numel() for x in net.parameters()))
arrays=[np.load(ROOT/f'data/aut{j}.npz') for j in range(3)]
if joint:
    en=json.loads((ROOT/'data/human.json').read_text('utf8'))['rows']
    assert not set(x['voice'] for x in en if x['split']=='train')&set(x['voice'] for x in en if x['split']!='train')
    assert not set(x['voice'] for x in en if x['split']=='english_dev')&set(x['voice'] for x in en if x['split']=='english')
    arrays=arrays+arrays+[np.load(ROOT/'data/human.npz')]
    offset=len(rows)
    rows=rows+en
inputs=torch.cat([F.pad(torch.from_numpy(a['x']),(0,0,0,40-a['x'].shape[1])) for a in arrays]).to(device)
ids=np.concatenate([a['ids']+(offset if joint and i==len(arrays)-1 else 0) for i,a in enumerate(arrays)])
lens=torch.from_numpy(np.concatenate([a['lengths'] for a in arrays])).to(device).long()
labels=torch.tensor([net.labels.index(rows[i]['label']) for i in ids],device=device)
phases=['dev','test','stoptest','reject']+(['english_dev','english'] if joint else [])
sp={s:torch.tensor([j for j,i in enumerate(ids) if rows[i]['split']==s and (s=='train' or not joint or j<len(arrays[0]['ids']) or i>=offset)],device=device) for s in ['train']+phases}
train=sp['train']
assert len(train)==(8184+6388 if joint else 4092) and len(sp['test'])==243
optim=torch.optim.AdamW(net.parameters(),lr=.0015,weight_decay=.025,fused=True)
epochs=42
batch=128
schedule=torch.optim.lr_scheduler.OneCycleLR(optim,max_lr=.0016,epochs=epochs,steps_per_epoch=(len(train)+batch-1)//batch,pct_start=.09)
def get(idx):
    return inputs[idx].float(),lens[idx],labels[idx]
def summarize(phase,details=False):
    net.eval()
    with torch.no_grad():
        x,n,y=get(sp[phase])
        e,c=net(x,n)
        ranks=c.topk(2,dim=1)
        scores=ranks.values[:,0]
        pred=ranks.indices[:,0]; gap=scores-ranks.values[:,1]
        hit=pred==y
        vals=dict(n=len(y),hits=int(hit.sum()),avg_target_cos=c.gather(1,y[:,None]).mean().item(),avg_top_cos=scores.mean().item(),p05_cos=scores.quantile(.05).item(),p05_margin=gap.quantile(.05).item())
        if details:
            vals['data']=[dict(id=int(i),label=net.labels[lab],prediction=net.labels[p],cosine=sc,margin=m) for i,lab,p,sc,m in zip(ids[sp[phase].cpu().numpy()],y.tolist(),pred.tolist(),scores.tolist(),gap.tolist())]
        return vals
log=[];best=(-1,-1.);start=time.perf_counter()
for epoch in range(epochs):
    net.train()
    perm=train[torch.randperm(len(train),device=device)]
    losses=[]
    for k in range(0,len(perm),batch):
        x,n,y=get(perm[k:k+batch])
        # Channel and frame dropout for non-identical speakers.
        x=x*(torch.rand(x.shape[0],1,x.shape[2],device=device)>.04)
        x=x*(torch.rand(x.shape[0],x.shape[1],1,device=device)>.032)
        e,c=net(x,n)
        align=1-c.gather(1,y[:,None]).mean()
        loss=2.*align+F.cross_entropy(c*18.,y)
        optim.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(),1.)
        optim.step();schedule.step()
        losses.append(loss.detach())
    stats=summarize('dev')
    rec=dict(epoch=epoch+1,loss=torch.stack(losses).mean().item(),dev=stats,seconds=round(time.perf_counter()-start,2))
    log.append(rec)
    score=(stats['hits'],stats['avg_target_cos'])
    if joint:
        other=summarize('english_dev')
        rec['english_dev']=other
        score=(stats['hits']/stats['n']+other['hits']/other['n'],stats['avg_target_cos']+other['avg_target_cos'])
    if score>best:
        best=score
        best_epoch=epoch+1
        save_file({k:v.cpu().contiguous() for k,v in net.state_dict().items()},str(ROOT/'models'/ckpt),metadata={'epoch':str(best_epoch),'seed':str(seed),'split':'dev'})
    if epoch%3==0:print(epoch+1,round(rec['loss'],3),stats['hits'],round(stats['avg_target_cos'],3),rec['seconds'],flush=True)
net=AudioBridge.open(device,ckpt)
hold={k:summarize(k,True) for k in phases}
for phase,stats in hold.items():
    print(phase,{k:v for k,v in stats.items() if k!='data'})
    print('errors',[(v['id'],v['label'],v['prediction']) for v in stats['data'] if v['prediction']!=v['label']][:10])
res=dict(epochs=epochs,best_epoch=best_epoch,seed=seed,parameters=sum(x.numel() for x in net.parameters()),train_rows=len(train),log=log,evaluation=hold)
(ROOT/'results'/('training-local.json' if joint else 'training.json')).write_text(json.dumps(res,indent=1),'utf8')
