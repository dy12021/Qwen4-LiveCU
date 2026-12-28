"""Only the projection network is trainable. Keep development, held-out and challenge metrics separate."""
import sys,json,time,random,hashlib,collections
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from livecu.sequence import *
from safetensors.torch import save_file
torch.set_num_threads(3)
device='cuda:1';seed=9837
torch.cuda.set_device(device)
torch.manual_seed(seed);np.random.seed(seed);random.seed(seed)
torch.backends.cuda.matmul.allow_tf32=True
rows=json.loads((ROOT/'data/sequence.json').read_text('utf8'))
for r in rows:
    if r['split']=='train' and r['group']!='basic' and int(r['sha'][:6],16)%23==0:r['split']='dev'
varied='--varied' in sys.argv
dialog='--dialog' in sys.argv or varied
net=SequenceBridge.open(device,'bridge-dialog.safetensors' if varied else 'bridge-sequence.safetensors') if dialog else SequenceBridge().to(device)
open_domain='--open' in sys.argv
if open_domain and dialog:raise ValueError('Select one experiment')
if dialog:
    student=len(rows)
    extra=json.loads((ROOT/'data/conversation.json').read_text('utf8'))
    for r in extra:r['id']+=student
    rows.extend(extra)
    assert all(r['split'] in ('train','dev') for r in extra)
if varied:
    third=len(rows)
    additional=json.loads((ROOT/'data/varied.json').read_text('utf8'))
    for r in additional:r['id']+=third
    rows.extend(additional)
    assert all(r['split'] in ('train','dev') for r in additional)
base_n=len(rows)
if open_domain:
    negative=json.loads((ROOT/'data/guard.json').read_text('utf8'))
    for r in negative:
        r.update(id=base_n+r['id'],split=r['split'].replace('guard_',''),units=[net.labels.index('Other')])
    rows.extend(negative)
params=sum(v.numel() for v in net.parameters())
print('parameters',params,flush=True)
cache=[];lookup=[];samples=[];lengths=[];starts=[];offset=0
sources=[('seq',0)]+([('guard',0)] if open_domain else [])+[('seq',1)]+([('guard',1)] if open_domain else [])
if dialog:sources=[('seq',0),('dialog',0),('seq',1),('dialog',1)]
if varied:sources=[(k,a) for a in (0,1) for k in ('seq','dialog','varied')]
from packed import packed
input,spans=packed(ROOT,sources,device)
for key,j,path,lens,active_ids in spans:
    ids=active_ids+(base_n if key=='guard' else student if key=='dialog' else third if key=='varied' else 0)
    samples.extend(ids.tolist())
    lengths.extend(lens.tolist())
    starts.extend((offset+np.cumsum(lens)-lens).tolist())
    offset+=int(lens.sum())
torch.cuda.empty_cache()
ids=np.array(samples)
lengths_a=np.array(lengths)
starts=torch.tensor(starts,device=device)
lengths=torch.tensor(lengths,device=device)
target=torch.tensor([rows[i]['units']+[0]*(net.slots-len(rows[i]['units'])) for i in ids],device=device)
n_units=(target!=0).sum(1)
phase={s:np.array([k for k,i in enumerate(ids) if rows[i]['split']==s and (s=='train' or k<len(rows))]) for s in ['train','dev','test','extra']}
train=phase['train']
assert len(set(rows[i]['voice'] for i in ids[train]))==2 and len(phase['extra'])>=10
print({k:len(v) for k,v in phase.items()},'features',input.shape,'max length',int(lengths.max()),flush=True)
opt=torch.optim.AdamW(net.parameters(),lr=.00055,weight_decay=.04,betas=(.9,.97),fused=True)
epochs=16 if varied else 12 if dialog else 36;batch=112
order_groups=sorted(set((lengths_a[train]+15)//16))
groups=[train[(lengths_a[train]+15)//16==k] for k in order_groups]
steps=sum((len(s)+batch-1)//batch for s in groups)
sched=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=.000126 if dialog else .00052,epochs=epochs,steps_per_epoch=steps,pct_start=.095,div_factor=7,final_div_factor=100)
def get(idx):
    m=((max(lengths_a[idx])+7)//8)*8
    ii=torch.as_tensor(idx,device=device)
    n=lengths[ii]
    pos=starts[ii,None]+torch.arange(int(m),device=device)[None,:].clamp(max=n[:,None]-1)
    return input[pos].float(),n,target[ii],n_units[ii]
u=F.normalize(net.bank,dim=-1)
lognorm=net.bank.norm(dim=-1).clamp_min(.001).log()
def analyze(phase_name,detail=False):
    net.eval()
    report=collections.Counter();ok=collections.Counter();log=[];total=0
    with torch.inference_mode():
        idx=phase[phase_name]
        for j in range(0,len(idx),batch):
            sel=idx[j:j+batch]
            x,n,y,l=get(sel)
            h,amp,aux,ln=net(x,n)
            pred_l=ln.argmax(-1)+1
            c=(F.normalize(h,dim=-1)@u.T).topk(2)
            pred=c.indices[:,:,0]
            mask=torch.arange(net.slots,device=device)[None,:]<pred_l[:,None]
            hit=((pred*mask)==y).all(1)&(pred_l==l)
            low=c.values[:,:,0].masked_fill(~mask,1).amin(1)
            gap=(c.values[:,:,0]-c.values[:,:,1]).masked_fill(~mask,1).amin(1)
            agree=((aux.argmax(-1)==pred)|~mask).all(1)
            for s,yes,ii,num,cos,gapval,agreev,pl in zip(sel,hit.tolist(),pred.tolist(),pred_l.tolist(),low.tolist(),gap.tolist(),agree.tolist(),ln.softmax(-1).max(1).values.tolist()):
                r=rows[ids[s]];g=r['group'];report[g]+=1;ok[g]+=int(yes);total+=int(yes)
                if detail:log.append(dict(id=r['id'],group=g,target=r['target'],prediction=''.join(net.labels[k] for k in ii[:num]),hit=yes,cos=cos,gap=gapval,agree=agreev,length_p=pl))
    result=dict(n=len(idx),hits=total,groups={k:[ok[k],v] for k,v in report.items()})
    if detail:result['rows']=log
    return result
t0=time.perf_counter();best=(-1,-1);training=[]
save=ROOT/('models/bridge-open.safetensors' if open_domain else 'models/bridge-sequence.safetensors')
if dialog:save=ROOT/'models/bridge-dialog.safetensors'
if varied:save=ROOT/'models/bridge-varied.safetensors'
for epoch in range(epochs):
    net.train()
    it=[]
    for group in groups:
        shuffled=np.random.permutation(group)
        it.extend([shuffled[i:i+batch] for i in range(0,len(group),batch)])
    random.shuffle(it)
    losses=[]
    for idx in it:
        x,n,y,l=get(idx)
        x=x*(torch.rand(len(x),x.shape[1],1,device=device)>.027)*(torch.rand(len(x),1,2048,device=device)>.04)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            h,amp,aux,ln=net(x,n)
        direction=F.normalize(h.float(),dim=-1)
        c=direction@u.T
        valid=(y>0).float()
        align=1.-c.gather(-1,y.unsqueeze(-1)).squeeze(-1)
        norm=(amp.float()-lognorm[y]).square()
        vec_loss=(((2.8*align+.25*norm)*valid).sum(-1)/l).mean()
        loss=vec_loss+F.cross_entropy(c.flatten(0,1)*21.,y.flatten(),ignore_index=0)+.43*F.cross_entropy(aux.float().flatten(0,1),y.flatten(),ignore_index=0)+.75*F.cross_entropy(ln.float(),l-1)
        opt.zero_grad(set_to_none=True);loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(),1.)
        opt.step();sched.step()
        losses.append(loss.detach())
    stats=analyze('dev')
    val=torch.stack(losses).mean().item()
    rec=dict(epoch=epoch+1,loss=val,dev=stats,seconds=round(time.perf_counter()-t0,2))
    training.append(rec)
    score=(stats['hits'],-val)
    if score>best:
        best=score;best_epoch=epoch+1
        save_file({k:v.cpu().contiguous() for k,v in net.state_dict().items()},str(save),metadata={'epoch':str(best_epoch),'seed':str(seed),'selection':'dev only'})
    print(epoch+1,round(val,4),stats['hits'],stats['groups'],rec['seconds'],flush=True)
net=SequenceBridge.open(device,save.name)
res=dict(epochs=epochs,seed=seed,parameters=params,train_rows=len(train),best_epoch=best_epoch,training=training,
         evaluation={s:analyze(s,True) for s in ['dev','test','extra']})
for s,v in res['evaluation'].items():print(s,v['hits'],v['n'],v['groups'],flush=True)
(ROOT/('results/sequence-varied.json' if varied else 'results/sequence-dialog.json' if dialog else 'results/sequence-open.json' if open_domain else 'results/sequence.json')).write_text(json.dumps(res,ensure_ascii=False,indent=1),'utf8')
