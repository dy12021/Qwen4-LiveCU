"""Non-autoregressive Qwen3-AuT to Qwen4 speech adapter.
It optimizes the directions and norms of an ordered sequence of 2048-dimensional embeddings.
Neither target ids nor predicted words are embedded at inference. Auxiliary heads are gates only.
"""
from .aut import *
from torch import nn
from safetensors.torch import load_file
class Block(nn.Module):
    def __init__(self,d,heads=6):
        super().__init__()
        self.h=heads
        self.pre=nn.LayerNorm(d)
        self.qkv=nn.Linear(d,d*3)
        self.o=nn.Linear(d,d)
        self.ff=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,d*3),nn.GELU(),nn.Dropout(.075),nn.Linear(d*3,d))
    def forward(self,x,attn):
        b,t,d=x.shape
        q,k,v=self.qkv(self.pre(x)).reshape(b,t,3,self.h,d//self.h).permute(2,0,3,1,4).unbind(0)
        u=F.scaled_dot_product_attention(q,k,v,attn_mask=attn)
        x=x+self.o(u.transpose(1,2).reshape(b,t,d))
        return x+self.ff(x)
class SequenceBridge(nn.Module):
    def __init__(self,d=384,slots=10):
        super().__init__()
        with np.load(ROOT/'models/sequence-targets.npz') as a:
            self.register_buffer('bank',torch.from_numpy(a['E']).float())
            self.labels=a['labels'].tolist()
        self.slots=slots
        self.first=nn.Sequential(nn.LayerNorm(2048),nn.Linear(2048,d),nn.GELU())
        self.time=nn.Sequential(nn.Conv1d(d,d,5,padding=2),nn.GELU(),nn.Conv1d(d,d,3,padding=1))
        self.position=nn.Sequential(nn.Linear(3,d),nn.Tanh(),nn.Linear(d,d))
        self.q=nn.Parameter(torch.randn(1,slots+1,d)*.28)
        self.blocks=nn.ModuleList([Block(d) for _ in range(3)])
        self.norm=nn.LayerNorm(d)
        self.length=nn.Linear(d,slots)
        self.cls=nn.Linear(d,len(self.labels))
        self.projector=nn.Sequential(nn.Linear(d,768),nn.GELU(),nn.LayerNorm(768),nn.Dropout(.04),nn.Linear(768,2048))
        self.magnitude=nn.Linear(d,1)
    def forward(self,x,n):
        b,t=x.shape[:2]
        k=torch.arange(t,device=x.device)[None,:].float().expand(b,-1)
        valid=k<n[:,None]
        z=self.first(x)*valid.unsqueeze(-1)
        d=n[:,None].float()
        p=torch.stack([k/d,k/32,(d-k-1)/32],dim=-1)
        z=z+self.time(z.transpose(1,2)).transpose(1,2)+self.position(p)
        u=torch.cat((self.q.expand(b,-1,-1),z),1)
        mask=F.pad(valid,(self.slots+1,0),value=True)[:,None,None,:]
        for block in self.blocks:u=block(u,mask)
        h=self.norm(u[:,:self.slots+1])
        h0=h[:,0];h1=h[:,1:]
        return self.projector(h1),self.magnitude(h1).squeeze(-1),self.cls(h1),self.length(h0)
    @torch.inference_mode()
    def project(self,features):
        h,log_norm,aux,log_len=self(features.unsqueeze(0),torch.tensor([len(features)],device=features.device))
        l=int(log_len[0].argmax())+1
        d=F.normalize(h[0,:l].float(),dim=-1)
        vec=d*log_norm[0,:l].float().clamp(-5.,4.).exp().unsqueeze(-1)
        c=(d@F.normalize(self.bank,dim=-1).T).topk(2)
        # Diagnostics never replace a continuous embedding with its nearest prototype.
        ids=c.indices[:,0].tolist()
        soft=log_len[0].softmax(-1).max()
        return vec,dict(preview=''.join(self.labels[i] for i in ids),min_cos=float(c.values[:,0].min()),
                    min_gap=float((c.values[:,0]-c.values[:,1]).min()),length_score=float(soft),
                    aux_agrees=bool((aux[0,:l].argmax(-1)==c.indices[:,0]).all()),units=l)
    @classmethod
    def open(cls,device='cuda:0',file='bridge-sequence.safetensors'):
        model=cls()
        model.load_state_dict(load_file(str(ROOT/'models'/file)))
        return model.to(device).eval()
