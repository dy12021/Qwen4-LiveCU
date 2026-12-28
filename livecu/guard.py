"""Out-of-domain score computed from acoustic features only. It can veto, never supply an action."""
from .aut import *
from torch import nn
from safetensors.torch import load_file
class DomainGate(nn.Module):
    def __init__(self,hidden=256):
        super().__init__()
        self.enc=nn.Sequential(nn.LayerNorm(2048),nn.Linear(2048,hidden),nn.GELU())
        self.conv=nn.Sequential(nn.Conv1d(hidden,hidden,3,padding=1),nn.GELU())
        self.attn=nn.Sequential(nn.Linear(hidden,96),nn.Tanh(),nn.Linear(96,4))
        self.top=nn.Sequential(nn.LayerNorm(hidden*5),nn.Dropout(.15),nn.Linear(hidden*5,320),nn.GELU(),nn.LayerNorm(320),nn.Dropout(.1))
        self.head=nn.Linear(320,2)
        self.aux=nn.Linear(320,327)
    def forward(self,x,n):
        valid=(torch.arange(x.shape[1],device=x.device)[None,:]<n[:,None])[:,:,None]
        y=self.enc(x)*valid
        h=(y+self.conv(y.transpose(1,2)).transpose(1,2))*valid
        a=self.attn(h).masked_fill(~valid,-1e4).softmax(1)
        pooled=torch.cat((torch.bmm(a.transpose(1,2),h).flatten(1),h.sum(1)/n[:,None]),1)
        out=self.top(pooled)
        return self.head(out),self.aux(out)
    @torch.inference_mode()
    def score(self,x):
        logit,_=self(x[None],torch.tensor([len(x)],device=x.device))
        return float(logit[0].softmax(-1)[1])
    @classmethod
    def open(cls,device='cuda:0',file='domain-gate.safetensors'):
        net=cls();net.load_state_dict(load_file(str(ROOT/'models'/file)))
        return net.to(device).eval()
