"""Supervised Mandarin command bridge into the *actual* Qwen4 embedding space.
Raw regression path and soft prototype attention path both accept only tensors and lengths.
Labels are for the independent confidence / stop gate, never text inserted into the model.
"""
from .aut import *
import torch.nn as nn
from safetensors.torch import load_file
class AudioBridge(nn.Module):
    def __init__(self,hidden=320):
        super().__init__()
        self.inp=nn.Sequential(nn.LayerNorm(2048),nn.Linear(2048,hidden),nn.GELU())
        self.conv=nn.Sequential(nn.Conv1d(hidden,hidden,3,padding=1),nn.GELU())
        self.attn=nn.Sequential(nn.Linear(hidden,96),nn.Tanh(),nn.Linear(96,4))
        self.out=nn.Sequential(nn.LayerNorm(hidden*5),nn.Dropout(.12),nn.Linear(hidden*5,512),nn.GELU(),nn.LayerNorm(512),nn.Linear(512,2048))
        proto=np.load(ROOT/'models/targets.npz')
        self.register_buffer('bank',torch.from_numpy(proto['E']).float())
        self.labels=proto['labels'].tolist()
    def forward(self,x,n):
        valid=(torch.arange(x.shape[1],device=x.device)[None,:]<n[:,None])[:,:,None]
        y=self.inp(x)*valid
        z=(y+self.conv(y.transpose(1,2)).transpose(1,2))*valid
        weights=self.attn(z).masked_fill(~valid,-1e4).softmax(1)
        v=torch.cat([torch.bmm(weights.transpose(1,2),z).flatten(1),z.sum(1)/n[:,None]],dim=1)
        emb=F.normalize(self.out(v),dim=1,eps=1e-6)
        cos=emb@F.normalize(self.bank,dim=1).T
        return emb,cos
    def project(self,x,n,mode='soft'):
        direction,cos=self(x,n)
        prob=(cos*30.).softmax(-1)
        soft=prob@self.bank
        raw=direction*(prob@self.bank.norm(dim=1,keepdim=True))
        # A small continuous residual preserves information outside the control word prototypes.
        if mode=='soft':row=.90*soft+.10*raw
        elif mode=='regression':row=raw
        else:raise ValueError(mode)
        return row,cos,prob
    @classmethod
    def open(cls,dev='cuda:0',file='bridge.safetensors'):
        net=cls()
        net.load_state_dict(load_file(str(ROOT/'models'/file)))
        return net.to(dev).eval()
