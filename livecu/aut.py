"""Frozen Qwen3-Omni AuT. Native 16 kHz log-mel front end; short-window, batched, padded SDPA.
No speech recognition decoder. See scripts/verify_audio.py for the HF comparison."""
from .pcm import *
import torch, math
from torch.nn import functional as F
from safetensors.torch import load_file
def slaney(n=128):
    # 1000 Hz is the linear/logarithmic join. Unit-area Slaney filters.
    step=np.log(6.4)/27
    m=np.linspace(0,15+np.log(8)/step,n+2)
    edges=np.where(m<15,m*200/3,1000*np.exp((m-15)*step))
    grid=np.arange(201)*40.
    slopes=edges[:,None]-grid[None,:]
    d=np.diff(edges)
    bank=np.maximum(0,np.minimum(-slopes[:-2]/d[:-1,None],slopes[2:]/d[1:,None]))
    return torch.from_numpy((bank*2/(edges[2:]-edges[:-2])[:,None]).astype('f4'))
bank=slaney()
win=torch.hann_window(400)
def logmel(pcm):
    arr=np.asarray(pcm,dtype=np.float32)
    if arr.ndim!=1 or len(arr)<320 or len(arr)>RATE*8 or not np.isfinite(arr).all():
        raise ValueError('16 kHz mono, 20ms to 8s, finite samples required')
    x=torch.from_numpy(np.ascontiguousarray(arr))
    z=torch.stft(x,400,160,window=win,return_complex=True)[:,:-1].abs().square()
    y=(bank@z).clamp_min_(1e-10).log10_()
    return (torch.maximum(y,y.amax()-8.)+4.)*.25
class AuT:
    def __init__(self,device='cuda:0',dtype=None,path=None):
        self.device=torch.device(device)
        self.dtype=dtype or (torch.bfloat16 if self.device.type=='cuda' else torch.float32)
        file=path or (ROOT/'models/qwen3-aut.safetensors')
        tensors=load_file(str(file),device='cpu')
        assert len(tensors)==525
        self.w={k:v.to(device=self.device,dtype=self.dtype).contiguous() for k,v in tensors.items()}
        # Fuse the three projections once. No conversions during streaming.
        for i in range(32):
            pref=f'layers.{i}.self_attn.'
            for tail in ['weight','bias']:
                self.w[pref+'qkv.'+tail]=torch.cat([self.w.pop(pref+t+'_proj.'+tail) for t in 'qkv'],0)
        if self.device.type=='cuda': torch.cuda.empty_cache()
        pos=torch.arange(13)[:,None]*torch.exp(-math.log(10000.)/639*torch.arange(640,dtype=torch.float32))[None,:]
        self.pos=torch.cat([pos.sin(),pos.cos()],1).to(device=self.device,dtype=self.dtype)
        self.trace={}
    @torch.inference_mode()
    def features(self,mels,trace=False):
        # Same one-second chunk boundaries as upstream; every sample is a bounded streaming prefix.
        sizes=[a.shape[1] for a in mels]
        if not all(0<n<=800 for n in sizes):raise ValueError('chunk out of range')
        count=max((n+99)//100 for n in sizes)
        width=100 if count>1 else max(sizes)
        lengths=[13*(n//100)+(n%100+7)//8 for n in sizes]
        B=len(mels)
        x=torch.stack([F.pad(a,(0,count*width-a.shape[1])) for a in mels]).to(self.device,self.dtype)
        x=x.view(B,128,count,width).transpose(1,2).reshape(B*count,1,128,width).contiguous(memory_format=torch.channels_last)
        w=self.w
        def lin(u,k):return F.linear(u,w[k+'.weight'],w.get(k+'.bias'))
        def norm(u,k):return F.layer_norm(u,(1280,),w[k+'.weight'],w[k+'.bias'])
        for j in range(1,4):
            c='conv2d'+str(j)
            x=F.gelu(F.conv2d(x,w[c+'.weight'],w[c+'.bias'],stride=2,padding=1))
        x=x.permute(0,3,1,2).flatten(2)
        x=(lin(x,'conv_out')+self.pos[:x.shape[1]]).view(B,-1,1280)
        T=max(lengths);x=x[:,:T].contiguous()
        mask=None
        if min(lengths)<T:
            mask=(torch.arange(T,device=self.device)[None,:]<torch.tensor(lengths,device=self.device)[:,None])[:,None,None,:]
        if trace:self.trace={'in':x.detach().clone()}
        for i in range(32):
            k=f'layers.{i}.'
            u=lin(norm(x,k+'self_attn_layer_norm'),k+'self_attn.qkv')
            q,keys,v=u.view(B,T,3,20,64).permute(2,0,3,1,4).unbind(0)
            u=F.scaled_dot_product_attention(q,keys,v,attn_mask=mask)
            x=x+lin(u.transpose(1,2).reshape(B,T,1280),k+'self_attn.out_proj')
            x=x+lin(F.gelu(lin(norm(x,k+'final_layer_norm'),k+'fc1')),k+'fc2')
            if trace:self.trace[str(i)]=x.detach().clone()
        x=lin(F.gelu(lin(norm(x,'ln_post'),'proj1')),'proj2')
        if trace:self.trace['out']=x.detach().clone()
        return [x[i,:n].float().contiguous() for i,n in enumerate(lengths)]
    def __call__(self,pcm):
        return self.features([logmel(pcm)])[0]
