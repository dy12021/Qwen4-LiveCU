"""Compare local log-mel and all 32 AuT blocks against transformers in fp32 and deployed bf16."""
from pathlib import Path
import json,os,sys
root=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(root/'runtime/refnew'),str(root/'runtime/ref'),str(root)]
os.environ['HF_HUB_OFFLINE']='1'
# These optional audio file and image IO extras are not involved in a tensor-only comparison.
sys.modules['torchvision']=None
sys.modules['torchaudio']=None
from livecu.aut import *
import transformers
from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import Qwen3OmniMoeAudioEncoder
from transformers.models.qwen3_omni_moe.configuration_qwen3_omni_moe import Qwen3OmniMoeAudioEncoderConfig
from transformers.models.whisper.feature_extraction_whisper import WhisperFeatureExtractor
torch.set_num_threads(2)
conf=json.loads((ROOT/'models/0-config.json').read_text('utf8'))['thinker_config']['audio_config']
config=Qwen3OmniMoeAudioEncoderConfig(**conf)
config._attn_implementation='sdpa'
torch.backends.cudnn.allow_tf32=False
torch.backends.cuda.matmul.allow_tf32=False
device='cuda:1'
reference=Qwen3OmniMoeAudioEncoder(config)
reference.load_state_dict(load_file(str(ROOT/'models/qwen3-aut.safetensors')),strict=True)
reference=reference.eval().to(device)
def error(a,b):
    a,b=a.flatten().float(),b.flatten().float()
    return {'cosine':F.cosine_similarity(a,b,dim=0).item(),'rel_l2':((a-b).norm()/b.norm()).item(),'max_error':(a-b).abs().max().item()}
feats=WhisperFeatureExtractor(feature_size=128)
traces={}
def record(i):
    def tap(module,args,out):
        traces[str(i)]=(out[0] if isinstance(out,tuple) else out).detach().clone()
    return tap
for i,l in enumerate(reference.layers): l.register_forward_hook(record(i))
evidence={'transformers':transformers.__version__,'reference':'Qwen3OmniMoeAudioEncoder','tests':[]}
with torch.inference_mode():
    for dt in [torch.float32,torch.bfloat16]:
        reference=reference.to(dt)
        enc=AuT(device,dt)
        for indices in [[0],[4],[27],[766],[803],[4,27,766,803]]:
            waves=[trim(read(ROOT/f'data/winrt/{idx:05d}.wav')) for idx in indices]
            m=[logmel(x) for x in waves]
            y=enc.features(m,trace=True)
            original=[torch.tensor(feats._torch_extract_fbank_features(x[None,:],'cpu')[0]) for x in waves]
            maxmel=max((a-b).abs().max().item() for a,b in zip(m,original))
            actual=reference(torch.cat(original,1).to(device,dt),feature_lens=torch.tensor([a.shape[1] for a in original],device=device)).last_hidden_state
            def packed(x):return torch.cat([x[j,:len(item)] for j,item in enumerate(y)])
            assert len(traces)==32
            record_errors={k:error(packed(enc.trace[k]),v) for k,v in traces.items()}
            summary=error(torch.cat(y),actual)
            print(dt,indices,'mel',maxmel,'output',summary,'min block similarity',min(x['cosine'] for x in record_errors.values()))
            evidence['tests'].append(dict(ids=indices,dtype=str(dt),maxmel=maxmel,blocks=record_errors,output=summary))
            (ROOT/'results/encoder-check.json').write_text(json.dumps(evidence,indent=2),'utf8')
            assert maxmel<1e-4 and summary['cosine']>(.9999 if dt==torch.float32 else .97)
        del enc
