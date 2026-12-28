"""Speaker-disjoint split of the TensorFlow Mini Speech Commands excerpt. No filesystem extraction."""
import zipfile,io,json,hashlib,collections,re,time,sys,wave
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from livecu.aut import *
labels=dict(yes='Yes',no='No',stop='Stop',go='Start',left='Left',right='Right',up='Up',down='Down')
source='https://storage.googleapis.com/download.tensorflow.org/data/mini_speech_commands.zip'
def pcm(z,name):
    with wave.open(io.BytesIO(z.read(name)),'rb') as w:
        assert (w.getnchannels(),w.getsampwidth(),w.getframerate())==(1,2,RATE)
        return np.frombuffer(w.readframes(w.getnframes()),dtype='<i2').astype('f4')/32768
def split(voice):
    v=int(hashlib.sha256(('livecu:1:'+voice).encode()).hexdigest()[:8],16)%10
    return ['english','english_dev'][v] if v<2 else 'train'
if __name__=='__main__':
    torch.set_num_threads(2)
    path=ROOT/'data/speech-mini.zip'
    with path.open('rb') as f:sha=hashlib.file_digest(f,'sha256').hexdigest()
    clips=[];rows=[];unique=set()
    with zipfile.ZipFile(path) as z:
        for name in sorted(z.namelist()):
            match=re.fullmatch(r'mini_speech_commands/([a-z]+)/([0-9a-f]+)_nohash_\d+\.wav',name)
            if not match:continue
            key,voice=match.groups()
            x=pcm(z,name)
            h=hashlib.sha256(x.tobytes()).hexdigest()
            if h in unique:continue
            unique.add(h)
            a=trim(x)
            clips.append(a)
            rows.append(dict(id=len(rows),voice=voice,file=name,split=split(voice),label=labels[key],text=key,samples=len(x),sha=h))
    assert 7950<len(clips)<=8000 and all(320<=len(a)<=RATE for a in clips),len(clips)
    summary={s:dict(n=len(t),speakers=len({v['voice'] for v in t}),labels=collections.Counter(v['label'] for v in t))
             for s in ['train','english_dev','english'] if (t:=[r for r in rows if r['split']==s])}
    print(sha,summary,flush=True)
    (ROOT/'data/human.json').write_text(json.dumps(dict(source=source,sha=sha,groups=summary,rows=rows),indent=1),'utf8')
    enc=AuT('cuda:1')
    storage=np.zeros((len(rows),13,2048),dtype='f2');lens=np.zeros(len(rows),dtype='i4')
    order=sorted(range(len(clips)),key=lambda i:len(clips[i]))
    t=time.perf_counter()
    for i in range(0,len(order),48):
        group=order[i:i+48]
        features=enc.features([logmel(clips[j]) for j in group])
        for j,f in zip(group,features):
            n=len(f);storage[j,:n]=f.cpu().numpy();lens[j]=n
        if i%960==0:print('human',i,len(rows),round(time.perf_counter()-t,2),flush=True)
    assert np.isfinite(storage).all() and (lens>0).all()
    np.savez(ROOT/'data/human.npz',x=storage,lengths=lens,ids=np.arange(len(rows)))
    print('stored',len(rows),'clips,',len({r['voice'] for r in rows}),'speakers')
