"""Pinned assets for the optional general speech path and isolated tests. Verify before use."""
from pathlib import Path
import requests,zipfile,hashlib,time,sys,concurrent.futures as ft,shutil
root=Path(__file__).resolve().parents[1]
base='https://huggingface.co/csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17/resolve/2365baeacb507f821a0c8120fcee3d484dba7a07/'
assets={
 'vad':('models/silero_vad_v6.onnx','https://raw.githubusercontent.com/SYSTRAN/faster-whisper/v1.2.1/faster_whisper/assets/silero_vad_v6.onnx','4cbf549b8326f60f80f2536d9eefeb450a9abe83365a098031c89719f1be17d2'),
 'npp':('runtime/npp.zip','https://github.com/notepad-plus-plus/notepad-plus-plus/releases/download/v8.9.9.1/npp.8.9.9.1.portable.x64.zip','cbcefa34677e10fe6dd19802f7d6b3b9860cd6de62afeaae7680e09c51b47779'),
 'sense':('models/sensevoice-small.int8.onnx',base+'model.int8.onnx','c71f0ce00bec95b07744e116345e33d8cbbe08cef896382cf907bf4b51a2cd51'),
 'tokens':('models/sense-tokens.txt',base+'tokens.txt','2cfc92fc2ff26aaa690b7c01fd96b41109413881'),
 'mini':('data/speech-mini.zip','https://storage.googleapis.com/download.tensorflow.org/data/mini_speech_commands.zip','49650f2341b26d886b46b3f4fb8fed59e30300b17550f1ee4a768b3106cf93a0')}
def verify(path,digest):
    if len(digest)==40:
        data=path.read_bytes()
        return hashlib.sha1(f'blob {len(data)}\0'.encode()+data).hexdigest()==digest
    with path.open('rb') as r:return hashlib.file_digest(r,'sha256').hexdigest()==digest
def sense_ranges():
    name,url,digest=assets['sense'];p=root/name
    size=239233841
    def piece(i):
        n=16<<20
        a=i*n;b=min(size,a+n)
        path=p.with_name(f'sense-{i}.bin')
        if path.exists() and path.stat().st_size==b-a:return path
        for trial in range(5):
            try:
                r=requests.get(url,headers={'Range':f'bytes={a}-{b-1}','Accept-Encoding':'identity'},timeout=(12,25))
                if r.status_code!=206 or r.headers.get('Content-Range')!=f'bytes {a}-{b-1}/{size}' or len(r.content)!=b-a:raise ValueError(r.status_code)
                path.write_bytes(r.content)
                print('verified range',i,flush=True)
                return path
            except Exception as e:print('retry',i,type(e).__name__,str(e)[:20],flush=True)
        raise RuntimeError('Incomplete ONNX')
    with ft.ThreadPoolExecutor(max_workers=4) as pool:paths=list(pool.map(piece,range(15)))
    temp=p.with_suffix('.joined')
    with temp.open('wb') as out:
        for path in paths:out.write(path.read_bytes())
    if not verify(temp,digest):raise RuntimeError('Invalid digest')
    temp.replace(p)
    for path in paths:path.unlink()
def fetch(key):
    name,url,digest=assets[key];p=root/name
    p.parent.mkdir(parents=True,exist_ok=True)
    if not p.exists() and key=='sense':sense_ranges()
    if not p.exists():
        t=p.with_suffix('.download')
        for i in range(5):
            try:
                with requests.get(url,stream=True,timeout=(15,45)) as r:
                    r.raise_for_status()
                    with t.open('wb') as f:
                        for b in r.iter_content(1<<20):f.write(b)
                if not verify(t,digest):raise RuntimeError('bad digest')
                t.replace(p)
                break
            except Exception as e:
                print(key,type(e).__name__,str(e).split(' for url:')[0][:120],flush=True)
                if i==4:raise RuntimeError(f'Failed to retrieve {name}') from None
                time.sleep(i+1)
    if not verify(p,digest):raise RuntimeError('Bad digest '+str(p))
    print('verified',p.name,flush=True)
    if key=='npp':
        dest=root/'runtime/npp'
        dest.mkdir(parents=True,exist_ok=True)
        with zipfile.ZipFile(p) as z:
            for k in z.namelist():
                if k.lower() in ('notepad++.exe','scilexer.dll','config.model.xml','langs.model.xml','stylers.model.xml','disablenppautoupdate.xml','dolocalconf.xml','license.txt','readme.txt'):
                    with z.open(k) as src,(dest/k).open('wb') as out:shutil.copyfileobj(src,out)
        (dest/'doLocalConf.xml').touch()
if __name__=='__main__':
    with ft.ThreadPoolExecutor(max_workers=3) as pool:list(pool.map(fetch,sys.argv[1:] or assets))
