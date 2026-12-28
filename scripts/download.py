"""Resume the single upstream shard. Verify offsets and the publisher's SHA-256 before marking it complete."""
from pathlib import Path
import concurrent.futures as ft,os,time,json,hashlib,requests
top=Path(__file__).resolve().parents[1]
folder=top/'models'
f=folder/'shard01.partial'
total=4997899632
uri='https://modelscope.cn/models/Qwen/Qwen3-Omni-30B-A3B-Instruct/resolve/master/model-00001-of-00015.safetensors'
hfs='https://huggingface.co/Qwen/Qwen3-Omni-30B-A3B-Instruct/resolve/26291f793822fb6be9555850f06dfe95f2d7e695/model-00001-of-00015.safetensors'
digest='f95d142b727fbd0698f0ed9478e222d4f29467df855e21862e46bd1401049065'
def part(pair):
    start,stop=pair
    p=folder/('shardpart-'+str(start))
    for attempt in range(8):
        pos=start+(p.stat().st_size if p.exists() else 0)
        if pos==stop:return p
        try:
            url=hfs if attempt in [2,5] else uri
            with requests.get(url,headers={'Range':f'bytes={pos}-{stop-1}','Accept-Encoding':'identity'},stream=True,timeout=(20,45)) as res:
                if res.status_code!=206 or res.headers.get('Content-Range')!=f'bytes {pos}-{stop-1}/{total}':
                    raise ValueError('Bad range '+str(res.status_code))
                if res.headers.get('X-Linked-ETag','').strip('"') not in ['',digest]:raise ValueError('wrong revision')
                with p.open('ab') as out:
                    for b in res.iter_content(1<<20):out.write(b)
            assert p.stat().st_size==stop-start
            print('verified range length',start,stop,flush=True);return p
        except Exception as e:
            print('retry',start,attempt,type(e).__name__,flush=True)
            time.sleep(min(1+attempt,6))
    raise RuntimeError(str(pair))
def main():
    start=f.stat().st_size if f.exists() else 0
    block=80<<20
    jobs=[(i,min(total,i+block)) for i in range(start,total,block)]
    with ft.ThreadPoolExecutor(max_workers=4) as ex:
        pieces=list(ex.map(part,jobs))
    with f.open('ab') as out:
        for p in pieces:
            with p.open('rb') as r:
                while block:=r.read(4<<20):out.write(block)
    assert f.stat().st_size==total
    with f.open('rb') as r:got=hashlib.file_digest(r,'sha256').hexdigest()
    if got!=digest:raise RuntimeError('SHA-256 mismatch')
    for p in pieces:p.unlink()
    print('full shard verified',got)
if __name__=='__main__':main()
