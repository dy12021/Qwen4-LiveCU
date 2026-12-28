"""Download and verify only LiveCU weights. --tower also extracts the upstream audio tower."""
import argparse, concurrent.futures, hashlib, json, os, shutil, struct, time
from pathlib import Path
import requests

ROOT = Path(__file__).resolve().parents[1]
CFG = json.loads((ROOT/'livecu_config.json').read_text('utf8'))
OUT = ROOT/'models'
SOURCE = 'model-00001-of-00015.safetensors'
TOWER = CFG['audio_tower']
# Qwen3-Omni has a contiguous leading 525-tensor audio region in shard 1.
HEADER = 187528
PREFIX = 8+HEADER+TOWER['bytes']
def sha(p):
    with p.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def require(condition, msg):
    if not condition: raise ValueError(msg)
def checked(path, digest):
    if not path.exists():return False
    if sha(path)!=digest: raise ValueError(f'{path.name} differs from the pinned version. Move it aside before retrying.')
    print('verified',path.name,flush=True)
    return True
def resolve(hub, name, tower=False):
    repo=TOWER['model'] if tower else CFG['repository']
    if hub=='ms':return f'https://modelscope.cn/models/{repo}/resolve/master/{name}'
    ref=TOWER['revision'] if tower else 'main'
    return f'https://huggingface.co/{repo}/resolve/{ref}/{name}'

def download(urls,dest,start,end,total,expected=None,range_bytes=2<<20):
    """Read [start, end). Retry each bounded request and resume from flushed bytes."""
    size=end-start
    attempt=0
    while True:
        if dest.exists() and dest.stat().st_size==size:
            if expected is None or sha(dest)==expected:return
            dest.unlink()
        pos=start+(dest.stat().st_size if dest.exists() else 0)
        require(pos<=end,'Unexpected partial size, inspect '+str(dest))
        limit=min(pos+range_bytes,end)
        try:
            headers={'Accept-Encoding':'identity'}
            if pos or limit!=total:headers['Range']=f'bytes={pos}-{limit-1}'
            with requests.get(urls[attempt%len(urls)],headers=headers,stream=True,timeout=(20,45)) as res:
                if res.status_code==206:
                    require(res.headers.get('Content-Range')==f'bytes {pos}-{limit-1}/{total}','Wrong byte range')
                    mode='ab'
                elif res.status_code==200 and start==0 and end==total:
                    mode='wb';pos=0;limit=end
                else:raise RuntimeError(f'HTTP {res.status_code}, required range unavailable')
                with dest.open(mode) as f:
                    for chunk in res.iter_content(1<<16):
                        pos+=len(chunk)
                        require(pos<=limit,'Oversize response')
                        f.write(chunk)
                require(pos==limit,'Truncated response')
                if pos==end:
                    if expected and sha(dest)!=expected:
                        raise OSError('Unexpected SHA-256 for '+dest.name+'. Check your source and retry.')
                    return
                attempt=0
        except (requests.RequestException, ValueError, RuntimeError) as exc:
            print('retry',dest.name,type(exc).__name__,flush=True)
            attempt+=1
            if attempt>=8:raise RuntimeError(f'Could not fetch {dest.name}. Retry or use the other hub.') from None
            time.sleep(2*attempt)

def install(name, hubs, verify, range_bytes=2<<20):
    rec=CFG['files'][name]
    path=OUT/name
    if checked(path,rec['sha256']):return
    if verify:raise FileNotFoundError(name)
    part=OUT/(name+'.partial')
    download([resolve(h,name) for h in hubs],part,0,rec['bytes'],rec['bytes'],rec['sha256'],range_bytes)
    require(sha(part)==rec['sha256'],name+' verification failed')
    part.replace(path)
    print('installed',name,flush=True)

def extract(source,dest):
    with source.open('rb') as f:
        length=struct.unpack('<Q',f.read(8))[0]
        require(length==HEADER,'Unexpected Qwen3-Omni header')
        head=json.loads(f.read(length))
        rows={k.removeprefix('thinker.audio_tower.'):v for k,v in head.items() if k.startswith('thinker.audio_tower.')}
        require(len(rows)==TOWER['tensor_count'],'Unexpected audio tower layout')
        cursor=0
        for row in rows.values():
            lo,hi=row['data_offsets']
            require(lo==cursor and lo<hi<=TOWER['bytes'],'Invalid offsets')
            cursor=hi
        require(cursor==TOWER['bytes'],'Unexpected length')
        meta={'format':'pt','revision':TOWER['revision']}
        b=json.dumps(dict(__metadata__=meta,**rows),separators=(',',':')).encode()
        b+=b' '*(-len(b)%8)
        temp=dest.with_suffix('.partial')
        digest=hashlib.sha256()
        with temp.open('wb') as out:
            out.write(struct.pack('<Q',len(b))+b)
            while cursor:
                a=f.read(min(cursor,1<<22))
                require(a,'Unexpected end of file')
                out.write(a);digest.update(a);cursor-=len(a)
    require(digest.hexdigest()==TOWER['payload_sha256'],'Tower payload differs from reference')
    require(sha(temp)==TOWER['file_sha256'],'Unexpected tower SHA-256')
    temp.replace(dest)
    print('verified 525 audio tensors',dest.name,flush=True)

def get_tower(hubs,args):
    dest=OUT/'qwen3-aut.safetensors'
    if checked(dest,TOWER['file_sha256']):return
    if args.verify:raise FileNotFoundError(dest)
    if args.shard:
        require(sha(args.shard)==TOWER['source_sha256'],'Wrong upstream shard')
        extract(args.shard,dest);return
    cache=OUT/'.tower-parts'
    cache.mkdir(exist_ok=True)
    jobs=list(range(0,PREFIX,16<<20))
    urls=[resolve(h,SOURCE,True) for h in hubs]
    def fetch(i):
        f=cache/f'{i}.part'
        download(urls,f,i,min(i+(16<<20),PREFIX),TOWER['source_size'],range_bytes=args.range_mib<<20)
        print('audio chunk',1+jobs.index(i),'/',len(jobs),flush=True)
        return f
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        parts=list(pool.map(fetch,jobs))
    buf=cache/'tower.prefix'
    with buf.open('wb') as out:
        for f in parts:
            with f.open('rb') as src:shutil.copyfileobj(src,out,1<<20)
    require(buf.stat().st_size==PREFIX,'Incomplete tower')
    extract(buf,dest)
    for f in parts+[buf]:f.unlink()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--hub',choices=['auto','hf','ms'],default='auto')
    p.add_argument('--mode',choices=['all',*CFG['modes']],default='all')
    p.add_argument('--verify',action='store_true',help='Verify installed files offline')
    p.add_argument('--tower',action='store_true',help='Also fetch and verify the frozen AuT (about 1.30 GB)')
    p.add_argument('--shard',type=Path,help='Extract from a local, complete official shard 1')
    p.add_argument('--tower-only',action='store_true',help='Install or verify just AuT')
    p.add_argument('--workers',type=int,choices=range(1,13),default=4)
    p.add_argument('--range-mib',type=int,choices=(1,2,4,8,16),default=2,help='HTTP range size in MiB. Smaller requests can help on unstable links.')
    args=p.parse_args()
    OUT.mkdir(exist_ok=True)
    hubs=['hf','ms'] if args.hub=='auto' else [args.hub]
    if not args.tower_only:
        files=set(CFG['files'])
        if args.mode!='all':
            row=CFG['modes'][args.mode]
            files={row[k] for k in ('projector','gate','targets') if row[k]}
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            list(pool.map(lambda k:install(k,hubs,args.verify,args.range_mib<<20),sorted(files)))
    if args.tower or args.shard or args.tower_only:get_tower(hubs,args)
if __name__=='__main__':main()
