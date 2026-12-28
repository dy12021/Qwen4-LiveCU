"""One sequential owner of the Qwen4 state. Separate asynchronous CUDA image encoder.
Private per-launch files are destroyed even on rejected turns. No TCP service is started.
"""
from pathlib import Path
import ctypes,subprocess as sp,os,time,threading,queue,sys,json,struct,atexit,contextlib,tempfile,hashlib,re
from dataclasses import dataclass
import cv2,numpy as np
from .pcm import ROOT
clock=time.perf_counter
local=Path(os.environ['LOCALAPPDATA'])
sys.path.insert(0,str(local/'Programs/Strata/control/tools'))

cv2.setNumThreads(1)
def config():
    path=local/'Strata/install/strata-qwen4-35b-a3b-ud-q4_k_m.json'
    if not path.is_file():raise FileNotFoundError('Install the Strata Qwen4 UD-Q4_K_M profile first. See REPRODUCE.md')
    cfg=json.loads(path.read_text('utf8'))
    assert cfg['args'][0]=='--pack' and cfg['args'][2]=='--native'
    assert 'trunk40-UD-Q4_K_M' in cfg['args'][3]
    return cfg
def idle():
    lines=sp.check_output(['nvidia-smi','--query-gpu=index,name,memory.free,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True,creationflags=sp.CREATE_NO_WINDOW)
    return [a.split(', ') for a in lines.strip().splitlines()]
def check_gpus():
    a=idle()
    if len(a)<2 or min(int(x[2]) for x in a[:2])<14700:raise RuntimeError('Both GPUs need at least 14700 MiB free at launch. No existing process was stopped.')
    import psutil
    if psutil.virtual_memory().available<13*2**30:raise RuntimeError('Not enough free host memory')
    return a
class Proc:
    def __init__(self,cmd,folder,label,env):
        self.folder=Path(folder)
        (ROOT/'logs').mkdir(exist_ok=True)
        self.log=ROOT/'logs'/(label+'.log')
        self.f=self.log.open('w',encoding='utf8')
        self.f.write(json.dumps(cmd)+'\n')
        self.f.flush()
        self.p=sp.Popen(cmd,cwd=self.folder,stdin=sp.PIPE,stdout=sp.PIPE,stderr=self.f,
                        env=env,text=True,encoding='utf8',bufsize=1,creationflags=sp.CREATE_NO_WINDOW)
        atexit.register(self.close)
        self.q=queue.Queue()
        def pump():
            try:
                for r in self.p.stdout:self.q.put(r.rstrip())
            finally:self.q.put(None)
        threading.Thread(target=pump,daemon=True).start()
        try:
            while True:
                s=self.recv()
                if s.startswith('READY'):self.ready=s;break
        except BaseException:self.close();raise
    def send(self,s):
        self.p.stdin.write(s+'\n');self.p.stdin.flush()
    def recv(self):
        s=self.q.get(timeout=240)
        if s is None or s.startswith(('ERR','REFUSED','ERROR')):
            raise RuntimeError((s,self.log.read_text('utf8',errors='replace')[-1300:]))
        return s
    def close(self):
        if self.p.poll() is None:
            try:self.send('QUIT');self.p.wait(timeout=18)
            except Exception:
                if self.p.poll() is None:self.p.kill();self.p.wait(timeout=10)
        self.f.close()
        atexit.unregister(self.close)
    def __enter__(self):return self
    def __exit__(self,*args):self.close()
from .packet import Part,audio_part
def fresh_env():
    return {k:v for k,v in os.environ.items() if not k.startswith(('Q4PD_','STRATA_','LIVE_AUDIO','CUDA_VISIBLE_DEVICES','CUDA_DEVICE_ORDER'))}
class Vision(Proc):
    def __init__(self,folder,label,card=1,max_tokens=512):
        cfg=config()
        args=[str(ROOT/'runtime/vision.exe'),'--mmproj',cfg['vision']['mmproj'],'--gpu','--max-tokens',str(max_tokens),'--min-tokens','4']
        env=fresh_env()
        env.update(CUDA_DEVICE_ORDER='PCI_BUS_ID',CUDA_VISIBLE_DEVICES=str(card))
        self.lock=threading.Lock()
        super().__init__(args,folder,label+'-vision',env)
        assert self.ready.startswith('READY 2048')
    def encode(self,image,prior=None):
        """BGR pixels only. Optional prior and image share one time projection."""
        with self.lock:
            start=clock()
            if prior is not None and prior.shape!=image.shape:raise ValueError('Joint inputs must be aligned')
            src=[image] if prior is None else [prior,image]
            names=[]
            for i,x in enumerate(src):
                if x.ndim!=3 or x.shape[2]!=3 or x.dtype!=np.uint8:raise ValueError('Expected BGR uint8')
                names.append('capture%d.bmp'%i)
                # The bundled image reader on Windows uses WIC. Use lossless PNG for portability.
                names[-1]='capture%d.png'%i
                ok,buf=cv2.imencode('.png',x,[cv2.IMWRITE_PNG_COMPRESSION,1])
                if not ok:raise RuntimeError('PNG encoding failed')
                (self.folder/names[-1]).write_bytes(buf.tobytes())
            target=self.folder/'grid.sve'
            try:
                self.send('ENC '+'|'.join(names)+' grid.sve')
                s=self.recv()
                if not s.startswith('OK '):raise RuntimeError(s)
                b=target.read_bytes()
            finally:
                for name in names:(self.folder/name).unlink(missing_ok=True)
                target.unlink(missing_ok=True)
            magic,n,w,h,d=struct.unpack('<5i',b[:20])
            assert magic==0x31455653 and n==w*h==int(s.split()[1]) and d==2048 and len(b)==20+4*d*n
            ids=(248053,)+((248056 if prior is None else 248057),)*n+(248054,)
            return Part(ids,b,'image' if prior is None else 'video',n),round(1000*(clock()-start),3)
class Qwen(Proc):
    def __init__(self,folder,label,ctx=8192):
        cfg=config()
        args=[str(ROOT/'runtime/qwen4-live.exe'),'--serve','--gpu','0,1']+cfg['args'][:12]+[
            '--prefill','512','--kv','int8','--max-context',str(ctx),'--vram-reserve-mib','1300',
            '--ple-io','mmap','--mmap-experts','--conversation-cache-mib','0','--prompt-cache','3','--prompt-cache-every','0',
            '--vision','--pool-workers','12','--spec','2','--lookup-max-t','0','--layer-split','auto','--short-read','8']
        env=fresh_env()
        env.update(Q4PD_LINEAR='1',Q4PD_VISION='1',LIVE_AUDIO='1',STRATA_E12_DECODE='0',STRATA_PREFILL_CPU_SHARE='0',STRATA_FILL_AHEAD='32')
        from strata_tokenizer import Tokenizer
        self.tok=Tokenizer.from_gguf(cfg['args'][3])
        self.ctx=ctx
        self.lock=threading.Lock()
        self.control=threading.Lock()
        self.inflight=False
        self.live_tag=None
        super().__init__(args,folder,label+'-qwen',env)
        ctypes.windll.psapi.EmptyWorkingSet(ctypes.c_void_p(int(self.p._handle)))
    def text(self,s,special=False):
        return Part(tuple(self.tok.encode(s,parse_special=special)))
    def prompt(self,system,items):
        return [self.text('<|im_start|>system\n',True),self.text(system),self.text('<|im_end|>\n',True)]+self.user(items)
    def user(self,items):
        return [self.text('<|im_start|>user\n',True)]+[self.text(s) if isinstance(s,str) else s for s in items]+[self.text('<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n',True)]
    def history_reply(self,ans):
        ids=tuple(ans['tokens'])
        return Part(ids+( () if ids[-1:]==(248046,) else (248046,) )+self.text('\n').ids)
    def interrupt(self,tag=None):
        with self.control:
            if self.inflight and (tag is None or tag==self.live_tag) and self.p.poll() is None:
                self.send('STOP')
                return True
        return False
    def infer(self,parts,limit=12,tag=None,still_current=None,pin=0):
        with self.lock:
            t=clock()
            ids=[j for p in parts for j in p.ids]
            if len(ids)+limit>self.ctx-8:raise ValueError('Context capacity exceeded')
            blob=self.folder/'request.sve'
            media=[p for p in parts if p.payload]
            try:
                if media:
                    with blob.open('wb') as f:
                        for p in media:f.write(p.payload)
                    opts=f'pin={int(pin)} ' if 0<pin<len(ids)-1 else ''
                    cmd=f'GENI {limit} {opts}request.sve '
                else:cmd=f'GEN {limit} '
                with self.control:
                    if still_current is not None and not still_current():raise InterruptedError('Superseded before GPU read')
                    self.send(cmd+','.join(map(str,ids)))
                    self.inflight=True
                    self.live_tag=tag
                out=[];times=[]
                while True:
                    line=self.recv()
                    if line.startswith('T '):
                        out.append(int(line.split()[1]));times.append(round(1000*(clock()-t),3))
                    elif line.startswith('DONE '):break
            finally:
                with self.control:
                    self.inflight=False
                    self.live_tag=None
                blob.unlink(missing_ok=True)
            a=line.split()
            answer=self.tok.decode(out[:-1] if out[-1:]==[248046] else out)
            return dict(output=answer,tokens=out,finish=a[5],ms=round((clock()-t)*1e3,3),first_ms=times[0] if times else None,
                        n=len(ids),reused=int(a[8]),read=int(a[14]),pp_ms=float(a[3]),decode_ms=float(a[4]),
                        audio_tokens=sum(p.n for p in media if p.kind=='audio'),vision_tokens=sum(p.n for p in media if p.kind!='audio'),
                        audio_keys=[p.key for p in media if p.kind=='audio'],image_keys=[p.key for p in media if p.kind!='audio'])
@contextlib.contextmanager
def engines(label,card=1):
    if not re.fullmatch(r'[a-zA-Z0-9_-]+',label):raise ValueError(label)
    check_gpus()
    with tempfile.TemporaryDirectory(prefix='trial-',dir=ROOT/'runtime') as folder,Vision(folder,label,card) as v,Qwen(folder,label) as model:
        yield model,v
