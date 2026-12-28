"""Real-time audio ingress. The capture callback only does onset, buffering and cancellation.
Decoding runs off the input thread. A final sample can never be evicted by a partial prefix.
"""
from .pcm import *
from .packet import audio_part
from collections import deque
import threading,queue,re
from dataclasses import dataclass,field
clock=time.perf_counter
# The development corpus includes natural correction pauses up to 620 ms.
# Stable features can preview early, only a complete utterance can receive a permit.
VOICE_TAIL_MS=660
@dataclass
class Prefix:
    tag:int
    onset:float
    latest:float
    ready:float
    samples:np.ndarray
    final:bool
    reason:str=''
    stable:bool=False
    @property
    def ms(self):return round(len(self.samples)*1000/RATE,1)
@dataclass
class Signal:
    part:object
    mode:str
    preview:str
    decision:str
    detail:dict=field(default_factory=dict)
    @property
    def executable(self):return self.decision=='target' and self.part is not None
class Segmenter:
    """16 kHz s16-style float32 mono in strict 20 ms frames. Samples stay in memory."""
    def __init__(self,on_start,on_prefix,tail_ms=VOICE_TAIL_MS,every_ms=240,max_ms=7400,threshold=.006,on_activity=None,on_resume=None):
        self.on_activity=on_activity
        self.on_resume=on_resume
        self.start=on_start;self.put=on_prefix
        self.tail=max(4,round(tail_ms/20));self.stride=max(5,round(every_ms/20))
        self.max=max(20,min(380,round(max_ms/20)));self.threshold=threshold
        self.reset()
    def reset(self):
        self.pre=deque(maxlen=5);self.frames=[];self.tag=None;self.quiet=0
        self.voiced=0;self.next=self.stride;self.over=False;self.level=0.
        self.noise=.0008
    def _send(self,t,final,stable=False):
        reason='too long' if self.over else ('too short' if self.voiced<3 else '')
        x=np.concatenate(self.frames).astype('f4',copy=False)
        if (final or stable) and not reason:x=trim(x,100,120)
        self.put(Prefix(self.tag,self.began,self.last,t,x,final,reason,stable))
    def push(self,a,t=None):
        if t is None:t=clock()
        if a.shape!=(FRAME,) or not np.all(np.isfinite(a)):raise ValueError('Expected finite 20 ms PCM blocks')
        self.level=float(np.sqrt(np.mean(a*a)))
        high=self.level>=max(self.threshold,3.4*self.noise)
        low=self.level>=max(.0024,2.1*self.noise)
        if self.tag is None:
            if not high:
                # A weak sound can veto a pending action without becoming a command.
                if self.on_activity and (self.level>max(.002,2.25*self.noise) or float(np.max(np.abs(a)))>max(.008,6.*self.noise)):
                    self.on_activity(t)
                self.noise=.97*self.noise+.03*min(self.level,.008)
                self.pre.append(a.copy());return
            self.began=t
            self.tag=self.start(t)
            self.frames=list(self.pre)
            self.last=t
            self.next=self.stride+len(self.frames)
        if low:
            # Preserve audio before a mid-sentence pause, but invalidate its provisional action.
            if self.quiet>=7 and self.on_resume and not self.over:
                self.tag=self.on_resume(t)
                self.next=len(self.frames)+3
            self.last=t;self.quiet=0;self.voiced+=1
        else:self.quiet+=1
        if len(self.frames)>=self.max:self.over=True
        if not self.over:self.frames.append(a.copy())
        if self.quiet>=self.tail:
            self._send(t,True)
            self.reset()
        elif self.quiet==7 and self.voiced>=3 and not self.over:
            self._send(t,False,True)
        elif self.quiet==0 and not self.over and len(self.frames)>=self.next and self.voiced>=3:
            self.next+=self.stride
            self._send(t,False)
    def finish(self):
        if self.tag is not None:
            self._send(clock(),True);self.reset()
DIRECT_PROJECTOR='bridge-dialog.safetensors'
DIRECT_GATE='domain-balanced.safetensors'
class Frontend:
    def __init__(self,device='cuda:0',modes=('word','direct','varied','free'),guard=True,projector=DIRECT_PROJECTOR):
        self.guard=None
        self.device=device
        self.modes=tuple(modes)
        if any(k in modes for k in ('direct','word','varied')):
            from .aut import AuT,torch
            torch.set_num_threads(2)
            self.aut=AuT(device)
        if 'word' in modes:
            from .bridge import AudioBridge
            self.word=AudioBridge.open(device,'bridge-local.safetensors')
        if 'direct' in modes:
            from .sequence import SequenceBridge
            self.seq=SequenceBridge.open(device,projector)
            if guard:
                from .guard import DomainGate
                self.guard=DomainGate.open(device, DIRECT_GATE if guard is True else guard)
        if 'varied' in modes:
            from .sequence import SequenceBridge
            from .guard import DomainGate
            self.varied=SequenceBridge.open(device,'bridge-varied.safetensors')
            self.varied_gate=DomainGate.open(device,'domain-varied.safetensors')
        if 'free' in modes:
            from .sense import Sense
            self.sense=Sense()
        self.mutex=threading.Lock()
    def process(self,pcm,mode):
        t=clock()
        if mode not in self.modes:raise ValueError(mode)
        if len(pcm)<FRAME or len(pcm)>RATE*8:return Signal(None,mode,'','length')
        with self.mutex:
            if mode=='free':
                a=self.sense.logits(pcm)
                t1=clock()
                vec,msg,score,times=self.sense.project(a)
                d=dict(units=len(vec),times=times,confidence=round(float(np.mean(score)),4) if score else 0.,frames=len(a)-4)
                decision=classify_text(msg)
                if len(vec)>80 or not len(vec) or d['confidence']<.48:decision='uncertain'
            else:
                from .aut import torch
                with torch.inference_mode():
                    x=self.aut(pcm)
                    if x.is_cuda:torch.cuda.current_stream(self.device).synchronize()
                    t1=clock()
                    if mode=='word':
                        h,c,p=self.word.project(x[None],torch.tensor([len(x)],device=x.device),'regression')
                        sc,idx=c[0].topk(2)
                        msg=self.word.labels[int(idx[0])]
                        d=dict(units=1,min_cos=float(sc[0]),min_gap=float(sc[0]-sc[1]))
                        ok=d['min_cos']>=.80 and d['min_gap']>=.15
                    else:
                        h,d=(self.varied if mode=='varied' else self.seq).project(x)
                        msg=d.pop('preview')
                        ok=d['min_cos']>=.73 and d['min_gap']>=.105 and d['length_score']>=.68 and d['aux_agrees']
                    vec=h.float().cpu().numpy()
                    d['frames']=len(x)
                    if msg=='Stop':decision='stop'
                    elif msg=='Other':decision='other'
                    elif not ok:decision='uncertain'
                    else:decision='target'
                    gate=self.varied_gate if mode=='varied' else self.guard if mode=='direct' else None
                    if gate is not None:
                        d['domain']=gate.score(x)
                        if d['domain']<.5 and decision=='target':decision='out of scope'
            part=audio_part(vec) if 0<len(vec)<=80 else None
            d.update(encoder_ms=round(1e3*(t1-t),3),total_ms=round(1e3*(clock()-t),3))
        return Signal(part,mode,msg,decision,d)
def classify_text(msg):
    """A conservative interrupt filter. Never expands text into a click target."""
    if not msg.strip():return 'uncertain'
    m=re.sub(r'[\s。？！、!,.，?]','',msg.lower())
    if any(s in m for s in ('不要','别点','别动','别按','别选','先别','等一','等会','不对','停下','先停','住手','停止','算了','等下','等等','先不','取消操作','慢着','打住','stop','never mind','nevermind','pause','don’t','don\'t')) or m in ('停','等','不要','不','算啦','先等','wait'):return 'stop'
    if any(s in m for s in ('你知道','是什么','是不是','可以吗','能不能','怎么','为什么','介绍','什么颜色','多少','描述','几点','看见','看得见','你好','谢谢','天气','请问','什么','几个','吗','哪里','在哪','howmany','what','whereis')):return 'other'
    return 'target'
class AsyncSpeech:
    """One replaceable partial and one terminal prefix per active turn."""
    def __init__(self,front,mode,on_start,on_signal,on_error,**opts):
        self.front=front;self.mode=mode;self.on_signal=on_signal;self.on_error=on_error
        self.cv=threading.Condition();self.pending=None;self.dead=False
        self.segmenter=Segmenter(on_start,self.enqueue,**opts)
        self.thread=threading.Thread(target=self._run,daemon=True,name='acoustic-features')
        self.thread.start()
    def enqueue(self,p):
        with self.cv:
            if self.dead:return
            if self.pending is None or p.tag!=self.pending[0].tag or not self.pending[0].final:
                self.pending=(p,self.mode)
            self.cv.notify()
    def _run(self):
        while True:
            with self.cv:
                self.cv.wait_for(lambda:self.dead or self.pending is not None)
                if self.dead:return
                p,mode=self.pending;self.pending=None
            try:
                s=self.front.process(p.samples,mode) if not p.reason else Signal(None,mode,'',p.reason)
                self.on_signal(p,s,clock())
            except Exception as e:self.on_error(e)
    def close(self):
        with self.cv:self.dead=True;self.pending=None;self.cv.notify_all()
        self.thread.join(4)
class PCMInput:
    """Packetize arbitrary driver buffers. Resample the continuous stream with FFmpeg if needed."""
    def __init__(self,rate,channels=1):
        self.rate=int(rate);self.channels=int(channels);self.buffer=np.empty(0,'f4')
        self.convert=None
        if self.channels not in (1,2) or not 8000<=self.rate<=192000:raise ValueError('Unsupported input format')
        if self.rate!=RATE:
            import av
            self.av=av
            self.convert=av.AudioResampler(format='fltp',layout='mono',rate=RATE)
    def blocks(self,data):
        a=np.frombuffer(data,dtype='<i2').astype('f4')/32768.
        if self.channels==2:a=a.reshape(-1,2).mean(1)
        if self.convert is not None:
            f=self.av.AudioFrame.from_ndarray(a[None,:],format='fltp',layout='mono')
            f.sample_rate=self.rate
            frames=[z.to_ndarray().reshape(-1) for z in self.convert.resample(f)]
            if not frames:return
            a=np.concatenate(frames)
        if len(self.buffer):a=np.concatenate((self.buffer,a))
        stop=(len(a)//FRAME)*FRAME
        self.buffer=a[stop:].copy()
        for k in range(0,stop,FRAME):yield a[k:k+FRAME]
class Microphone:
    """Created only in response to a user's explicit microphone request."""
    def __init__(self,segmenter,on_error,device=None):
        import pyaudio
        self.pa=pyaudio.PyAudio()
        self.seg=segmenter;self.enabled=True
        def callback(data,n,when,status):
            try:
                if not self.enabled:return None,pyaudio.paComplete
                if status:raise IOError(f'Audio device discontinuity {status} ({n} samples)')
                for frame in self.bridge.blocks(data):
                    if self.enabled:self.seg.push(frame)
                return None,pyaudio.paContinue
            except Exception as e:
                if self.enabled:on_error(e)
                return None,pyaudio.paAbort
        try:
            info=self.pa.get_default_input_device_info() if device is None else self.pa.get_device_info_by_index(device)
            idx=int(info['index']);rate0=round(info['defaultSampleRate'])
            last=None
            for rate,ch in dict.fromkeys([(RATE,1),(rate0,1),(rate0,2),(48000,1),(44100,1)]):
                if ch>int(info['maxInputChannels']):continue
                self.bridge=PCMInput(rate,ch)
                try:
                    self.stream=self.pa.open(format=pyaudio.paInt16,channels=ch,rate=rate,input=True,input_device_index=idx,
                        frames_per_buffer=round(rate*.02),stream_callback=callback,start=True)
                    return
                except (ValueError,OSError) as e:last=e
            raise RuntimeError('无法打开音频输入设备。'+str(last))
        except BaseException:self.pa.terminate();raise
    def close(self):
        self.enabled=False
        try:
            if self.stream.is_active():self.stream.stop_stream()
        finally:
            self.stream.close();self.pa.terminate()
            self.seg.reset()
