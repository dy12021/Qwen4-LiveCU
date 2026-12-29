"""Real-time audio ingress. The microphone callback only enqueues driver packets.
Decoding runs off the input thread. A terminal prefix outranks provisional ones.
"""
from .pcm import *
from .packet import audio_part
from collections import deque
import threading,queue,re
from dataclasses import dataclass,field
from .intent import acoustic_intent, classify_live, compact, corrected, halted, is_repeat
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
    support:object=None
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
        # The adaptive route only uses the local ASR head and existing native
        # weights. No voice samples, decoded text or embeddings leave this PC.
        modes=tuple(dict.fromkeys(tuple(modes)+(('free','direct') if 'smart' in modes else ())))
        self.modes=modes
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
        if 'smart' in modes:
            from .token_audio import Wordpieces
            self.wordpieces=Wordpieces()
        self.mutex=threading.RLock()
        self.startup_ms=0.
        if 'smart' in modes and self.aut.device.type=='cuda':
            self._prepare_stream()
    def _prepare_stream(self):
        """Pay lazy encoder setup before Ready, off the microphone and UI threads.

        One short prefix and two complete acoustic windows cover the common
        CUDA paths. No session, text prompt, input device or action exists yet.
        Discard every feature and classification, including the silence itself.
        """
        begin=clock()
        silence=np.zeros(2*RATE,'f4')
        self.sense.logits(silence[:14*FRAME])
        self.process(silence,'direct')
        self.process(silence[:20*FRAME],'direct')
        self.startup_ms=round(1000*(clock()-begin),3)
    def _posterior(self,pcm,start,lattice=None):
        a=self.sense.logits(pcm)
        t1=clock()
        vec,msg,score,times=self.sense.project(a,lattice=lattice)
        d=dict(units=len(vec),times=times,confidence=round(float(np.mean(score)),4) if score else 0.,frames=len(a)-4)
        decision=classify_text(msg)
        if decision!='stop' and (len(vec)>80 or not len(vec) or d['confidence']<.48):decision='uncertain'
        part=audio_part(vec) if 0<len(vec)<=80 else None
        d.update(encoder_ms=round(1e3*(t1-start),3),total_ms=round(1e3*(clock()-start),3))
        return Signal(part,'free',msg,decision,d)
    def _confirm_name(self,pcm,lattice,times,label):
        """Cross-check an explicit multi-character label when the complete
        utterance could not use the native route. Never discard the request
        (especially its spatial qualifiers) or create a token from a name.
        """
        if not label or len(times)!=len(lattice):return
        chars=[s for s,_ in lattice]
        if not chars or any(len(ch)!=1 for ch in chars):return
        words=''.join(chars)
        stem=re.sub(r'(?:按钮|键|吧|吗|就行了|谢谢)+$','',words)
        name=next((s for s,v in NATIVE_LABEL.items() if v==label and len(s)>1 and stem.endswith(s)),None)
        if not name:return
        pos=len(stem)-len(name)
        stem_before=stem[:pos]
        if not pos or not re.search(r'点击|单击|按下|选中|点一下|按一下|请选|帮我选',stem_before):return
        if corrected(words) or halted(words):return
        end=round(times[len(stem)]*RATE) if len(stem)<len(times) else len(pcm)
        if not .11<=end/RATE-times[pos]<=2.6:return
        start=round(times[pos]*RATE)
        if start<round(.30*RATE):return
        # Require both offsets to agree on the bare label. Neither offset
        # may choose between two spatially qualified alternatives.
        support=None
        for shift in (.24,.30):
            a=pcm[start-round(shift*RATE):end]
            vote=self.process(a,'direct')
            if vote.decision=='stop':return '',None
            if not vote.executable or vote.preview!=label or vote.detail.get('domain',0)<.9:return
            if support is None:support=vote.part
        return '',support
    def _check_tail(self,pcm,lattice,times):
        """Two overlapping windows of the actual speech may corroborate an
        ambiguous one-syllable object. Do not drop spatial qualifiers, derive
        an embedding from a label, or change the displayed original words.
        """
        if not times or len(lattice)!=len(times) or len(times)<2:return
        # An explicit trailing word for "button" is outside the name.
        suffix=2 if len(lattice)>=4 and ''.join(w for w,_ in lattice[-2:])=='按钮' else 0
        pos=len(lattice)-suffix-1
        word=compact(lattice[pos][0])
        if len(word)!=1 or expected_label(word) or word.isdigit() or word in '一二三四五六七八九十零':return
        prefix=compact(''.join(s for s,_ in lattice[:pos]))
        if not re.search(r'(?:选|点|按|选择|点击|单击|按下|选中|选一下|点一下|按一下)(?:(?:左边|右边|左侧|右侧)?(?:那个|这个|(?:对话框|提示框|弹窗)的?))?$',prefix):return
        # The label must already be among the acoustic alternatives. A
        # conflict or a low-domain crop leaves the original features alone.
        alternatives={NATIVE_LABEL[w]:(w,cost) for w,cost in lattice[pos][1]
                      if len(w)==1 and w in NATIVE_LABEL and 0<=cost<=7.}
        end=round(times[pos+1]*RATE) if suffix else len(pcm)
        if not alternatives or not .08<=end/RATE-times[pos]<=.85:return
        # Use the acoustic onset, not character counts or an assumed speaking
        # rate. Overlapping windows must agree. Never infer an imperative from
        # a suffix, especially when the entire reading was not a command.
        cuts=list(dict.fromkeys(max(0,round((times[pos]-t)*RATE)) for t in (.24,.30,.18,.36)))
        votes=[]
        for i,start in enumerate(cuts):
            # If exactly one native reading passed on the three adjacent
            # CTC frames, allow one more frame of preceding sound. Keep
            # the two-vote minimum and never promote a CTC-absent label.
            if i==3 and len(votes)!=1:break
            if any(abs(start-offset)<FRAME*2 for offset,_,_ in votes):continue
            evidence=self.process(pcm[start:end],'direct')
            if evidence.decision=='stop':return '',None
            if not evidence.executable or evidence.detail.get('domain',0)<.9:continue
            name=evidence.preview
            # A longer crop may also contain a location. A location can
            # corroborate a label only when explicitly present and matching.
            # It cannot supply the embedding: require a bare-label vote too.
            side=re.fullmatch(r'(left|right)\s*(Yes|No)',name)
            if side:
                expected,opposite=('左','右') if side[1]=='left' else ('右','左')
                if opposite in prefix:return '',None
                if expected not in prefix:continue
                name=side[2]
            if name in alternatives:
                if votes and votes[0][1]!=name:return '',None
                votes.append((start,name,evidence))
            elif name in NATIVE_LABEL.values():
                return '',None
        if len(votes)<2:return
        first=next((v for _,name,v in votes if v.preview==name),None)
        if not first:return
        alternative,cost=alternatives[first.preview]
        # Weak CTC candidates also need a close reading of the final
        # syllable on its own. No new candidate can be introduced here.
        if cost>4.6:
            segment=pcm[max(0,round((times[pos]-.12)*RATE)):end]
            units=[]
            self.sense.project(self.sense.logits(segment),lattice=units)
            if not units:return
            best,rest=units[-1]
            if best!=alternative and not any(w==alternative and 0<=c<=1.5 for w,c in rest):return
        return alternative,first.part
    def _smart(self,pcm,partial=False):
        """A local ASR-assisted path. Diagnostic text is never a Qwen prompt.

        For known short labels we can use the native embedding if the two
        independent heads agree. An explicit stop or a weak ASR reading wins
        over every proposal. Longer requests use the soft posterior sequence.
        """
        start=clock()
        with self.mutex:
            lattice=[]
            s=self._posterior(pcm,start,lattice)
            m=compact(s.preview)
            decision,hint=acoustic_intent(m,lattice)
            info=dict(s.detail,path='posterior',correction=corrected(m))
            if not partial and decision not in ('stop','target'):
                withdrawal=self.sense.short_stop(pcm,lattice)
                if withdrawal:
                    info.update(path='veto',first_reading=s.preview,total_ms=round((clock()-start)*1000,3))
                    return Signal(None,'smart',withdrawal,'stop',info)
            if hint:info['homophone']=hint
            if decision=='uncertain' and m:info['possible_veto']=True
            part=s.part
            if decision!='stop' and (part is None or info['confidence']<.58):
                decision='uncertain'
            # These aliases only compare the two heads; they cannot construct
            # an embedding or choose a location. Preserve the literal reading
            # and show a separate hint for a possible homophone.
            label=expected_label(m)
            if is_repeat(m):label='same button as last time'
            count_like=m in ('技术','记数','计数') or (
                decision=='target' and m.endswith(('技术','技术吧','记数','计数','计数吧','技术按钮')))
            if count_like:label='Count'
            if not partial and label and decision not in ('stop','uncertain','incomplete') and (decision=='target' or count_like):
                native=self.process(pcm,'direct')
                info['native']=native.preview
                if native.decision=='stop':
                    decision='stop'
                elif native.executable and equivalent(native.preview,label,m):
                    part=native.part
                    info.update(path='native',units=native.part.n,domain=native.detail.get('domain'))
                    if count_like and '计数' not in m:
                        info['homophone']='计数'
                    decision='target'
                elif count_like and '计数' not in m:
                    info['ambiguous']=True
                    decision='uncertain'
            support=None
            if not partial and decision=='target' and info['path']!='native':
                vectors,n=self.wordpieces.project(lattice)
                if vectors is None:decision='uncertain'
                else:
                    part=audio_part(vectors)
                    info.update(units=len(vectors),path='wordpieces',mixed=n)
                    check=self._confirm_name(pcm,lattice,info['times'],label) if label else None
                    if not check:check=self._check_tail(pcm,lattice,info['times'])
                    if check:
                        if check[1] is None:
                            info['conflict']=True
                            decision='uncertain'
                        else:
                            hint,support=check
                            if hint:
                                info['homophone']=hint
                                info['ambiguous_label']=True
                            if not hint and plain_label(m,label):
                                # Two AuT crops and the full CTC name agree.
                                # No location, verbal correction or other
                                # object can be lost by dropping politeness.
                                part,support=support,None
                                info.update(path='native',units=part.n,confirmed_name=True)
                            else:
                                info['path']='wordpieces+native'
                    info.pop('times',None)
            info['total_ms']=round((clock()-start)*1000,3)
            return Signal(part,'smart',s.preview,decision,info,support)
    def prefix(self,pcm,mode):
        if mode=='smart':return self._smart(pcm,partial=True)
        return self.process(pcm,mode)
    def process(self,pcm,mode):
        t=clock()
        if mode not in self.modes:raise ValueError(mode)
        if len(pcm)<FRAME or len(pcm)>RATE*8:return Signal(None,mode,'','length')
        if mode=='smart':return self._smart(pcm)
        with self.mutex:
            if mode=='free':
                return self._posterior(pcm,t)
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
NATIVE_LABEL={
    '查找下一个':'Find Next','查找上一个':'Find Previous','替换':'Replace',
    '全部替换':'Replace All','替换全部':'Replace All','重置':'Reset',
    '计数':'Count','关闭':'Close','是':'Yes','否':'No','确定':'OK',
    '打开':'Open','复制':'Copy','粘贴':'Paste','保存':'Save','撤销':'Undo',
    '查找全部':'Find All','全选':'Select All','关掉':'Close',
    '另存为':'Save As','全部保存':'Save All','文件':'File','取消':'Cancel',
    '刷新':'Refresh','搜索':'Search','新建':'New','返回':'Back','下一步':'Next',
    '允许':'Allow','拒绝':'Deny','忽略':'Ignore','应用':'Apply','帮助':'Help',
    '设置':'Settings','删除':'Delete','重试':'Retry','跳过':'Skip','继续':'Continue',
    '同意':'Agree','不同意':'Decline','剪切':'Cut','重做':'Redo','放大':'Zoom In','缩小':'Zoom Out',
}
def expected_label(m):
    """An independent cross-check only. Never turn this label into model input."""
    if m in NATIVE_LABEL:return NATIVE_LABEL[m]
    tail=re.sub(r'(?:这个|那个|一下|按钮|操作|按一下|单击|一遍|就好|就行|吧|吗|好吗|可以吗|谢谢|键)+$','',m)
    return next((NATIVE_LABEL[w] for w in sorted(NATIVE_LABEL,key=len,reverse=True)
                 if tail.endswith(w)),None)

def plain_label(m,label):
    """An exact bare object after a polite click verb, no extra modifiers."""
    stem=re.sub(r'(?:按钮|键|吗|吧|谢谢)+$','',m)
    name=next((k for k,v in NATIVE_LABEL.items()
               if v==label and len(k)>1 and stem.endswith(k)),None)
    if not name:return False
    return bool(re.fullmatch(r'(?:能不能|能否|可否|可以|可不可以|麻烦|劳驾|请|帮我|帮忙|您|你|我想|我想请你)*+'
                             r'(?:点击|单击|选中|点一下|按一下|按下)',stem[:-len(name)]))

def equivalent(prediction,expected,spoken):
    words=prediction.casefold().split()
    if words and words[0] in ('left','right','top','bottom'):
        side=words.pop(0)
        opposite={'left':'右','right':'左','top':'下面','bottom':'上面'}[side]
        if opposite in spoken:return False
    target=expected.casefold().split()
    return bool(target) and words in (target,target+target)

def classify_text(msg):
    """A conservative interrupt filter. Never expands text into a click target."""
    if not msg.strip():return 'uncertain'
    m=re.sub(r'[\s。？！、!,.，?]','',msg.lower())
    if halted(m) and m not in ('取消','取消按钮','cancel'):return 'stop'
    if any(s in m for s in ('不要','别点','别动','别按','别选','先别','等一','等会','不对','停下','先停','住手','停止','算了','等下','等等','先不','取消操作','慢着','打住','stop','never mind','nevermind','pause','don’t','don\'t')) or m in ('停','等','不要','不','算啦','先等','wait'):return 'stop'
    if classify_live(m)=='target':return 'target'
    if any(s in m for s in ('你知道','是什么','是不是','可以吗','能不能','怎么','为什么','介绍','什么颜色','多少','描述','几点','看见','看得见','你好','谢谢','天气','请问','什么','几个','吗','哪里','在哪','howmany','what','whereis')):return 'other'
    return 'target'
class AsyncSpeech:
    """One replaceable partial and one terminal prefix per active turn."""
    def __init__(self,front,mode,on_start,on_signal,on_error,**opts):
        self.front=front;self.mode=mode;self.on_signal=on_signal;self.on_error=on_error
        self.cv=threading.Condition();self.pending=None;self.dead=False
        self._start=on_start;self._opts=opts
        self.select(mode)
        self.thread=threading.Thread(target=self._run,daemon=True,name='acoustic-features')
        self.thread.start()
    def select(self,mode,microphone=False):
        from .listening import SmartSegmenter,ready
        streaming=mode=='smart' or (microphone and ready())
        cls=SmartSegmenter if streaming else Segmenter
        segmenter=cls(self._start,self.enqueue,**self._opts)
        with self.cv:
            self.mode=mode;self.segmenter=segmenter;self.pending=None
        return segmenter
    def enqueue(self,p):
        with self.cv:
            if self.dead:return
            if self.pending is None or p.tag!=self.pending[0].tag or not self.pending[0].final:
                self.pending=(p,self.mode,self.segmenter)
            self.cv.notify()
    def _run(self):
        cached=None
        while True:
            with self.cv:
                self.cv.wait_for(lambda:self.dead or self.pending is not None)
                if self.dead:return
                p,mode,stream=self.pending;self.pending=None
            try:
                if p.reason:
                    s=Signal(None,mode,'',p.reason)
                elif (p.final and cached and cached[0]==p.tag and cached[1] is stream
                      and cached[2] is p.samples and cached[3].mode==mode):
                    s=cached[3]
                elif not p.final and not p.stable and mode=='smart':
                    s=self.front.prefix(p.samples,mode)
                else:
                    s=self.front.process(p.samples,mode)
                cached=(p.tag,stream,p.samples,s) if p.stable and not p.reason else None
                if stream is not self.segmenter or self.dead:continue
                if hasattr(stream,'feedback'):
                    stream.feedback(p,s.decision,s.preview)
                self.on_signal(p,s,clock())
            except Exception as e:
                if stream is self.segmenter and not self.dead:self.on_error(e)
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
        if self.channels==2:
            stereo=a.reshape(-1,2)
            left,right=stereo.T
            power=np.mean(stereo**2,axis=0)
            mono=stereo.mean(1)
            # A dead channel or a phase-inverted stereo driver can cancel
            # speech completely. Prefer one channel only in these cases.
            if float(mono@mono)<.32*len(mono)*max(power):
                if not hasattr(self,'side') or power[self.side]*2<max(power):
                    self.side=int(power.argmax())
                a=stereo[:,self.side].copy()
            else:a=mono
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
@dataclass(frozen=True)
class InputChoice:
    index:int
    name:str
    host:int
    label:str


def input_choices():
    """Enumerate input devices without starting a stream. Called on user request only."""
    import pyaudio
    pa=pyaudio.PyAudio()
    try:
        items=[]
        for idx in range(pa.get_device_count()):
            info=pa.get_device_info_by_index(idx)
            if int(info.get('maxInputChannels',0))<=0:continue
            host=int(info['hostApi'])
            api=pa.get_host_api_info_by_index(host).get('name','')
            name=str(info['name'])
            text=f"{name} · {api}"
            items.append(InputChoice(idx,name,host,text))
        return items
    finally:pa.terminate()


class InputPump:
    """Bounded handoff from PortAudio to a single PCM/VAD worker.

    Never join speech on opposite sides of a dropped packet. Invalidate the
    current permit, discard the rest of the utterance and require a quiet gap.
    An unrecoverable device failure closes the session's microphone.
    """
    def __init__(self,seg,rate,channels,on_error,on_gap=None,watchdog=2.):
        self.seg=seg
        self.format=(int(rate),int(channels))
        self.bridge=PCMInput(*self.format)
        self.on_error=on_error
        self.on_gap=on_gap
        self.watchdog=watchdog
        self.queue=queue.Queue(maxsize=12)
        self.gap=threading.Event()
        self.closed=threading.Event()
        self.muted=False
        self.quiet=0
        self.last=clock()
        self.gaps=deque(maxlen=4)
        self.thread=threading.Thread(target=self._run,daemon=True,name='PCM-input')
    def start(self):
        self.last=clock()
        self.thread.start()
    def submit(self,data,frames,status=0):
        if self.closed.is_set():return False
        if status or not data or len(data)!=frames*2*self.format[1]:
            self.gap.set()
        elif not self.gap.is_set():
            try:self.queue.put_nowait((clock(),data))
            except queue.Full:self.gap.set()
        return True
    def _reset(self):
        if self.on_gap is None:raise IOError('麦克风输入中断，已撤销待执行动作。')
        self.on_gap()
        now=clock()
        self.gaps.append(now)
        if len(self.gaps)>=4 and now-self.gaps[0]<4:
            raise IOError('麦克风连续丢帧。请重选输入设备后再试。')
        self.seg.reset()
        self.bridge=PCMInput(*self.format)
        self.muted=True;self.quiet=0
        while True:
            try:self.queue.get_nowait()
            except queue.Empty:break
        self.gap.clear()
        self.last=now
    def _run(self):
        try:
            while not self.closed.is_set():
                if self.gap.is_set():
                    self._reset()
                    continue
                try:when,data=self.queue.get(timeout=.025)
                except queue.Empty:
                    if clock()-self.last>self.watchdog:
                        raise IOError('麦克风已断开，请检查输入设备。')
                    continue
                self.last=clock()
                if self.gap.is_set() or self.last-when>.26:
                    self.gap.set()
                    continue
                blocks=list(self.bridge.blocks(data))
                for j,frame in enumerate(blocks):
                    if self.closed.is_set() or self.gap.is_set():break
                    if self.muted:
                        level=float(frame.std())
                        detector=getattr(self.seg,'vad',None)
                        if detector is not None:
                            detector.push(frame,float(np.abs(frame).max()))
                            gap=level<.035 and detector.prob<.12
                        else:
                            gap=level<.003
                        self.quiet=self.quiet+1 if gap else 0
                        if self.quiet>=35:
                            self.muted=False
                            self.seg.reset()
                        continue
                    self.seg.push(frame,when-(len(blocks)-j-1)*.02)
        except Exception as e:
            if not self.closed.is_set():
                self.closed.set()
                self.on_error(e)
    def close(self):
        self.closed.set()
        if self.thread.is_alive() and self.thread is not threading.current_thread():
            self.thread.join(2.)
        if not self.thread.is_alive():self.seg.reset()


class Microphone:
    """Created only in response to a user's explicit microphone request."""
    def __init__(self,segmenter,on_error,device=None,on_gap=None):
        import pyaudio
        self.pa=pyaudio.PyAudio()
        self.seg=segmenter
        self.stream=None
        self.pump=None
        try:
            idx=device.index if isinstance(device,InputChoice) else device
            info=self.pa.get_default_input_device_info() if idx is None else self.pa.get_device_info_by_index(idx)
            if isinstance(device,InputChoice) and (str(info['name']),int(info['hostApi']))!=(device.name,device.host):
                raise RuntimeError('所选麦克风已变化，请刷新后重新选择。')
            self.name=str(info['name'])
            idx=int(info['index']);rate0=round(info['defaultSampleRate'])
            last=None
            # Let PCMInput see both channels before a Windows mono mix can
            # cancel inverted inputs. A single-channel interface skips stereo.
            formats = [(rate,n) for rate in (rate0,RATE,48000,44100) for n in (2,1)]
            for rate,ch in dict.fromkeys(formats):
                if ch>int(info['maxInputChannels']):continue
                if not 8000<=rate<=192000:continue
                pump=InputPump(segmenter,rate,ch,on_error,on_gap)
                def callback(data,n,when,status,p=pump):
                    ok=p.submit(data,n,status)
                    return None,pyaudio.paContinue if ok else pyaudio.paComplete
                try:
                    stream=self.pa.open(format=pyaudio.paInt16,channels=ch,rate=rate,input=True,input_device_index=idx,
                        frames_per_buffer=round(rate*.02),stream_callback=callback,start=False)
                except (ValueError,OSError) as e:
                    last=e
                    continue
                self.pump=pump
                self.stream=stream
                pump.start()
                stream.start_stream()
                return
            raise RuntimeError('无法打开音频输入设备。'+str(last))
        except BaseException:
            self.close()
            raise
    @property
    def interrupted(self):
        return self.pump is None or self.pump.closed.is_set() or self.pump.gap.is_set() or self.pump.muted
    def close(self):
        if self.pump:self.pump.closed.set()
        try:
            if self.stream and self.stream.is_active():self.stream.stop_stream()
        finally:
            try:
                if self.stream:self.stream.close()
            finally:
                if self.pump:self.pump.close()
                self.pa.terminate()
