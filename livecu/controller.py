"""One scoped live session. Audio onset, camera, feature encoders and GPU decode run independently.
No mouse operation can be issued by a provisional acoustic prefix.
"""
from .speech import AsyncSpeech,Signal,Prefix,classify_text,VOICE_TAIL_MS
from .policy import Policy
from .video import VideoStream,clock
from .pcm import pace,FRAME
from dataclasses import replace
import numpy as np
import threading,queue,time

def same_instruction(a,b):
    """Both the prompt and the local verification rules must still match."""
    return (a.part is not None and a.mode==b.mode and a.decision==b.decision
            and a.preview==b.preview and a.part==b.part and a.support==b.support
            and all(a.detail.get(k)==b.detail.get(k)
                    for k in ('path','correction','ambiguous_label','homophone')))

class Controller:
    def __init__(self,q,v,front,w,mode='direct',notify=None,autocheck=None,method='print',fps=15,tail_ms=VOICE_TAIL_MS,policy=None,joint=True):
        self.policy=policy or Policy(q)
        self.notify=notify or (lambda record:None)
        self.desktop=bool(getattr(w,'desktop',False))
        self.autocheck=None if self.desktop else autocheck
        if self.desktop:
            method='desktop'
            fps=min(fps,10)
        self.method=method
        self.w=w
        self.jobs=threading.Condition()
        self.pending=self.proposed=self.last_partial=None
        self.primed=None
        self.primed_ms=0
        self.closed=False
        self.closing=False
        self.timeline=[]
        self.video=VideoStream(w,v,method=method,fps=fps,on_error=self._failed,joint=joint)
        self.audio=AsyncSpeech(front,mode,self._onset,self._signal,self._failed,tail_ms=tail_ms,on_activity=self._activity,on_resume=lambda t:self._onset(t,True))
        self.worker=threading.Thread(target=self._work,daemon=True,name='Qwen4-actions')
        self.worker.start()
        self.video.start()
    def _event(self,name,**values):
        r=dict(event=name,time=clock(),**values)
        self.timeline.append(r)
        if len(self.timeline)>256:self.timeline=self.timeline[-200:]
        self.notify(r)
    def _failed(self,e):
        if self.closed:return
        if not self.policy.gate.used:self.stop('stream error')
        self._event('fault',message=str(e))
    def _reset_jobs(self,tag):
        # Engine interruption can overlap the next onset. Never erase a newer turn.
        if tag is None:return None
        gate=self.policy.gate
        with self.jobs,gate.lock:
            if gate.rev!=tag:return None
            self.pending=self.proposed=self.last_partial=None
            return gate.last_interrupt
    def _activity(self,t):
        if self.closed:return
        gate=self.policy.gate
        tag=gate.cancel('weak audio activity',expected=gate.rev)
        intr=self._reset_jobs(tag)
        if intr is not None:self._event('veto',frame_end=t,tag=tag,interrupt=intr)
    def _onset(self,t,resumed=False):
        # A later utterance can invalidate a GPU pass even before its first acoustic prefix.
        tag=self.policy.gate.new('speech resumed' if resumed else 'speech')
        intr=self._reset_jobs(tag)
        if intr is not None:self._event('onset',tag=tag,frame_end=t,resumed=resumed,interrupt=intr)
        return tag
    def _signal(self,p,s,ready):
        if self.closed or not self.policy.gate.valid(p.tag):return
        self._event('speech',tag=p.tag,final=p.final,stable=p.stable,onset=p.onset,last_voice=p.latest,endpoint=p.ready,
                    pcm_ms=p.ms,mode=s.mode,decision=s.decision,diagnostic=s.preview,features=s.detail,key=s.part.key if s.part else '')
        if p.final and not s.executable:
            tag=self.policy.gate.cancel(s.decision,expected=p.tag)
            if self._reset_jobs(tag) is not None:
                self._event('declined',tag=p.tag,reason=s.decision,diagnostic=s.preview)
            return
        # Read the screen first. During longer speech also run bounded early
        # audio passes. None returns a coordinate or creates a permit.
        if s.mode=='smart' and not p.final:
            if not p.stable:
                with self.jobs:
                    if (not self.closed and self.pending is None and s.preview
                            and s.decision!='stop' and self.policy.gate.valid(p.tag)):
                        if self.primed!=p.tag:
                            self.primed=p.tag
                            self.primed_ms=0
                            self.pending=('prime',p,None);self.jobs.notify()
                        elif (s.part and s.decision in ('target','other','incomplete')
                              and p.ms>=850 and p.ms-self.primed_ms>=450):
                            self.primed_ms=p.ms
                            self.pending=('prime',p,s);self.jobs.notify()
                return
            if not s.executable:return
        if not p.final and (s.part is None or s.decision in ('stop','other') or p.ms<340):return
        with self.jobs:
            if self.closed or not self.policy.gate.valid(p.tag):return
            self.pending=('decide',p,s);self.jobs.notify()
    def text(self,message):
        if not message.strip() or len(message)>300:raise ValueError('Expected an instruction of at most 300 characters')
        t=clock();tag=self._onset(t)
        d=classify_text(message)
        s=Signal(None,'text',message,d)
        if d!='target':
            if self.stop('text filter',expected=tag):self._event('declined',tag=tag,reason=d)
            return
        p=Prefix(tag,t,t,t,np.empty(0,'f4'),True)
        with self.jobs:
            if self.closed or not self.policy.gate.valid(tag):return
            self.pending=('decide',p,s);self.jobs.notify()
        return tag
    def _issue(self,c,manual=False):
        if self.closed or not self.policy.gate.valid(c.tag):return
        if self.video.error:raise RuntimeError(str(self.video.error))
        guard=None if manual else self.autocheck
        if not manual and guard is None:raise RuntimeError('Explicit confirmation is required')
        try:
            ev=self.policy.execute(c,self.w,self.method,guard,ttl=12. if manual else 1.,manual=manual)
        except Exception as e:
            self.policy.gate.take(c.tag)
            if self.desktop:self.video.refresh()
            self._event('blocked',tag=c.tag,message=str(e),manual=manual)
            return
        if self.desktop:self.video.refresh()
        self._event('clicked',tag=c.tag,mouse=ev,manual=manual,turn=self.policy.done,point=c.point,source_at=c.observation.frame.end)
    def _bind_preview(self,c):
        """A moving target invalidates one instruction. A changed desktop invalidates the session."""
        from .desktop import DesktopChanged
        try:
            self.w.make_room(c.observation.frame,c.point,
                lambda xy:self._event('uncover',tag=c.tag,screen=xy),
                lambda:not self.closed and self.policy.gate.valid(c.tag))
            c.target=self.w.bind(c.observation.frame,c.point)
            return True
        except DesktopChanged as exc:
            if not self.policy.gate.valid(c.tag):return False
            self.w.check()  # Surface a desktop switch or a changed monitor layout.
            if self.policy.gate.take(c.tag):
                self.video.refresh()
                self._event('blocked',tag=c.tag,message=str(exc),manual=False)
            return False
    def _need_detail(self,c):
        if self.closed:return False
        if not c.partial:return True
        # A queued final with different features or a newer encoded scene must
        # perform a fresh decision. Don't spend a second GPU pass on a stale prefix.
        with self.jobs:pending=self.pending
        if pending is None:return True
        task,p,s=pending
        if task!='decide' or p.tag!=c.tag or not p.final:return False
        current=self.video.current
        return (current is not None and current.serial==c.observation.serial
                and same_instruction(c.signal,s))
    def _work(self):
        while True:
            with self.jobs:
                self.jobs.wait_for(lambda:self.closed or self.pending is not None)
                if self.closed:return
                task,p,s=self.pending;self.pending=None
            try:
                if task=='confirm':
                    self._issue(p,True)
                    continue
                if not self.policy.gate.valid(p.tag):continue
                obs=self.video.latest(timeout=1.3)
                if not self.policy.gate.valid(p.tag):continue
                if task=='prime':
                    result=self.policy.prime(p.tag,obs,s)
                    if result:
                        if self.desktop and s is None:
                            from .focus import prepare_regions
                            def quiet():
                                return (not self.closed and self.pending is None
                                        and self.policy.gate.valid(p.tag) and self.video.serial==obs.serial)
                            result['crops']=prepare_regions(self.video.v,obs,quiet)
                        self._event('prefill',tag=p.tag,serial=obs.serial,**result)
                    continue
                early=self.last_partial
                same=(p.final and early is not None and early.tag==p.tag and
                      early.observation.serial==obs.serial and same_instruction(early.signal,s)
                      and early.history_version==self.policy.version)
                if same:
                    # This reuses exact feature bytes and visual version only. Reauthorization comes from the final event.
                    c=replace(early,partial=False,signal=s,ready=clock())
                else:
                    self._event('infer',tag=p.tag,final=p.final,serial=obs.serial,stable=p.stable)
                    c=self.policy.predict(p.tag,obs,s,partial=not p.final,spoken_at=p.latest)
                if not self.policy.gate.valid(c.tag):continue
                if (self.desktop and 'focus' not in c.answer and
                        (p.final or (p.stable and s.executable))):
                    # Start the second look during the end-of-speech wait. The early
                    # candidate remains partial; reuse requires exact features & scene.
                    from .focus import verify_region
                    c=verify_region(self.policy,self.video.v,c,lambda:self._need_detail(c))
                    if not self.policy.gate.valid(c.tag):continue
                trace=c.trace()
                self._event('prediction',tag=p.tag,final=p.final,stable=p.stable,serial=obs.serial,
                            reused_partial=bool(same),trace=trace,signal=s.preview,frame_at=obs.frame.end)
                if not p.final:
                    self.last_partial=c
                    if p.stable and s.executable and c.point is not None and self.policy.gate.valid(c.tag):
                        self._event('tentative',tag=c.tag,point=c.point,diagnostic=s.preview,serial=obs.serial)
                    continue
                self.last_partial=None
                if c.point is None:
                    self.policy.gate.take(c.tag)
                    self._event('declined',tag=c.tag,reason='no target')
                elif self.autocheck is not None and not self.desktop and c.signal.mode not in ('varied','smart','free'):self._issue(c)
                else:
                    if self.desktop:
                        from .focus import matches_repeat
                        if not self._bind_preview(c):continue
                        if not matches_repeat(self.policy,c):
                            self.policy.gate.take(c.tag)
                            self._event('declined',tag=c.tag,reason='different repeat')
                            continue
                    with self.jobs:
                        if not self.policy.gate.valid(c.tag):continue
                        self.proposed=c
                    self._event('preview',tag=c.tag,point=c.point,diagnostic=s.preview,
                                screen=c.target.xy if self.desktop else None)
            except InterruptedError as e:
                self._event('interrupted',tag=p.tag,message=str(e))
            except Exception as e:
                if self.policy.gate.valid(p.tag):self._failed(e)
    def approve(self,tag):
        with self.jobs:
            c=self.proposed
            if c is None or c.tag!=tag or not self.policy.gate.valid(tag):raise RuntimeError('Preview expired')
            self.proposed=None
            self.pending=('confirm',c,None);self.jobs.notify()
    def stop(self,reason='manual',*,expected=None):
        intr=self._reset_jobs(self.policy.gate.cancel(reason,expected=expected))
        if intr is None:return False
        self._event('stop',reason=reason,interrupt=intr)
        return True
    def replay(self,x,interrupted=None):
        """Sends equal-size samples using the same onset detector as the microphone. No playback."""
        segmenter=self.audio.segmenter
        stream=np.concatenate((x,np.zeros((segmenter.tail+1)*FRAME,'f4')))
        for i,(t,a) in enumerate(pace(stream),1):
            if self.closed or self.audio.segmenter is not segmenter or (interrupted is not None and interrupted.is_set()):return
            segmenter.push(a,t)
            if self.closed or (interrupted is not None and interrupted.is_set()):
                self.policy.gate.cancel('replay stopped');return
            if segmenter.tag is None and self.audio.mode=='smart' and i*FRAME>=len(x)+6*FRAME:return
    def close(self):
        if self.closed:return
        self.closed=True
        self.stop('session closed')
        with self.jobs:self.jobs.notify_all()
        self.audio.close()
        self.video.close()
        if self.worker is not threading.current_thread():self.worker.join(5)
        self.timeline.clear()
    def __enter__(self):return self
    def __exit__(self,*a):self.close()
