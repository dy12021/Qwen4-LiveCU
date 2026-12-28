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
class Controller:
    def __init__(self,q,v,front,w,mode='direct',notify=None,autocheck=None,method='print',fps=15,tail_ms=VOICE_TAIL_MS,policy=None,joint=True):
        self.policy=policy or Policy(q)
        self.notify=notify or (lambda record:None)
        self.autocheck=autocheck
        self.method=method
        self.w=w
        self.jobs=threading.Condition()
        self.pending=self.proposed=self.last_partial=None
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
    def _activity(self,t):
        if self.closed or self.policy.gate.used:return
        self.policy.gate.cancel('weak audio activity')
        with self.jobs:self.pending=self.proposed=self.last_partial=None
        self._event('veto',frame_end=t,tag=self.policy.gate.rev,interrupt=self.policy.gate.last_interrupt)
    def _onset(self,t,resumed=False):
        # A later utterance can invalidate a GPU pass even before its first acoustic prefix.
        tag=self.policy.gate.new('speech resumed' if resumed else 'speech')
        intr=self.policy.gate.last_interrupt
        with self.jobs:
            self.pending=self.proposed=self.last_partial=None
        self._event('onset',tag=tag,frame_end=t,resumed=resumed,interrupt=intr)
        return tag
    def _signal(self,p,s,ready):
        if self.closed or not self.policy.gate.valid(p.tag):return
        self._event('speech',tag=p.tag,final=p.final,stable=p.stable,onset=p.onset,last_voice=p.latest,endpoint=p.ready,
                    pcm_ms=p.ms,mode=s.mode,decision=s.decision,diagnostic=s.preview,features=s.detail,key=s.part.key if s.part else '')
        if p.final and not s.executable:
            self.policy.gate.cancel(s.decision)
            with self.jobs:self.proposed=self.pending=self.last_partial=None
            self._event('declined',tag=p.tag,reason=s.decision,diagnostic=s.preview)
            return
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
            self.stop('text filter')
            self._event('declined',tag=tag,reason=d);return
        p=Prefix(tag,t,t,t,np.empty(0,'f4'),True)
        with self.jobs:self.pending=('decide',p,s);self.jobs.notify()
        return tag
    def _issue(self,c,manual=False):
        if self.closed or not self.policy.gate.valid(c.tag):return
        if self.video.error:raise RuntimeError(str(self.video.error))
        guard=None if manual else self.autocheck
        if not manual and guard is None:raise RuntimeError('Explicit confirmation is required')
        try:
            ev=self.policy.execute(c,self.w,self.method,guard,ttl=12. if manual else 1.)
        except Exception as e:
            self.policy.gate.take(c.tag)
            self._event('blocked',tag=c.tag,message=str(e),manual=manual)
            return
        self._event('clicked',tag=c.tag,mouse=ev,manual=manual,turn=self.policy.done,point=c.point,source_at=c.observation.frame.end)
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
                early=self.last_partial
                same=(p.final and early is not None and early.tag==p.tag and
                      early.observation.serial==obs.serial and early.signal.mode==s.mode and
                      s.part is not None and s.part==early.signal.part and early.history_version==self.policy.version)
                if same:
                    # This reuses exact feature bytes and visual version only. Reauthorization comes from the final event.
                    c=replace(early,partial=False,signal=s,ready=clock())
                else:
                    self._event('infer',tag=p.tag,final=p.final,serial=obs.serial,stable=p.stable)
                    c=self.policy.predict(p.tag,obs,s,partial=not p.final,spoken_at=p.latest)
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
                elif self.autocheck is not None and c.signal.mode!='varied':self._issue(c)
                else:
                    with self.jobs:
                        if not self.policy.gate.valid(c.tag):continue
                        self.proposed=c
                    self._event('preview',tag=c.tag,point=c.point,diagnostic=s.preview)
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
    def stop(self,reason='manual'):
        self.policy.gate.cancel(reason)
        with self.jobs:self.proposed=self.pending=self.last_partial=None
        self._event('stop',reason=reason,interrupt=self.policy.gate.last_interrupt)
    def replay(self,x,interrupted=None):
        """Sends equal-size samples using the same onset detector as the microphone. No playback."""
        stream=np.concatenate((x,np.zeros((self.audio.segmenter.tail+1)*FRAME,'f4')))
        for t,a in pace(stream):
            if self.closed or (interrupted is not None and interrupted.is_set()):return
            self.audio.segmenter.push(a,t)
            if self.closed or (interrupted is not None and interrupted.is_set()):
                self.policy.gate.cancel('replay stopped');return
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
