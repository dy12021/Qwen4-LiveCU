"""Latest-only visual encoder and small, time-stamped joint-frame ring.
Window acquisition continues during decode. Identical pixels share an encoded observation.
"""
from .window import *
from .engine import Part
from collections import deque
from dataclasses import dataclass,field
def resized(bgr,edge):
    height,width=bgr.shape[:2]
    scale=min(1.,edge/max(width,height))
    if scale==1.:return bgr
    return cv2.resize(bgr,(max(1,round(width*scale)),max(1,round(height*scale))),interpolation=cv2.INTER_AREA)
def changes(a,b):
    if a.rect!=b.rect or a.hwnd!=b.hwnd or a.pid!=b.pid:return 1.
    if a.scene is not None:
        if a.scene!=b.scene:return 1.
        # Notice edits in a small toolbar even when it's part of a large desktop.
        # Subsample only the change detector. Grounding and approval use real pixels.
        step=2 if a.rect[2]*a.rect[3]>3_000_000 else 1
        if step==2 and not (a.rect[2]%2 or a.rect[3]%2):
            # The same even-indexed pixels as [::2,::2] without two slow
            # strided numpy conversions on every capture.
            size=(a.rect[2]//2,a.rect[3]//2)
            diff=cv2.absdiff(cv2.resize(a.bgr,size,interpolation=cv2.INTER_NEAREST),
                             cv2.resize(b.bgr,size,interpolation=cv2.INTER_NEAREST))
        else:diff=cv2.absdiff(a.bgr[::step,::step],b.bgr[::step,::step])
        gray=cv2.cvtColor(diff,cv2.COLOR_BGR2GRAY)
        changed=cv2.countNonZero(cv2.threshold(gray,36,255,cv2.THRESH_BINARY)[1])
        return changed*step*step/float(min(750_000,a.rect[2]*a.rect[3]))
    d=cv2.absdiff(a.bgr,b.bgr)
    return cv2.countNonZero(cv2.threshold(cv2.cvtColor(d,cv2.COLOR_BGR2GRAY),36,255,cv2.THRESH_BINARY)[1])/float(d.shape[0]*d.shape[1])
def unchanged(a,b,point):
    if a.scene is not None or b.scene is not None:
        from .desktop import same_pixels
        return same_pixels(a,b,point)
    if a.rect!=b.rect or a.hwnd!=b.hwnd or a.pid!=b.pid:return False
    x,y=point
    if not (0<=x<a.bgr.shape[1] and 0<=y<a.bgr.shape[0]):return False
    x0=max(0,x-42);y0=max(0,y-18)
    d=cv2.absdiff(a.bgr,b.bgr)
    gray=cv2.cvtColor(d,cv2.COLOR_BGR2GRAY)
    local=gray[y0:y+19,x0:x+43]
    return int((gray>40).sum())<=max(12,int(gray.size*.002)) and int((local>40).sum())<=max(4,int(local.size*.006))
def settled(w,method='print',max_reads=6):
    # The first PW_CLIENTONLY frame of a newly-created window can lack one or more controls.
    # Require two comparable renders. If it never settles, do not permit a speculative press.
    f=w.capture(method)
    for i in range(1,max_reads):
        g=w.capture(method)
        if useful(f) and useful(g) and changes(f,g)<=.0004:return g,i+1
        f=g
    raise RuntimeError('Window still painting')
def useful(f):
    p=f.bgr[::max(1,f.bgr.shape[0]//240),::max(1,f.bgr.shape[1]//320)]
    return float(p.std())>2 and np.ptp(p)>25
@dataclass(frozen=True)
class Observation:
    frame:Frame
    anchor:Part
    visual_ms:float
    ready:float
    serial:int=1
    temporal:object=None
    joint_ms:float=0.
    old_t:float=0.
    # Only the session's decision worker fills this small cache. A new observation
    # owns a fresh cache, even if its monitor/window arrangement is unchanged.
    details:dict=field(default_factory=dict,compare=False,repr=False)
@dataclass
class Stats:
    captures:int=0
    encoded:int=0
    joint:int=0
    coalesced:int=0
    duplicate:int=0
    failures:int=0
def observe(vision,f,prev=None,serial=1):
    if not useful(f):raise RuntimeError('Blank or unreadable window')
    img,ms=vision.encode(resized(f.bgr,1280))
    joint=None;cost=0.;old=0.
    if prev and prev.hwnd==f.hwnd and prev.rect[2:]==f.rect[2:]:
        joint,cost=vision.encode(resized(f.bgr,320),resized(prev.bgr,320))
        old=prev.end
    return Observation(f,img,ms,clock(),serial,joint,cost,old)
class VideoStream:
    def __init__(self,w,vision,fps=15,method='print',on_error=None,joint=True):
        self.w=w;self.v=vision;self.method=method;self.cb=on_error
        self.interval=1./fps;self.joint=joint
        self.cv=threading.Condition()
        self.pending=self.frame=self.current=None;self.history=deque(maxlen=4)
        self.closed=threading.Event()
        self.stats=Stats();self.error=None
        self.serial=0;self.baseline=None
        self.fresh_after=0.
        self.workers=[threading.Thread(target=self._read,daemon=True,name='window-pixels'),threading.Thread(target=self._encode,daemon=True,name='vision-on-change')]
    def start(self):
        for th in self.workers:th.start()
        return self
    def _fail(self,e):
        with self.cv:
            if self.closed.is_set():return
            self.error=e;self.closed.set()
            self.stats.failures+=1;self.cv.notify_all()
        if self.cb:self.cb(e)
    def refresh(self):
        # A small pressed/focus indicator can change fewer pixels than the
        # full-frame change detector notices. Never reuse a pre-click image on
        # the next instruction. No action or approval is carried across this.
        with self.cv:
            self.fresh_after=clock()
            self.cv.notify_all()
    def _read(self):
        try:
            while not self.closed.is_set():
                t=clock()
                f=self.w.capture(self.method)
                reads=1
                if self.method=='print' and (self.baseline is None or changes(self.baseline,f)>.00055):
                    # Verify changes once. Incomplete repaints should not pollute a video sequence.
                    g=self.w.capture(self.method)
                    reads+=1
                    if changes(f,g)>.00055 and (self.baseline is None or changes(self.baseline,g)>.00055):
                        g=self.w.capture(self.method)
                        reads+=1
                    f=g
                readable=useful(f)
                if not readable and f.scene is None:raise RuntimeError('Blank capture. Select a visible native window.')
                with self.cv:
                    self.frame=f;self.stats.captures+=reads
                    if f.scene is not None and not readable:
                        # A solid wallpaper is a valid desktop, but not a target.
                        self.current=self.baseline=self.pending=None
                        self.serial+=1
                    elif (self.baseline is None or self.baseline.start < self.fresh_after <= f.start
                          or changes(self.baseline,f)>.00055):
                        self.serial+=1
                        self.baseline=f
                        if self.pending is not None:self.stats.coalesced+=1
                        self.pending=(f,self.serial)
                    else:self.stats.duplicate+=1
                    self.cv.notify_all()
                self.closed.wait(max(.002,self.interval-(clock()-t)))
        except Exception as e:self._fail(e)
    def _encode(self):
        try:
            prev=None
            while not self.closed.is_set():
                with self.cv:
                    self.cv.wait_for(lambda:self.closed.is_set() or self.pending is not None)
                    if self.closed.is_set():return
                    f,i=self.pending;self.pending=None
                o=observe(self.v,f,prev if self.joint else None,i)
                prev=f
                with self.cv:
                    self.stats.encoded+=1;self.stats.joint+=int(o.temporal is not None)
                    self.current=o;self.history.append(o);self.cv.notify_all()
        except Exception as e:self._fail(e)
    def latest(self,timeout=2.,after=0):
        def ready():
            o=self.current
            if o is None or o.serial<=after or o.frame.start<self.fresh_after:return False
            if o.serial==self.serial:return True
            # On a busy desktop another window may be playing video. Do not starve
            # an instruction waiting for the entire desktop to go still.
            return (o.frame.scene is not None and self.baseline is not None and
                    clock()-o.frame.end<.8 and o.frame.scene==self.baseline.scene)
        with self.cv:
            self.cv.wait_for(lambda:self.closed.is_set() or ready(),timeout)
            if self.error:raise RuntimeError('Capture stopped: '+str(self.error))
            if self.closed.is_set():raise InterruptedError('Stream closed')
            if not ready():raise TimeoutError('No stable view')
            return self.current
    def close(self):
        self.closed.set()
        with self.cv:self.cv.notify_all()
        for th in self.workers:
            if th.ident and th is not threading.current_thread():th.join(timeout=1.5)
    def __enter__(self):return self.start()
    def __exit__(self,*_):self.close()
