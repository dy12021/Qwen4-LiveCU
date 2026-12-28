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
    d=cv2.absdiff(a.bgr,b.bgr)
    return cv2.countNonZero(cv2.threshold(cv2.cvtColor(d,cv2.COLOR_BGR2GRAY),36,255,cv2.THRESH_BINARY)[1])/float(d.shape[0]*d.shape[1])
def unchanged(a,b,point):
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
                if not useful(f):raise RuntimeError('Blank capture. Select a visible native window.')
                with self.cv:
                    self.frame=f;self.stats.captures+=reads
                    if self.baseline is None or changes(self.baseline,f)>.00055:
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
        with self.cv:
            self.cv.wait_for(lambda:self.closed.is_set() or
                (self.current is not None and self.current.serial>after and self.current.serial==self.serial),timeout)
            if self.error:raise RuntimeError('Capture stopped: '+str(self.error))
            if self.closed.is_set():raise InterruptedError('Stream closed')
            if self.current is None or self.current.serial<=after or self.current.serial!=self.serial:raise TimeoutError('No stable view')
            return self.current
    def close(self):
        self.closed.set()
        with self.cv:self.cv.notify_all()
        for th in self.workers:
            if th.ident and th is not threading.current_thread():th.join(timeout=1.5)
    def __enter__(self):return self.start()
    def __exit__(self,*_):self.close()
