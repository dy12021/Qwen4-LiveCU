"""Record only our private test targets. No desktop captures, speakers or microphone."""
from isolated import require_private
require_private()
import app
from live_run import *
class Example:
    def __init__(self,key):
        directory=ROOT/'samples'
        file=key+'.wav'
        entries=json.loads((directory/'samples.json').read_text('utf8'))
        self.note=dict(text=next(t for t,r in entries.items() if r['wav']==file),
                       wave=file,source='Windows WinRT, local generation')
        self.x=read(directory/file)
    def get(self,*args):
        return self.x,self.note
from livecu.pcm import write
import queue, sys, hashlib
base=ROOT/'film'/'takes'/sys.argv[1]
base.mkdir(parents=True,exist_ok=False)
class Take:
    def __init__(self,key,source):
        self.d=base/key
        self.d.mkdir()
        self.source=source
        self.frames=[];self.audio=[];self.waves=[]
        self.q=queue.Queue(32)
        self.errors=[]
        self.worker=threading.Thread(target=self.store,daemon=True)
        self.worker.start()
        self.start=clock();self.last=0
        self.capture()
    def store(self):
        try:
            last=[]
            while True:
                item=self.q.get()
                if item is None:break
                t,imgs=item;files=[]
                for j,a in enumerate(imgs):
                    if j<len(last) and np.array_equal(last[j],a):
                        files.append(self.frames[-1][1][j]);continue
                    name=f'{j}_{len(self.frames):04d}.png'
                    if not cv2.imwrite(str(self.d/name),a,[cv2.IMWRITE_PNG_COMPRESSION,1]):raise IOError(name)
                    files.append(name)
                self.frames.append((t-self.start,files));last=imgs
        except Exception as e:self.errors.append(str(e))
    def capture(self):
        now=clock()
        if now-self.last<.032:return
        self.last=now
        imgs=self.source()
        self.q.put((clock(),imgs),timeout=2)
    def sound(self,x,t,note):
        lo,hi=extent(x)
        self.audio.append(dict(at=t-self.start,duration=len(x)/RATE,start=t-self.start+lo/RATE,end=t-self.start+hi/RATE,note=note))
        self.waves.append((t-self.start,x))
    def finish(self,trace,checks):
        dur=clock()-self.start
        self.q.put(None);self.worker.join(15)
        assert not self.errors and not self.worker.is_alive(),self.errors
        wav=np.zeros(round(dur*RATE),'f4')
        for at,x in self.waves:
            i=round(at*RATE);wav[i:i+len(x)]=x
        write(self.d/'input.wav',wav)
        events=[dict(row,at=row['time']-self.start) for row in trace if row['time']>=self.start]
        delta=np.diff([x[0] for x in self.frames])
        info=dict(duration=dur,t0=self.start,frames=self.frames,audio=self.audio,events=events,checks=checks,
                  timing_ms=np.percentile(delta*1000,[50,95,100]).round(2).tolist())
        (self.d/'manifest.json').write_text(json.dumps(info,ensure_ascii=False,indent=1),'utf8')
        print(self.d.name,round(dur,2),len(self.frames),'frame ms',info['timing_ms'],'checks',checks,flush=True)
def run():
    if 'direct' not in app.INSTALLED:
        raise RuntimeError('The demo needs direct mode. Run python scripts/fetch.py --mode direct --tower.')
    r=app.tk.Tk();a=app.App(r);current=None
    def spin(test,limit=6):
        end=clock()+limit
        while clock()<end:
            r.update()
            if current:current.capture()
            if test():return
            time.sleep(.003)
        raise TimeoutError(a.live_status.cget('text'))
    def pause(n):
        end=clock()+n;spin(lambda:clock()>=end,n+3)
    def begin(key,fn):
        nonlocal current
        current=Take(key,fn)
    def done(tr,checks):
        nonlocal current
        take=current;current=None
        take.finish(tr,checks)
    try:
        a.demo.invoke();print('starting engine',flush=True)
        spin(lambda:not a.loading,240);spin(lambda:a.s and a.s.video.frame is not None,10)
        print('ready',flush=True)
        w=Window(root(r.winfo_id()),os.getpid())
        def screen():return [w.capture('blt').bgr]
        def watch(s):
            fn=s.replay
            def tapped(x,interrupted=None):
                if current:current.sound(x,clock(),label)
                return fn(x,interrupted)
            s.replay=tapped
        watch(a.s)
        def say(text):
            nonlocal label
            spin(lambda:a.playing is None);label=text;a.sample(text)
        label='warm'
        a.sample('计数');spin(lambda:a.preview is not None,12);spin(lambda:a.playing is None)
        a.clear();pause(.45)
        if '--npp' not in sys.argv:
            begin('context',screen);pause(1.15)
            say('查找下一个');spin(lambda:a.preview is not None,8);pause(1.10)
            assert not a.practice.actions
            a.entry.focus_force();r.update();a.entry.event_generate('<Control-Return>')
            spin(lambda:len(a.practice.actions)>0);pause(.90)
            a.checkbtn.invoke();assert a.auto.get();pause(.6)
            selections=[a.practice.selected]
            for t in ['再点一次','替换','计数','全部替换','重置']:
                n=len(a.practice.actions);say(t)
                spin(lambda:len(a.practice.actions)>n,7)
                selections.append(a.practice.selected)
                pause(1.28 if t in ['全部替换','重置'] else .88)
            done(a.s.timeline,dict(actions=a.practice.actions.copy(),selections=selections,restored=gui.GetWindowText(a.practice.doc)==a.practice.original,mic=bool(a.mic)))
            assert a.practice.actions==[1,1,2,4,3,5]
            a.clear();pause(.36)
            if not a.auto.get():a.checkbtn.invoke()
            n=len(a.practice.actions);spin(lambda:a.playing is None)
            u=Example('stop');label=u.note['text'];write(base/'retraction.wav',u.x)
            begin('stop',screen);pause(1.1)
            assert a.auto.get()
            a.audiofile(base/'retraction.wav')
            spin(lambda:a.playing is None,8);pause(1.9)
            ev=[x['event'] for x in a.s.timeline if x['time']>=current.start]
            done(a.s.timeline,dict(auto=a.auto.get(),clicks=len(a.practice.actions)-n,tentative='tentative' in ev,declined='declined' in ev,
                 unchanged=gui.GetWindowText(a.practice.doc)==a.practice.original and a.practice.selected is None,status=a.live_status.cget('text')))
            assert len(a.practice.actions)==n
        a.disconnect();pause(.35)
        if '--practice' in sys.argv:return
        with Editor() as ed:
            send(ed.sci,2630,0,0)  # Scintilla GDI renderer on the headless desktop
            send(ed.sci,2373,5,0)  # zoom only the observed scratch document
            gui.RedrawWindow(ed.sci,None,None,con.RDW_INVALIDATE|con.RDW_UPDATENOW|con.RDW_ALLCHILDREN)
            doc=Window(ed.sci,ed.p.pid)
            for key,kind,goal,group,j in [('tabs','find','Replace All','basic',2),('correction','find','Count','correction',0),('retract','replace','Replace All','basic',0)]:
                with Panel(ed,kind,j) as b:
                    trace=[]
                    def pair():
                        return [b.w.capture('blt').bgr,doc.capture('blt').bgr[:180,:800].copy()]
                    with Controller(a.q,a.vision,a.front,b.w,notify=trace.append,autocheck=isolated_only) as s:
                        s.video.latest(5);pause(.35)
                        c=Example(key)
                        x,note=c.get(goal,'direct',j,'zh',group,None,'test')
                        label=note['text'];watch(s)
                        begin(key,pair);pause(1.08)
                        ret=[]
                        def submit():
                            try:ret.append(record_voice(s,b,c,trace,goal,j,group=group,series=key,alter=change_tab if key=='tabs' else None))
                            except Exception as e:import traceback;traceback.print_exc();ret.append(e)
                        th=threading.Thread(target=submit);th.start()
                        spin(lambda:not th.is_alive(),12);pause(1.96)
                        if isinstance(ret[0],Exception):raise ret[0]
                        result=ret[0];checks={k:result.get(k) for k in ('correct','hit','outcome','clicks','reason','time_from_last_sound_ms','goal','preview','answer')}
                        if key=='tabs':
                            checks.update(has_joint=any(x['event']=='prediction' and x['final'] and x['trace']['joint_tokens']>0 for x in trace),tab_switch=b.changed-current.start)
                        if key=='retract':
                            checks.update(correct=ed.length()==121 and not result['clicks'] and any(x['event']=='declined' for x in trace),held=any(x['event']=='tentative' for x in trace),length=ed.length())
                        done(trace,checks)
    finally:a.quit()
if __name__=='__main__':run()
