"""Disposable, real Win32 targets. Privileged fixture data is only used to set up and score.
Never run on the user's interactive desktop. No app localization, score or button rect in a prompt.
"""
from editor import *
import uuid,json,zipfile,random
from livecu.pcm import read,trim
from livecu.video import useful
from scripts.human import pcm as read_human
from livecu.speech import Segmenter
def inv(f):return round(f*1000,3)
def first_seen(w):
    # Read the window's own backing DC independently of the model's PW_CLIENTONLY capture.
    start=clock()
    deadline=start+1.
    while clock()<deadline:
        gui.PumpWaitingMessages()
        method='blt' if clock()-start<.016 else 'print'
        f=w.capture(method)
        if useful(f):
            f.observer=method
            return f
        time.sleep(.001)
    raise RuntimeError('No visible rendered content on the private desktop')
def hit(rect,pt):
    return bool(pt is not None and rect[0]<=pt[0]<rect[2] and rect[1]<=pt[1]<rect[3])
def payload(o,name):
    path=ROOT/'results'/name
    cv2.imwrite(str(path),o)
    return path.name
class Message:
    def __init__(self,kind='question',variant=0):
        require_private()
        self.kind=kind;self.variant=variant;self.answer=None
        self.text=['Keep the temporary changes?', 'Use the new test layout?', 'Open the scratch document in a new view?', 'Remember this choice for the current experiment?', 'Reopen this temporary document?', 'Try another preview?', 'Display highlighted results in the editor?', 'Keep the temporary filter for this view?'][variant%8]
        self.choices={'question':({'Yes':6,'No':7,'Cancel':2},0x23),'confirm':({'OK':1,'Cancel':2},0x41),'error':({'Retry':4,'Cancel':2},0x15),'notice':({'Abort':3,'Retry':4,'Ignore':5},0x32)}[kind]
        self.title='LiveCU '+uuid.uuid4().hex[:9]
    def __enter__(self):
        def show():
            k=ct.windll.user32.MessageBoxW(0,self.text,self.title,self.choices[1])
            self.answer=(k,clock())
        self.worker=threading.Thread(target=show,daemon=True)
        self.trigger=clock();self.worker.start()
        def locate():
            h=gui.FindWindow('#32770',self.title)
            if h and gui.IsWindowVisible(h) and pid(h)==os.getpid():return h
        h=until(locate,step=.001)
        self.w=Window(h,os.getpid())
        self.visible=first_seen(self.w)
        return self
    def score_setup(self,label):
        self.id=self.choices[0][label]
        self.goal=gui.GetDlgItem(self.w.hwnd,self.id)
        self.rect=box(self.w.hwnd,self.goal)
    def score(self):
        self.worker.join(.28)
        return dict(effect=bool(self.answer and self.answer[0]==self.id),result=self.answer[0] if self.answer else None,expected=self.id,ack=self.answer[1] if self.answer else None)
    def __exit__(self,*_):
        if self.worker.is_alive() and gui.IsWindow(self.w.hwnd) and pid(self.w.hwnd)==os.getpid():
            gui.PostMessage(self.w.hwnd,con.WM_COMMAND,next(iter(self.choices[0].values())),0)
        self.worker.join(.3)
class Panel:
    def __init__(self,e,kind='replace',seed=0,select=False):
        require_private()
        self.e=e;self.kind=kind;self.seed=seed;self.select=select
        self.choices={'Find Next':1,'Next':1,'Replace':1608,'Replace All':1609,'Close':2,'Count':1614}
    def __enter__(self):
        e=self.e
        # Reset only this editor's scratch buffer via its Undo command.
        for _ in range(12):
            if e.length()==121:break
            if not send(e.sci,2174,0,0):break
            send(e.sci,2176,0,0)
        assert e.length()==121,e.length()
        send(e.sci,2160,28,32 if self.select else 28)
        w,t=e.dialog(self.kind)
        for index,s in [(1601,'blue'),(1602,'indigo')]:
            a=gui.GetDlgItem(w.hwnd,index)
            edit=gui.FindWindowEx(a,0,'Edit',None)
            if edit:settext(edit,s)
        # Exercise several real user-resizable dialog widths. Do not change the layout of child controls.
        l,t,r,b=gui.GetWindowRect(w.hwnd)
        width=[633,723,817,676,760][self.seed%5]
        gui.SetWindowPos(w.hwnd,0,l,t,width,b-t,0x14)
        time.sleep(.015)
        e.hide()
        send(e.sci,2160,28,32 if self.select else 28)
        self.initial=dict(selection=e.selected(),length=e.length())
        self.w,self.trigger=e.dialog(self.kind)
        self.visible=first_seen(self.w)
        return self
    def score_setup(self,label):
        self.label=label
        self.goal=gui.GetDlgItem(self.w.hwnd,self.choices[label])
        self.rect=box(self.w.hwnd,self.goal)
        self.before_status=textof(gui.GetDlgItem(self.w.hwnd,789))
        self.initial=dict(selection=self.e.selected(),length=self.e.length())
        if label=='Count':self.before_image=self.w.capture('blt').bgr[-20:,8:320].copy()
    def score(self):
        e=self.e
        now=dict(selection=e.selected(),length=e.length(),visible=bool(gui.IsWindowVisible(self.w.hwnd)))
        if now['visible']:now['status']=textof(gui.GetDlgItem(self.w.hwnd,789))
        if self.label=='Close':ok=not now['visible']
        elif self.label=='Replace':ok=now['length']-self.initial['length']==2
        elif self.label=='Replace All':ok=now['length']-self.initial['length']==8
        elif self.label in ('Find Next','Next'):ok=now['selection']!=self.initial['selection'] and now['selection'][1]-now['selection'][0]==4
        elif self.label=='Count':
            img=self.w.capture().bgr
            now['changed_status_pixels']=int((cv2.absdiff(img[-20:,8:320],self.before_image)>60).any(axis=2).sum())
            ok=now['changed_status_pixels']>30
            if __name__=='__main__':payload(img,'count-after.png')
        else:ok=False
        return dict(effect=ok,before=self.initial,after=now,ack=clock())
    def __exit__(self,*_):self.e.hide()
class Corpus:
    def __init__(self):
        self.r=json.loads((ROOT/'data/sequence.json').read_text('utf8'))
        self.en=json.loads((ROOT/'data/human.json').read_text('utf8'))['rows']
        self.zh=json.loads((ROOT/'data/speech.json').read_text('utf8'))['rows']
        self.z=zipfile.ZipFile(ROOT/'data/speech-mini.zip')
    def get(self,label,mode='direct',index=0,lang='zh',group='basic',text=None,split='test'):
        if lang=='en':
            candidates=[r for r in self.en if r['label']==label and r['split']=='english']
            # Prefer distinct held-out speakers. Choose without consulting the model.
            candidates=list({v['voice']:v for v in candidates}.values())
            random.Random(5081).shuffle(candidates)
            r=candidates[index%len(candidates)]
            a=read_human(self.z,r['file'])
        else:
            candidates=[r for r in (self.zh if mode=='word' else self.r) if r.get('target',r.get('label'))==label and r['split']==split and r.get('group',group)==group and (text is None or r['text']==text)]
            if not candidates:raise KeyError((label,mode,group,text))
            r=candidates[index%len(candidates)]
            a=read(ROOT/r['file'])
        return trim(a,120,90),dict(id=r['id'],voice=r['voice'],text=r['text'],lang=lang,mode=mode,label=label,group=group,split=r['split'])
def cut(samples):
    from livecu.pcm import chunks
    found=[]
    s=Segmenter(lambda t:1,lambda p:found.append(p) if p.final else None)
    for a in chunks(samples):s.push(a)
    s.finish()
    return found
if __name__=='__main__':
    dpi()
    with Editor() as e:
        for n,(label,kind) in enumerate([('Find Next','replace'),('Replace','replace'),('Replace All','replace'),('Close','replace'),('Count','find'),('Find Next','find')]):
            with Panel(e,kind,n,label=='Replace') as b:
                f=b.w.capture()
                b.score_setup(label)
                x,y,r,d=b.rect
                payload(f.bgr,f'panel{n}.png')
                payload(b.visible.bgr,f'visible{n}.png')
                ev=b.w.click(f,((x+r)//2,(y+d)//2))
                print(n,label,f.rect,inv(b.visible.end-b.trigger),round(f.ms,2),b.score())
