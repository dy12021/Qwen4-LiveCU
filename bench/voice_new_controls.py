"""Out-of-vocabulary button names. Real Win32 controls, synthetic commands.

Run only on the separate test desktop. These buttons merely increment a test
counter. The reviewer checks the expected rectangle and child after prediction.
No phone, application data, real pointer, system microphone or speaker.
"""
from pathlib import Path
import json
import os
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from isolated import require_private
desktop=require_private()
from editor import ROOT, Window, PrivateApp, gui, con, until, pid, textof, box, dpi
import win32api

CASES=[
    ('预览大图','麻烦你帮我点一下预览大图'),
    ('保留副本','你能帮我选择保留副本吗'),
    ('提取字幕','点一下提取字幕这个按钮'),
    ('显示网格','请按一下显示网格'),
    ('标为星标','可以帮我点击标为星标吗'),
    ('放入草稿箱','帮我按放入草稿箱'),
    ('对比原图','请帮我选中对比原图'),
    ('查看差异','请点查看差异'),
    ('拼接音频','麻烦帮我点一下拼接音频'),
    ('新建分类','能不能帮我点新建分类'),
    ('展开目录','我想请你按一下展开目录'),
    ('下一章节','帮忙点一下下一章节'),
]
ORDER=[9,7,3,11,4,10,1,6,8,0,5,2]
TAG=6100


def fixture(title):
    dpi()
    inst=win32api.GetModuleHandle(None)
    cls=gui.WNDCLASS()
    cls.hInstance=inst
    cls.lpszClassName='LiveCUWordFixture'
    cls.hbrBackground=con.COLOR_WINDOW+1
    count=0
    def proc(h,msg,w,l):
        nonlocal count
        if msg==con.WM_COMMAND and l and TAG<=w&0xFFFF<TAG+len(CASES):
            count+=1
            gui.SetWindowText(status,f'{count} / {(w&0xFFFF)-TAG}')
            return 0
        if msg==con.WM_DESTROY:
            gui.PostQuitMessage(0)
            return 0
        return gui.DefWindowProc(h,msg,w,l)
    cls.lpfnWndProc=proc
    gui.RegisterClass(cls)
    style=con.WS_CAPTION|con.WS_SYSMENU|con.WS_CLIPCHILDREN
    h=gui.CreateWindow(cls.lpszClassName,title,style,460,236,970,490,0,0,inst,None)
    lf=gui.LOGFONT()
    lf.lfHeight=-23
    lf.lfFaceName='Microsoft YaHei UI'
    font=gui.CreateFontIndirect(lf)
    def child(kind,label,x,y,w,b,idx):
        z=gui.CreateWindow(kind,label,con.WS_VISIBLE|con.WS_CHILD,x,y,w,b,h,idx,inst,None)
        gui.SendMessage(z,con.WM_SETFONT,font,1)
        return z
    child('Static','项目工具',42,24,260,44,6150)
    status=child('Static','0 / —',720,24,130,44,6151)
    for j,i in enumerate(ORDER):
        child('Button',CASES[i][0],40+j%3*301,86+j//3*85,265,62,TAG+i)
    gui.ShowWindow(h,con.SW_SHOW)
    gui.UpdateWindow(h)
    gui.PumpMessages()
    gui.DeleteObject(font)


def wav_name(i):
    import hashlib
    return 'cue'+str(i)+'-'+hashlib.sha256(CASES[i][1].encode('utf8')).hexdigest()[:10]+'.wav'


def generate():
    import subprocess
    plan=ROOT/'data/controls12.json'
    plan.parent.mkdir(exist_ok=True)
    rows=[dict(file=wav_name(i),text=t,voice=('Huihui','Kangkang','Yaoyao')[i%3],
               rate=(i*7//3)%3-1) for i,(_,t) in enumerate(CASES)]
    plan.write_text(json.dumps(dict(utterances=rows),ensure_ascii=False),'utf8')
    subprocess.run(['powershell.exe','-NoProfile','-File',str(ROOT/'scripts/winrt.ps1'),
                    '-Manifest',str(plan),'-Folder','controls12'],check=True)


class Buttons:
    def __init__(self,w):
        self.w=w
        self.status=gui.GetDlgItem(w.hwnd,6151)
    def score_setup(self,goal):
        self.index=next(j for j,r in enumerate(CASES) if r[0]==goal)
        self.goal=gui.GetDlgItem(self.w.hwnd,TAG+self.index)
        self.rect=box(self.w.hwnd,self.goal)
        self.before=int(textof(self.status).split()[0])
    def score(self):
        self.effect=textof(self.status)
        return dict(effect=self.effect==f'{self.before+1} / {self.index}')


def evaluate(out,desk,buttons):
    from livecu.engine import engines
    from livecu.pcm import read,extent,trim
    from livecu.speech import Frontend
    from voice_scene import PacedController,QuietInput,LostTurn,observe
    from desktop_session import one
    import queue,hashlib
    import numpy as np
    modes=sys.argv[2:] or ['direct','smart']
    assert all(m in ('direct','smart') for m in modes)
    with engines('buttons-'+sys.argv[1]) as (q,v):
        front=Frontend('cuda:0',tuple(modes))
        for i,(label,phrase) in enumerate(CASES):
            for mode in modes:
                events=queue.Queue()
                # WinRT can leave over two seconds of digital silence after
                # the final word. Match the 120/90 ms margins of voice_scene.
                x=trim(read(ROOT/'data/controls12'/wav_name(i)),120,90)
                row=dict(i=i,source='new',goal=label,mode=mode,pressed=False,
                         text=phrase,speaker=('Huihui','Kangkang','Yaoyao')[i%3])
                row['pcm_sha256']=hashlib.sha256(np.rint(x*32768).clip(-32768,32767).astype('<i2').tobytes()).hexdigest()
                before=len(desk.sent)
                with PacedController(q,v,front,desk,mode=mode,notify=events.put) as ctrl:
                    ctrl.video.latest(timeout=10)
                    ctrl.real_end=extent(x)[1]
                    ctrl.noise=0
                    ctrl.seed=2510+i
                    try:
                        row['outcome']=one(ctrl,events,None,buttons,None,{'new':x},row)
                    except QuietInput:row['outcome']='no speech'
                    except LostTurn as exc:row['outcome']=str(exc)
                    except (queue.Empty,TimeoutError):row['outcome']='timeout'
                    observe(row,ctrl)
                    assert len(desk.sent)-before==int(row['pressed'])==ctrl.policy.done
                    if row['pressed']:
                        assert row['child_match'] and row['hit']
                        row['status']=buttons.effect
                        row['previous_count']=buttons.before
                    ctrl.stop('trial finished')
                print(i,label,mode,row['outcome'],row.get('heard'),flush=True)
                with (out/'trials.jsonl').open('a',encoding='utf8') as f:
                    print(json.dumps(row,ensure_ascii=False),file=f)


def main():
    from desktop_fixture import PrivateDesktop
    import cv2
    dpi()
    generate()
    out=ROOT/'results'/sys.argv[1]
    out.mkdir(exist_ok=False)
    title='LiveCU QA '+sys.argv[1]
    app=PrivateApp([str(Path(sys.executable).with_name('pythonw.exe')),'-B','-X','utf8',
                    str(Path(__file__).resolve()),'--fixture',title],ROOT/'bench',desktop)
    h=None
    try:
        h=until(lambda:gui.FindWindow('LiveCUWordFixture',title))
        import psutil
        assert pid(h)==app.pid or psutil.Process(pid(h)).ppid()==app.pid
        w=Window(h,pid(h))
        until(lambda:gui.IsWindowVisible(h))
        path=out/'surface.json'
        path.write_text(json.dumps(dict(monitors=[[0,0,1920,1080]],apps=[[h,w.owner]],desktop=desktop)),'utf8')
        os.environ['LIVE_TEST_LAYOUT']=str(path.resolve())
        desk=PrivateDesktop(exclude=())
        desk.settle_clients=True
        image=desk.capture()
        assert cv2.imwrite(str(out/'screen.png'),image.bgr)
        assert cv2.imwrite(str(out/'buttons.png'),w.capture().bgr)
        btn=Buttons(w)
        if sys.argv[2:]==['layout']:
            for label,_ in CASES:
                btn.score_setup(label)
                assert textof(btn.goal)==label
            print('PASS isolated Win32 controls only, no clicks')
        else:evaluate(out,desk,btn)
    finally:
        if h and gui.IsWindow(h):gui.PostMessage(h,con.WM_CLOSE,0,0)
        app.wait(5)
        os.environ.pop('LIVE_TEST_LAYOUT',None)


if __name__=='__main__':
    if sys.argv[1]=='--fixture':fixture(sys.argv[2])
    else:main()
