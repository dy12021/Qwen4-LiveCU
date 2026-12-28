"""Private desktop UI smoke and complete app test. No audio device is opened."""
from isolated import require_private
require_private()
import sys,os,time,traceback
import app
from livecu.window import Window,root,clock,gui,cv2,bounds
from livecu.pcm import ROOT
from pathlib import Path
def main():
    r=app.tk.Tk()
    a=app.App(r)
    def spin(cond,timeout=4,msg='timeout'):
        t=clock()
        while clock()-t<timeout:
            r.update()
            if cond():return
            time.sleep(.008)
        raise TimeoutError(msg+' '+a.live_status.cget('text'))
    def pause(delay):
        t=clock();spin(lambda:clock()-t>=delay,delay+2.)
    def capture(tag):
        r.update_idletasks();pause(.16)
        h=root(r.winfo_id())
        print('window',tag,bounds(h),'controls',a.demo.winfo_ismapped(),a.execute.winfo_ismapped(),a.checkbtn.winfo_ismapped(),flush=True)
        # Tk composites on its own UI thread. Its private client DC is the reference.
        w=Window(h,os.getpid())
        f=w.capture('blt')
        print('pixels',tag,float(f.bgr.std()),flush=True)
        cv2.imwrite(str(ROOT/'results'/('ui_'+tag+'.png')),f.bgr)
    try:
        capture('empty')
        if '--full' not in sys.argv:
            r.geometry('1000x700');pause(.25);capture('compact')
            return
        a.demo.invoke()
        print('loading',a.hw,a.want,flush=True)
        spin(lambda:not a.loading,timeout=210)
        assert a.s is not None,a.live_status.cget('text')
        spin(lambda:a.s.video.current is not None)
        assert not a.mic and not a.auto.get()
        print('attached',a.s.video.current.frame.rect,a.loaded.cget('text'),flush=True)
        a.sample('查找下一个')
        spin(lambda:a.tentative is not None or a.preview is not None,timeout=8)
        if a.tentative is not None and a.preview is None:
            print('provisional, confirming disabled',flush=True)
            assert a.execute.cget('state')=='disabled'
            a.approve()
            assert not a.practice.actions
            capture('tentative')
        spin(lambda:a.preview is not None,timeout=8)
        capture('pending')
        print('preview',a.preview,a.live_status.cget('text'),a.tokens.cget('text'),flush=True)
        assert not a.practice.actions
        a.entry.focus_force();r.update();a.entry.event_generate('<Control-Return>')
        spin(lambda:len(a.practice.actions)>0)
        pause(.25)
        print('approved',a.practice.actions,flush=True)
        assert a.practice.actions==[1]
        a.checkbtn.invoke()
        assert a.auto.get()
        for title in ['再点一次','替换','计数','全部替换','重置']:
            count=len(a.practice.actions)
            spin(lambda:a.playing is None)
            a.sample(title)
            try:spin(lambda:len(a.practice.actions)>count,timeout=5)
            except TimeoutError as ex:print(title,str(ex))
            pause(.20)
            print('applied',title,a.practice.actions,a.live_status.cget('text'),a.tokens.cget('text'),flush=True)
        capture('used')
        assert a.practice.actions==[1,1,2,4,3,5],a.practice.actions
        a.checkbtn.invoke()
        spin(lambda:a.playing is None)
        a.clear()
        a.sendbtn.invoke()
        spin(lambda:a.preview is not None,timeout=4)
        n=len(a.practice.actions)
        a.stop_btn.invoke();a.approve();pause(.35)
        assert not a.preview and len(a.practice.actions)==n
        a.modepick.current(1);a.change_mode()
        assert not a.auto.get() and not a.s.autocheck and a.checkbtn.cget('state')=='disabled'
        a.checkbtn.invoke()
        assert not a.auto.get()
        a.sample('替换')
        spin(lambda:a.preview is not None,timeout=8)
        assert a.s.proposed.signal.mode=='varied' and len(a.practice.actions)==n
        print('natural speech confirmation required',a.s.proposed.point,flush=True)
        a.stop(quiet=True)
        spin(lambda:a.playing is None)
        a.modepick.current(0);a.change_mode()
        assert a.checkbtn.cget('state')=='normal' and not a.auto.get()
        import json
        (ROOT/'results'/f'{sys.argv[1]}-trace.json').write_text(json.dumps(a.s.timeline,indent=1,ensure_ascii=False),'utf8')
        a.disconnect()
        assert a.s is None
        print('final actions',a.practice.actions,'mic',bool(a.mic),'disconnected',not a.s,flush=True)
    finally:
        if a.s:
            import json
            (ROOT/'results'/f'{sys.argv[1]}-trace.json').write_text(json.dumps(a.s.timeline,indent=1,ensure_ascii=False),'utf8')
            print('latest model answers',[(u['signal'],u['trace']['output'],u['trace']['finish']) for u in a.s.timeline if u['event']=='prediction'][-9:])
        a.quit()
if __name__=='__main__':main()
