"""Start a signed, unmodified portable editor with a disposable per-run profile.
WM_COMMAND only opens dialogs. Measurements and actions never look up a button by name.
Separate geometry/effect helpers are used exclusively by the scored fixture.
"""
from isolated import require_private
import tempfile,shutil,subprocess,os,hashlib
from pathlib import Path
from livecu.window import *
ROOT=Path(__file__).resolve().parents[1]
def until(fn,timeout=4,step=.004):
    start=clock()
    while clock()-start<timeout:
        gui.PumpWaitingMessages()
        r=fn()
        if r:return r
        time.sleep(step)
    raise TimeoutError('Timed out on the test desktop')
def children(h):
    out=[]
    gui.EnumChildWindows(h,lambda u,p:out.append(u),None)
    return [a for a in out if gui.IsWindowVisible(a)]
def textof(h):
    b=ct.create_unicode_buffer(512)
    send(h,con.WM_GETTEXT,len(b),ct.addressof(b))
    return b.value
def settext(h,t):
    b=ct.create_unicode_buffer(t);send(h,con.WM_SETTEXT,0,ct.addressof(b))
def box(h,a):
    r=gui.GetWindowRect(a)
    return gui.ScreenToClient(h,r[:2])+gui.ScreenToClient(h,r[2:])
def controls(h):
    return [(a,gui.GetClassName(a),gui.GetDlgCtrlID(a),textof(a),box(h,a)) for a in children(h)]
class PrivateApp:
    def __init__(self,args,dirname,desk):
        import win32api,win32event
        self.events=win32event
        self.api=win32api
        si=win32process.STARTUPINFO()
        si.lpDesktop='WinSta0\\'+desk
        self.handle,t,self.pid,_=win32process.CreateProcess(args[0],subprocess.list2cmdline(args),None,None,False,0,None,str(dirname),si)
        self.api.CloseHandle(t)
    def poll(self):
        if self.events.WaitForSingleObject(self.handle,0)!=0:return None
        return win32process.GetExitCodeProcess(self.handle)
    def terminate(self):self.api.TerminateProcess(self.handle,0)
    def wait(self,timeout):
        if self.events.WaitForSingleObject(self.handle,int(timeout*1000))!=0:raise RuntimeError('Private editor still up')
        self.api.CloseHandle(self.handle)
class Editor:
    def __init__(self):
        desk=require_private()
        self.tmp=tempfile.TemporaryDirectory(prefix='editor-',dir=ROOT/'runtime',ignore_cleanup_errors=True)
        d=Path(self.tmp.name)
        for p in (ROOT/'runtime/npp').iterdir():
            if p.is_file():shutil.copyfile(p,d/p.name)
        path=d/'notes.txt'
        path.write_text('LiveCU  /  test document\n\nBlue ocean, blue sky.\nGreen meadow and blue mountains.\nRed umbrella next to a blue house.\n',encoding='utf8')
        self.p=PrivateApp([str(d/'notepad++.exe'),'-multiInst',str(path)],d,desk)
        try:
            self.h=until(lambda:self.find('Notepad++'),10)
            gui.SetWindowPos(self.h,0,160,100,1024,725,0x14)
            self.sci=until(lambda:next((x for x in children(self.h) if gui.GetClassName(x)=='Scintilla'),None))
            until(lambda:self.length()>90)
        except BaseException:
            print('private editor status',self.p.poll(),[(gui.GetClassName(h),t,controls(h)[:5]) for h,owner,t in visible() if owner==self.p.pid])
            self.close();raise
    def find(self,klass):
        return next((h for h,owner,name in visible() if owner==self.p.pid and gui.GetClassName(h)==klass),None)
    def dialog(self,kind='replace'):
        trigger=clock()
        gui.PostMessage(self.h,con.WM_COMMAND,43003 if kind=='replace' else 43001,0)
        h=until(lambda:self.find('#32770'))
        return Window(h,self.p.pid),trigger
    def hide(self):
        h=self.find('#32770')
        if h:
            gui.PostMessage(h,con.WM_CLOSE,0,0)
            until(lambda:not gui.IsWindowVisible(h))
    def length(self):return send(self.sci,2006,0,0)
    def selected(self):return [send(self.sci,i,0,0) for i in [2143,2145]]
    def close(self):
        if self.p.poll() is None:
            # Avoid any save prompt or profile writes to a normal editor instance.
            self.p.terminate()
            self.p.wait(timeout=4)
        self.tmp.cleanup()
    def __enter__(self):return self
    def __exit__(self,*args):self.close()
if __name__=='__main__':
    dpi()
    with Editor() as e:
        print('Editor',e.p.pid,e.h,e.length(),e.selected())
        w,t=e.dialog()
        time.sleep(.18)
        print('dialog',w.hwnd,w.check(),gui.GetWindowText(w.hwnd))
        f=w.capture()
        cv2.imwrite('results/editor.png',f.bgr)
        print('pixels',f.ms,f.bgr.std())
        for item in controls(w.hwnd):print(item)
        e.hide()
        f=Window(e.h,e.p.pid).capture()
        cv2.imwrite('results/editor-main.png',f.bgr)
