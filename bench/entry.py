"""Smoke the actual double-click launcher. Never attach to an interactive-desktop window."""
from isolated import require_private
from editor import PrivateApp,until,ROOT
import os,time,psutil
from livecu.window import *
desk=require_private()
dpi()
program=os.environ['COMSPEC']
cmd=PrivateApp([program,'/D','/C','run.cmd'],ROOT,desk)
def own_window():
    for h,p,title in visible():
        if not title.startswith('Qwen4 LiveCU'):continue
        proc=psutil.Process(p)
        args=proc.cmdline()
        if any(str(ROOT/'app.py').lower()==s.lower() for s in args):return Window(h,p)
    return None
w=until(own_window,timeout=12)
try:
    time.sleep(.45)
    print('actual launcher',gui.GetWindowText(w.hwnd),'PID',w.owner,'rect',w.check())
    f=w.capture('blt')
    print('content',round(f.bgr.std(),2),flush=True)
    assert f.bgr.std()>10
    cv2.imwrite('results/launcher.png',f.bgr)
finally:
    if gui.IsWindow(w.hwnd) and pid(w.hwnd)==w.owner:gui.PostMessage(w.hwnd,con.WM_CLOSE,0,0)
    until(lambda:not gui.IsWindow(w.hwnd),timeout=3)
    cmd.wait(timeout=3)
print('closed',True)
