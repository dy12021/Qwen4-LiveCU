"""Open the unchanged Windows mic-check launcher on a private desktop, then close only that instance."""
from isolated import require_private
desk=require_private()

import os,sys,time,contextlib
from pathlib import Path
import psutil
from editor import PrivateApp, until, ROOT
from livecu.window import Window, dpi, pid, gui, con, visible

dpi()
parent=PrivateApp([os.environ['COMSPEC'],'/D','/C','test-voice.cmd'],ROOT,desk)


def locate():
    for hwnd,owner,title in visible():
        if not title.startswith('LiveCU') or '本地试音' not in title:
            continue
        with contextlib.suppress(psutil.NoSuchProcess,psutil.AccessDenied):
            cmd=psutil.Process(owner)
            if (cmd.name().casefold()=='pythonw.exe'
                    and any(Path(s)==ROOT/'voice_test.py' for s in cmd.cmdline())):
                return Window(hwnd,owner)


ui=until(locate,timeout=25)
try:
    time.sleep(3)
    ui.check()
    proc=psutil.Process(ui.owner)
    assert not any('qwen4-live' in child.name() for child in proc.children(recursive=True))
    l,t,r,b=gui.GetWindowRect(ui.hwnd)
    assert r-l>=610 and b-t>=500
    out=ROOT/'results'/sys.argv[1]
    out.mkdir(exist_ok=False)
    import cv2
    assert cv2.imwrite(str(out/'launch.png'),ui.capture('print').bgr)
finally:
    if gui.IsWindow(ui.hwnd) and pid(ui.hwnd)==ui.owner:
        gui.PostMessage(ui.hwnd,con.WM_CLOSE,0,0)
    until(lambda:not gui.IsWindow(ui.hwnd),timeout=12)
    parent.wait(timeout=5)
print('PASS test-voice.cmd local start and close on the private desktop')
