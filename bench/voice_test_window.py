"""Exercise the actual microphone-check window on a separate Windows desktop."""
from isolated import require_private
require_private()
import sys
from pathlib import Path
import os
import time
import json
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

from livecu.pcm import ROOT
from livecu.window import Window,gui,dpi
dpi()
import cv2
import tkinter as tk
import voice_test
out=ROOT/'results'/sys.argv[1]
out.mkdir(exist_ok=False)
os.environ['LIVE_VOICE_FIXTURE']=str(out.resolve())
assert 'pyaudio' not in sys.modules
root=tk.Tk()
errors=[]
root.report_callback_exception=lambda *args:errors.append(str(args[1]))
ui=voice_test.Check(root)
root.geometry('674x546+100+100')
root.deiconify()

def wait(condition,seconds=16):
    until=time.perf_counter()+seconds
    while time.perf_counter()<until:
        root.update()
        assert not errors,errors
        if condition():return
        time.sleep(.009)
    raise AssertionError((ui.hint['text'],ui.heard['text'],ui.result['text']))

def check(name):
    root.update()
    h=gui.GetAncestor(root.winfo_id(),2)
    win=Window(h,os.getpid())
    img=win.capture('print').bgr
    assert cv2.imwrite(str(out/(name+'.png')),img)
    def bounds(parent):
        for w in parent.winfo_children():
            assert w.winfo_x()+w.winfo_width()<=parent.winfo_width()+2, str(w)
            assert w.winfo_y()+w.winfo_height()<=parent.winfo_height()+2, str(w)
            bounds(w)
    bounds(root)

try:
    wait(lambda:ui.front is not None)
    assert not ui.source and 'pyaudio' not in sys.modules
    check('initial')
    rows=[]
    for i,button in enumerate(ui.tests):
        button.invoke()
        wait(lambda:ui.audio is not None)
        wait(lambda:ui.last and ui.finals)
        check('demo'+str(i))
        wait(lambda:ui.audio is None)
        rows.append(dict(heard=ui.last,times=ui.times['text'],result=ui.result['text'],finals=ui.finals))
        print(rows[-1],flush=True)
        assert ui.finals==1 and 'ms' in ui.times['text']
        assert ('撤回' if i==2 else '操作请求') in ui.result['text']
        assert 'pyaudio' not in sys.modules
    ui.clear()
    assert not ui.last
    root.geometry('620x530+100+100')
    # Inject a synthetic 48 kHz callback source for device selection. No
    # real driver is imported. The dialog remains on the private desktop.
    import voice_host
    assert sys.modules['pyaudio'].PyAudio is voice_host.Driver
    ui.list_button.invoke()
    assert len(ui.devices)==2 and not (out/'opened-test-device').exists()
    ui.devices_box.current(2)
    ui.toggle.invoke()
    wait(lambda:(out/'opened-test-device').exists())
    (out/'play-quiet').touch()
    wait(lambda:ui.finals>0)
    check('test-device')
    assert ui.last
    ui.stop()
    assert ui.audio is ui.source is None and ui.demo==-1
    (out/'results.json').write_text(json.dumps(rows,ensure_ascii=False,indent=1),'utf8')
    print('Voice meter, all demos, fake microphone selection and shutdown passed')
finally:
    ui.close()
