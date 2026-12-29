"""Open a new capsule on the private desktop created by isolated.py.
The flow case acts on the built-in practice window, external and controls on a disposable editor.
No microphone, interactive desktop, user document or physical mouse is used.
"""

from isolated import require_private

desk = require_private()

import os, sys, json, time, contextlib
from pathlib import Path
from editor import PrivateApp, until, ROOT
from livecu.window import Window, dpi, pid, gui, con, visible
from fixtures import Editor, Panel
import psutil

root = ROOT
tag = sys.argv[1]
mode = sys.argv[2] if len(sys.argv) > 2 else 'quick'
if not tag.replace('_', '').isalnum():
    raise ValueError('Use an unused alphanumeric tag')
out = root / 'results' / tag
out.mkdir(exist_ok=False)
dpi()


def log(*args):
    print(*args, flush=True)


def run_driver(driver=None):
    app = PrivateApp(
        [
            str(root / 'runtime/electron-v45.5.0/electron.exe'),
            str(root / 'bench/capsule_test.cjs'),
            str(out),
            str(root),
            driver or mode,
        ],
        root,
        desk,
    )
    try:
        until(lambda: app.poll() is not None, timeout=310)
    finally:
        if app.poll() is None:
            app.terminate()
        app.wait(10)
        if (out / 'run.log').is_file():
            print((out / 'run.log').read_text('utf8')[-1200:])
    if not (out / 'ok.json').exists():
        raise RuntimeError('Check run.log')
    return json.loads((out / 'ok.json').read_text('utf8'))


def launcher():
    exe = root / 'runtime/electron-v45.5.0/electron.exe'
    script='run-capsule.cmd' if mode=='default' else 'run-window.cmd'
    parent = PrivateApp([os.environ['COMSPEC'], '/D', '/C', script], root, desk)

    def find():
        for h, p, t in visible():
            if 'LiveCU' not in t:
                continue
            with contextlib.suppress(psutil.NoSuchProcess, psutil.AccessDenied):
                proc = psutil.Process(p)
                if Path(proc.exe()).resolve() == exe.resolve() and any(
                    Path(a) == root / 'frontend' for a in proc.cmdline()
                ):
                    return Window(h, p)

    w = until(find, timeout=18)
    try:
        time.sleep(3)
        w.check()
        r = gui.GetWindowRect(w.hwnd)
        log('stock launcher', gui.GetWindowText(w.hwnd), 'geometry', r)
        assert r[2] - r[0] >= 280 and r[3] - r[1] >= 260
        proc = psutil.Process(w.owner)
        assert ('--choose' in proc.cmdline()) == (mode=='launcher')
        log('startup scope',script,'choose' if '--choose' in proc.cmdline() else 'desktop')
        live = [
            p
            for p in proc.children(recursive=True)
            if 'python' in p.name().lower() and any(s.endswith('capsule_host.py') for s in p.cmdline())
        ]
        assert len(live) > 0
        log('Python backend found', len(live))
    finally:
        if gui.IsWindow(w.hwnd) and pid(w.hwnd) == w.owner:
            gui.PostMessage(w.hwnd, con.WM_CLOSE, 0, 0)
        until(lambda: not gui.IsWindow(w.hwnd), timeout=17)
        parent.wait(timeout=5)
    for child in live:
        assert not child.is_running()
    (out / 'ok.json').write_text(json.dumps(dict(launcher=True, closed=True, rect=r)), 'utf8')
    log('PASS launcher')


def editor_test():
    with Editor() as ed, Panel(ed, 'replace', 0) as pane:
        pane.score_setup('Replace All')
        first = ed.length()
        assert first == 121 and pane.w.owner == ed.p.pid
        import threading

        done = threading.Event()

        def move_once():
            while not done.wait(0.03):
                if (out / 'request-move').exists():
                    pane.w.check()
                    assert pane.w.owner == ed.p.pid
                    x, y, r, b = gui.GetWindowRect(pane.w.hwnd)
                    gui.SetWindowPos(
                        pane.w.hwnd,
                        0,
                        x + 81,
                        y + 41,
                        0,
                        0,
                        con.SWP_NOSIZE | con.SWP_NOZORDER | con.SWP_NOACTIVATE,
                    )
                    pos = gui.GetWindowRect(pane.w.hwnd)
                    assert pos[:2] != (x, y)
                    (out / 'moved').write_text('ok', 'utf8')
                    return

        t = threading.Thread(target=move_once, daemon=True)
        if mode == 'controls':
            t.start()
        try:
            check = run_driver()
        finally:
            done.set()
            if mode == 'controls':
                t.join(2)
        score = pane.score()
        record = dict(
            before=first, after=ed.length(), effects=score, points=[r[4] for r in check['events'] if r[4]]
        )
        (out / 'editor.json').write_text(json.dumps(record, ensure_ascii=False, indent=2), 'utf8')
        log('scratch result', first, ed.length(), record['points'])
        if mode == 'controls':
            assert ed.length() == 121 and not score['effect']
        else:
            assert ed.length() == 129 and score['effect']
        log('PASS real editor')


def desktop_test():
    from desktop_fixture import workspace
    import threading
    with workspace(out,mode) as (surface,ed,panel,msg):
        done=threading.Event()
        def drive():
            h=panel.w.hwnd
            l,t,r,b=gui.GetWindowRect(h)
            for command,offset in [('move',44),('restore',0)]:
                while not done.wait(.04):
                    if not (out/('request-'+command)).exists():continue
                    assert pid(h)==ed.p.pid
                    gui.SetWindowPos(h,0,l,t+offset,0,0,con.SWP_NOSIZE|con.SWP_NOZORDER|con.SWP_NOACTIVATE)
                    assert gui.GetWindowRect(h)[:2]==(l,t+offset)
                    (out/('did-'+command)).write_text('verified','utf8')
                    break
        worker=threading.Thread(target=drive,daemon=True)
        worker.start()
        try:
            run_driver('desktop')
        finally:
            done.set();worker.join(2)
        result=dict(find=panel.score(),yes=msg.score(),length=ed.length(),desktop='private-composite',
                    physical_input=False,monitors=surface.monitors)
        (out/'effects.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),'utf8')
        print('actual target effects',result)
        assert result['find']['effect'] and result['yes']['effect'] and result['length']==121
        print('PASS desktop cross-process')

if __name__=='__main__':
    if mode in ('launcher','default'):launcher()
    elif mode in ('external', 'controls'):editor_test()
    elif mode in ('flow', 'quick', 'detail','guarded','voice'):run_driver()
    elif mode in ('full','large','dual'):desktop_test()
    else:raise ValueError('Choose default, guarded, launcher, quick, flow, detail, controls, external, full, large or dual')
