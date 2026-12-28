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


def run_driver():
    app = PrivateApp(
        [
            str(root / 'runtime/electron-v45.5.0/electron.exe'),
            str(root / 'bench/capsule_test.cjs'),
            str(out),
            str(root),
            mode,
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
    parent = PrivateApp([os.environ['COMSPEC'], '/D', '/C', 'run-capsule.cmd'], root, desk)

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


if mode == 'launcher':
    launcher()
elif mode in ('external', 'controls'):
    editor_test()
elif mode in ('flow', 'quick', 'detail'):
    run_driver()
else:
    raise ValueError('Choose launcher, quick, flow, detail, controls or external')
