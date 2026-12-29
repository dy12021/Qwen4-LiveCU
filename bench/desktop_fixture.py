"""Isolated desktop adapter for QA. Never reads the input desktop or moves the real cursor.

Use the actual pixels of the dedicated Notepad++ window and an independent Win32 prompt.
Windows does not composite an inactive desktop normally. We place these client captures in
one surface using their positions. Test clicks use the actual controls' private window messages.
"""

from pathlib import Path
import sys, os, json, time, contextlib

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from isolated import require_private

desk = require_private()
from livecu.window import Window, gui, pid, dpi, con, Frame

dpi()
from livecu.desktop import Desktop, DesktopChanged, Layer
import cv2, numpy as np


def stable_client(win):
    """Require three fresh matching prints on the inactive desktop.

    During a repaint PrintWindow can alternately omit a Static control
    and show it again. Wait through another refresh in that case. We
    never take a majority vote or substitute a cached image.
    """
    from livecu.video import changes, useful
    frame = win.capture('print')
    reads = 0
    deadline = time.perf_counter() + 1.15
    for i in range(48):
        if i >= 10 and time.perf_counter() >= deadline:
            break
        if i in (17, 34):
            # A deactivated test dialog can stay partially invalidated.
            # Request a real repaint on that specific disposable client.
            # Discard prior reads and apply the same three-print rule.
            require_private()
            win.check()
            gui.RedrawWindow(win.hwnd, None, None, con.RDW_INVALIDATE |
                             con.RDW_UPDATENOW | con.RDW_ALLCHILDREN)
            frame = win.capture('print')
            reads = 0
            print('Private fixture requested a fresh repaint', i, frame.rect, flush=True)
        time.sleep(.008 if i < 10 else .017)
        fresh = win.capture('print')
        if (frame.rect == fresh.rect and useful(frame) and useful(fresh)
                and changes(frame, fresh) <= .0004):
            reads += 1
            if reads == 2:
                return fresh
        else:
            reads = 0
        frame = fresh
    raise RuntimeError('Private client did not settle after repaint: '+str(frame.rect))


def fresh_client(win, settle=False):
    """An interrupted print invalidates every earlier read of this client.

    Bound retries to a short interval. Never substitute pixels from a
    different position, owner or camera tick. No retry at the click boundary.
    """
    require_private()
    expected = win.check()
    for attempt, delay in enumerate((0, .015, .035, .065, .1)):
        if delay:
            time.sleep(delay)
        if win.check() != expected:
            continue
        try:
            frame = stable_client(win) if settle or attempt else win.capture('print')
        except RuntimeError as exc:
            if str(exc) != 'Target moved while reading':
                raise
            continue
        if (frame.rect == expected == win.check() and frame.hwnd == win.hwnd
                and frame.pid == win.owner):
            if attempt:
                print('Fresh private capture after movement', attempt, frame.rect, flush=True)
            return frame
    raise DesktopChanged('Private client moved during capture')


class PrivateDesktop(Desktop):
    def __init__(self, exclude=()):
        self.settings = Path(os.environ['LIVE_TEST_LAYOUT'])
        self.config = json.loads(self.settings.read_text('utf8'))
        assert self.config['desktop'] == require_private()
        self.apps = {}
        valid = {h: p for h, p in self.config['apps']}

        def scan(h, _):
            if h in valid and pid(h) == valid[h]:
                self.apps[h] = Window(h, valid[h])

        gui.EnumWindows(scan, None)
        assert self.apps and all(h in valid and win.owner == valid[h] for h, win in self.apps.items())
        self.for_test = True
        self.verifications = []
        self.sent = []
        self.route = {}
        super().__init__(exclude)

    def layout(self):
        assert require_private() == self.config['desktop']
        if (self.settings.parent / 'screen-unplugged').is_file():
            raise DesktopChanged('测试屏幕已断开。')
        return tuple(tuple(m) for m in self.config['monitors'])

    def _read(self, rect):
        assert require_private() == self.config['desktop']
        x, y, width, height = rect
        image = np.empty((height, width, 3), dtype='uint8')
        image[:] = (63, 50, 42)
        layers = []
        for h, owner in self.config['apps']:
            if h not in self.apps or not gui.IsWindow(h) or not gui.IsWindowVisible(h):
                continue
            win = self.apps[h]
            if win.owner != owner:
                raise DesktopChanged('Fixture changed')
            f = fresh_client(win, getattr(self, 'settle_clients', False))
            l, t, w, ht = f.rect
            r, b = l + w, t + ht
            assert 0 <= l < r <= width and 0 <= t < b <= height, (f.rect, rect)
            image[t:b, l:r] = f.bgr
            layers.insert(0, Layer(h, owner, (l + x, t + y, r + x, b + y)))
        return image, layers

    def _hit(self, xy, layer):
        assert require_private() == self.config['desktop']
        win = self.apps[layer.hwnd]
        if layer.owner != win.owner or win.owner in self.exclude:
            raise DesktopChanged('Wrong test target')
        x, y = self.rect[:2]
        l, t, w, ht = win.check()
        actual = (l + x, t + y, l + w + x, t + ht + y)
        if actual != layer.bounds:
            raise DesktopChanged(f'Window moved: {layer.bounds} -> {actual}')
        f = Frame(None, 0, 0, (l, t, w, ht), win.hwnd, win.owner)
        pt = (xy[0] - x - l, xy[1] - y - t)
        h, _ = win.hit(f, pt)
        return h, pid(h), tuple(gui.GetWindowRect(h))

    def _wait_keys(self, alive):
        assert require_private() == self.config['desktop']
        if not alive():
            raise InterruptedError()

    def _move(self, target):
        assert require_private() == self.config['desktop']
        self.verifications.append(target.xy)

    def _press(self, target, point, gate):
        assert require_private() == self.config['desktop']
        assert target.xy == self.verifications[-1] and target.layer.hwnd in self.apps
        win = self.apps[target.layer.hwnd]
        f = win.capture('print')
        pt = (point[0] - f.rect[0], point[1] - f.rect[1])
        assert win.hit(f, pt)[0] == target.child
        ev = win.click(f, pt, gate)
        ev['transport'] = 'isolated-window-message'
        self.sent.append((win.hwnd, target.xy))
        return ev


@contextlib.contextmanager
def workspace(out, preset='full', seed=0, alternate=False, popup_factory=None):
    from fixtures import Editor, Panel, Message

    assert require_private() == desk
    with (
        Editor() as e,
        Panel(e, 'find' if alternate else 'replace', seed) as panel,
        (popup_factory or Message)('confirm' if alternate else 'question', 5 if alternate else 3) as msg,
    ):
        initial = [win.check() for win in (panel.w, msg.w)]
        print('actual control clients', initial, flush=True)
        # Place actual applications on an inactive desktop. Only positions are specified.
        lw, lh = initial[0][2:]
        rw, rh = initial[1][2:]
        width = max(1920, lw + rw + 220, 2 * max(lw, rw) + 110)
        height = max(1080, max(lh, rh) + 220)
        if preset in ('large', 'dual'):
            width, height = max(3200, width), max(2136, height)

        def move(win, l, t):
            left, top, *_ = gui.GetWindowRect(win.hwnd)
            x, y, *_ = win.check()
            gui.SetWindowPos(
                win.hwnd,
                0,
                l + left - x,
                t + top - y,
                0,
                0,
                con.SWP_NOSIZE | con.SWP_NOACTIVATE | con.SWP_NOZORDER,
            )

        left = max(24, (width // 2 - lw) // 2)
        right = width // 2 + max(60, (width // 2 - rw) // 2)
        move(panel.w, left, max(65, (height - lh) // 2 - 34))
        move(msg.w, right, max(65, (height - rh) // 2 + 40))
        time.sleep(0.22)
        panel.score_setup('Find Next')
        msg.score_setup('OK' if alternate else 'Yes')
        apps = [[v.hwnd, v.owner] for v in (panel.w, msg.w)]
        monitors = (
            [[0, 0, width - width // 2, height], [-width // 2, 0, 0, height]]
            if preset == 'dual'
            else [[0, 0, width, height]]
        )
        config = dict(apps=apps, monitors=monitors, desktop=desk)

        # Only the independent QA driver reads the scoring key, never the model/host.
        def expected(win, rect):
            l, t, *_ = win.check()
            x = l + min(m[0] for m in monitors)
            a, b, c, d = rect
            return [a + x, b + t, c + x, d + t]

        (out / 'expected.json').write_text(
            json.dumps(dict(find=expected(panel.w, panel.rect), yes=expected(msg.w, msg.rect))), 'utf8'
        )
        path = out / 'surface.json'
        path.write_text(json.dumps(config), 'utf8')
        os.environ['LIVE_TEST_LAYOUT'] = str(path.resolve())
        try:
            d = PrivateDesktop(exclude=())
            frame = d.capture()
            assert len(frame.scene.layers) == 2
            print(
                'surface',
                frame.rect,
                'monitors',
                monitors,
                'clients',
                panel.w.check(),
                msg.w.check(),
                flush=True,
            )
            cv2.imwrite(str(out / 'layout.png'), frame.bgr)
            yield d, e, panel, msg
        finally:
            os.environ.pop('LIVE_TEST_LAYOUT', None)


if __name__ == '__main__':
    from editor import ROOT

    tag = sys.argv[1]
    out = ROOT / 'results' / tag
    out.mkdir(exist_ok=False)
    with workspace(out, sys.argv[2] if len(sys.argv) > 2 else 'full') as (d, e, panel, msg):
        print('goals', panel.rect, msg.rect)
        print('layout verified')
