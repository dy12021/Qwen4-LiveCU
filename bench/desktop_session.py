"""Mixed, real-time voice and text turns on a single disposable document.

Only a private desktop is allowed. The reviewer checks the final coordinate and
the actual child handle after inference. It cannot correct an answer. No model,
history or scratch buffer reset between steps. Never send a system mouse event.
"""

from isolated import require_private

require_private()
import json
import queue
import sys
import time
from desktop_fixture import workspace, PrivateDesktop
from desktop_response import wait_for
from editor import ROOT, clock, gui, pid, until, con, Window, PrivateApp
from fixtures import inv, Message, first_seen
from pathlib import Path
import psutil
from livecu.controller import Controller
from livecu.desktop import inside
from livecu.engine import engines
from livecu.pcm import read
from livecu.policy import Policy, token_count
from livecu.speech import Frontend

# A second utterance cancels the pending Yes. The next repeat should still
# refer to Find Next. All four replacements use the same original document.
PLAN = [
    ('find', 'Find Next'),
    ('repeat', 'Find Next'),
    ('text', 'Find Next'),
    ('repeat', 'Find Next'),
    ('veto', 'Yes'),
    ('repeat', 'Find Next'),
    ('find', 'Find Next'),
    ('replace', 'Replace'),
    ('repeat', 'Replace'),
    ('find', 'Find Next'),
    ('repeat', 'Find Next'),
    ('text', 'Find Next'),
    ('replace', 'Replace'),
    ('repeat', 'Replace'),
    ('text', 'Yes'),
    ('text', 'Close'),
]

TEXT = {
    'Find Next': 'Click the Find Next button',
    'Yes': '点击右边提示框中的“是(Y)”按钮',
    'Close': 'Click Close in the search dialog',
}


class Popup(Message):
    """Keep the modal outside the process that runs LiveCU, just like a real app."""

    def own_window(self):
        h = gui.FindWindow('#32770', self.title)
        if h:
            # A Windows venv launcher can delegate to its own Python child.
            p = psutil.Process(pid(h))
            if p.pid == self.app.pid or p.ppid() == self.app.pid:
                return h

    def __enter__(self):
        desktop = require_private()
        py = Path(sys.executable).with_name('pythonw.exe')
        script = (
            'from isolated import require_private; require_private(); import sys,ctypes;'
            'u=ctypes.windll.user32; u.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4));'
            'sys.exit(u.MessageBoxW(0,sys.argv[1],sys.argv[2],int(sys.argv[3])))'
        )
        self.app = PrivateApp(
            [str(py), '-B', '-X', 'utf8', '-c', script, self.text, self.title, str(self.choices[1])],
            ROOT / 'bench',
            desktop,
        )

        def locate():
            h = self.own_window()
            if h and gui.IsWindowVisible(h):
                return h

        try:
            h = until(locate)
            self.w = Window(h, pid(h))
            self.visible = first_seen(self.w)
            return self
        except BaseException:
            self.__exit__()
            raise

    def score(self):
        until(lambda: self.app.poll() is not None, 3.0)
        self.answer = self.app.poll()
        return dict(effect=self.answer == self.id, result=self.answer)

    def __exit__(self, *_):
        if self.app.poll() is None:
            h = self.own_window()
            if h:
                gui.PostMessage(h, con.WM_CLOSE, 0, 0)
        self.app.wait(3.0)


def spoken(ctrl, audio):
    old = ctrl.policy.gate.rev
    ctrl.replay(audio)  # 20 ms PCM frames, at original speed, no microphone or playback.
    # A final Stop invalidates the permit before replay() returns. Its speech
    # and decline events retain the onset tag, not the subsequent cancellation.
    tag = next(e['tag'] for e in reversed(ctrl.timeline) if e['event'] == 'onset')
    assert tag > old
    return tag


def rejected(ctrl, old):
    try:
        ctrl.approve(old)
    except RuntimeError:
        return True
    raise AssertionError('A stale confirmation was accepted')


def one(ctrl, events, ed, panel, popup, audio, row):
    require_private()
    assert type(ctrl.w) is PrivateDesktop and ctrl.w.for_test
    assert ctrl.desktop and ctrl.autocheck is None
    mode, goal = row['source'], row['goal']
    fixture = popup if goal in ('Yes','No','Cancel') else panel
    start = clock()
    tag = ctrl.text(TEXT[goal]) if mode in ('veto', 'text') else spoken(ctrl, audio[mode])
    try:
        status = wait_for(events, {'preview', 'declined', 'blocked'}, tag, 15)
    finally:
        prediction = next(
            (
                e
                for e in reversed(ctrl.timeline)
                if e.get('tag') == tag and e['event'] == 'prediction' and e['final']
            ),
            None,
        )
        if prediction:
            tr = prediction['trace']
            row['raw'] = tr.get('output')
            row['finish'] = tr.get('finish')
            row['prompt_tokens'] = tr.get('n')
            row['reused'] = tr.get('reused')
            row['focus'] = tr.get('focus')
            row['prior_turns'] = tr['prior_turns']
    row.update(decision_ms=inv(status['time'] - start), tag=tag)
    endpoint = next(
        (
            e
            for e in reversed(ctrl.timeline)
            if e.get('tag') == tag and e['event'] == 'speech' and e.get('final')
        ),
        None,
    )
    if endpoint:
        row['last_audio_ms'] = inv(status['time'] - endpoint['last_voice'])
    if status['event'] != 'preview':
        return status.get('reason', status['event'])
    c = ctrl.proposed
    assert c and c.tag == tag and c.target and not c.partial
    row['sequence'] = c.observation.serial
    row['prior_turns'] = c.answer['prior_turns']
    row['local_history'] = bool((c.answer.get('focus') or {}).get('local_history'))
    fixture.score_setup(goal)
    l, t = fixture.w.check()[:2]
    x, y = ctrl.w.rect[:2]
    a, b, r, d = fixture.rect
    box = (x + l + a, y + t + b, x + l + r, y + t + d)
    row.update(
        bounds=box,
        xy=c.target.xy,
        child_match=c.target.child == fixture.goal and c.target.layer.hwnd == fixture.w.hwnd,
        hit=inside(box, c.target.xy),
    )
    if mode == 'veto':
        earlier_version = ctrl.policy.version
        cancel = spoken(ctrl, audio['stop'])
        veto = wait_for(events, {'declined', 'preview'}, cancel, 10)
        assert veto['event'] == 'declined' and veto['reason'] == 'stop'
        row['stale_rejected'] = rejected(ctrl, tag)
        assert ctrl.policy.version == earlier_version and popup.answer is None
        return 'revoked' if row['hit'] and row['child_match'] else 'revoked off target'
    if not row['hit'] or not row['child_match']:
        return 'outside target'
    if goal == 'Replace':
        a, b = ed.selected()
        if abs(b - a) != 4:
            return 'no selected match'
    ctrl.approve(tag)
    outcome = wait_for(events, {'clicked', 'blocked'}, tag, 6)
    if outcome['event'] != 'clicked':
        row['block_reason'] = outcome.get('message')
        import cv2

        x, y = c.point
        folder = ctrl.w.settings.parent
        for label, obs in (('before', c.observation.frame), ('after', ctrl.w.capture())):
            patch = obs.bgr[max(y - 75, 0) : y + 76, max(x - 136, 0) : x + 137]
            if patch.size:
                cv2.imwrite(str(folder / f'blocked-{tag}-{label}.png'), patch)
        return 'blocked'
    m = outcome['mouse']
    assert m['transport'] == 'isolated-window-message' and m['child'] == fixture.goal
    row['pressed'] = True
    row['click_ms'] = inv(m['returned'] - start)
    if endpoint:
        row['after_voice_ms'] = inv(m['returned'] - endpoint['last_voice'])
    score = fixture.score()
    if goal in ('Yes','No','Cancel'):
        row['result'] = score['result']
    if goal == 'Close':
        row['closed'] = not gui.IsWindowVisible(panel.w.hwnd)
    row['stale_rejected'] = rejected(ctrl, tag)
    return 'verified' if score['effect'] else 'no effect'


def session(out, preset, q, v, front, audio, seed):
    group = out / preset
    group.mkdir()
    results = []
    with workspace(group, preset, seed, popup_factory=Popup) as (desk, ed, panel, msg):
        acoustic = 'smart' if 'smart' in sys.argv[2:] else 'direct'
        desk.settle_clients = acoustic == 'smart'
        events = queue.Queue()
        pol = Policy(q, desktop_visual_turns=None) if 'full-history' in sys.argv[2:] else Policy(q)
        with Controller(q, v, front, desk, mode=acoustic, notify=events.put, policy=pol) as ctrl:
            ctrl.video.latest(timeout=10)
            for i, (mode, goal) in enumerate(PLAN):
                row = dict(
                    layout=preset,
                    mode=acoustic,
                    i=i,
                    source=mode,
                    goal=goal,
                    pressed=False,
                    prev_length=ed.length(),
                    prev_selection=ed.selected(),
                )
                row['outcome'] = one(ctrl, events, ed, panel, msg, audio, row)
                if row['outcome'] not in ('verified', 'revoked'):
                    ctrl.stop('reviewer declined')
                pol = ctrl.policy
                row.update(
                    length=ed.length(),
                    selection=ed.selected(),
                    committed=pol.done,
                    rollovers=pol.rollovers,
                    retained=len(pol.history),
                    tokens=sum(token_count(t) for t in pol.history),
                )
                assert len(desk.sent) == pol.done == sum(r['pressed'] for r in results) + int(row['pressed'])
                results.append(row)
                with (out / 'trials.jsonl').open('a', encoding='utf8') as f:
                    print(json.dumps(row, ensure_ascii=False), file=f)
                print(
                    preset,
                    i,
                    mode,
                    goal,
                    row['outcome'],
                    row['length'],
                    row['selection'],
                    pol.done,
                    pol.rollovers,
                    flush=True,
                )
                time.sleep(0.46)
    return results


def main():
    out = ROOT / 'results' / sys.argv[1]
    out.mkdir(exist_ok=False)
    if sys.argv[2:] == ['layout']:
        with workspace(out, 'dual', popup_factory=Popup) as (d, ed, panel, msg):
            assert msg.w.owner not in d.exclude
            assert msg.w.owner != ed.p.pid
            print('Verified two separate processes on private desktop')
        return
    assert sys.argv[2:] in ([], ['full-history'], ['smart'])
    audio = {s: read(ROOT / 'samples' / (s + '.wav')) for s in ['find', 'repeat', 'replace', 'stop']}
    rows = []
    with engines('session-' + sys.argv[1]) as (q, v):
        front = Frontend('cuda:0', ('smart',) if 'smart' in sys.argv[2:] else ('direct',))
        for seed, preset in enumerate(('large', 'dual')):
            rows.extend(session(out, preset, q, v, front, audio, seed))
    print(
        'actions verified',
        sum(r['outcome'] == 'verified' for r in rows),
        'of',
        sum(r['source'] != 'veto' for r in rows),
        'revoked',
        sum(r['outcome'] == 'revoked' for r in rows),
    )


if __name__ == '__main__':
    main()
