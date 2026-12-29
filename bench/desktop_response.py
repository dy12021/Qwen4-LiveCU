"""Time an already-running desktop stream when the target app changes tabs.

The controller gets no tab signal, scoring boxes or expected coordinates. An independent
observer starts the clock. A test-only reviewer approves one matching proposal, never an
incorrect one. Every rejection and timeout counts. No interactive desktop, microphone,
SendInput, account, or user document is used. Run via bench/isolated.py only.
"""

from isolated import require_private

require_private()
from desktop_fixture import workspace, PrivateDesktop
from editor import ROOT, gui, con, send, pid, clock
from livecu.video import changes, useful
from livecu.controller import Controller
from livecu.pcm import read
from livecu.speech import Frontend, Prefix
from livecu.engine import engines
from livecu.desktop import inside
from fixtures import inv
import sys, random, time, statistics, json, traceback, queue


def changed_client(w, base, start):
    while clock() - start < 1.4:
        f = w.capture('print')
        if useful(f) and changes(base, f) > 0.004:
            return f
        time.sleep(0.002)
    raise TimeoutError('Observer saw no tab change')


def changed_frame(stream, previous, seen):
    limit = clock() + 3.5
    serial = previous.serial
    while clock() < limit:
        o = stream.latest(timeout=2.5, after=serial)
        serial = o.serial
        if o.frame.end >= seen.start and changes(o.frame, previous.frame) > 0.00055:
            return o
    raise TimeoutError('No updated desktop image')


def wait_for(events, names, tag, timeout):
    end = clock() + timeout
    while clock() < end:
        e = events.get(timeout=max(0.01, end - clock()))
        if e['event'] == 'fault':
            raise RuntimeError(e['message'])
        if e['event'] in names and e.get('tag') == tag:
            return e
    raise TimeoutError('Controller event timed out')


def one(record, ctrl, events, ed, panel, samples, signal):
    require_private()
    assert type(ctrl.w) is PrivateDesktop and ctrl.w.for_test
    assert panel.w.owner == ed.p.pid == pid(panel.w.hwnd)
    assert ctrl.desktop and ctrl.autocheck is None
    label = record['goal']
    # Reset only the scratch buffer between trials, without resetting model history.
    while ed.length() != 121:
        if not send(ed.sci, 2174, 0, 0):
            raise RuntimeError('Cannot undo scratch edit')
        old_length = ed.length()
        send(ed.sci, 2176, 0, 0)
        if ed.length() >= old_length:
            raise RuntimeError('No scratch edit to undo')
    send(ed.sci, 2160, 28, 32 if label == 'Replace' else 28)
    time.sleep(0.32)
    ctrl.video.latest(timeout=5)
    time.sleep(record['phase_ms'] / 1000)
    prior = ctrl.video.latest(timeout=3)
    base = panel.w.capture('print')
    trigger = clock()
    gui.PostMessage(ed.h, con.WM_COMMAND, 43001 if record['dest'] == 'find' else 43003, 0)
    seen = changed_client(panel.w, base, trigger)
    record['visible_ms'] = inv(seen.end - trigger)
    view = changed_frame(ctrl.video, prior, seen)
    record.update(
        camera_ms=inv(view.frame.end - seen.end),
        visual_ms=inv(view.ready - seen.end),
        sequence=view.serial,
        joint=bool(view.temporal),
    )
    # Ready instruction: audio encoding and speech endpointing are outside this clock.
    start = clock()
    tag = ctrl._onset(start)
    ctrl._signal(Prefix(tag, start, start, start, samples, True), signal, start)
    decision = wait_for(events, {'preview', 'declined', 'blocked'}, tag, 9.0)
    record['decision_ms'] = inv(decision['time'] - seen.end)
    if decision['event'] != 'preview':
        record['outcome'] = decision.get('reason', decision['event'])
        return
    cand = ctrl.proposed
    assert cand and cand.tag == tag and cand.target and not cand.partial
    record['prior_turns'] = cand.answer['prior_turns']
    record['local_ms'] = (cand.answer.get('focus') or {}).get('elapsed_ms', 0.0)
    # The QA reviewer starts here, after the final coordinate has been produced.
    panel.score_setup(label)
    if label == 'Count':
        panel.before_image = panel.w.capture('print').bgr[-20:, 8:320].copy()
    l, t, *_ = panel.w.check()
    x, y = ctrl.w.rect[:2]
    a, b, r, d = panel.rect
    box = (x + l + a, y + t + b, x + l + r, y + t + d)
    record.update(
        box=box,
        xy=cand.target.xy,
        hit=inside(box, cand.target.xy),
        child_match=cand.target.child == panel.goal and cand.target.layer.hwnd == panel.w.hwnd,
    )
    if not record['hit'] or not record['child_match']:
        record['outcome'] = 'outside target'
        return
    record['script_ms'] = inv(clock() - decision['time'])
    ctrl.approve(tag)
    result = wait_for(events, {'clicked', 'blocked'}, tag, 6.0)
    if result['event'] != 'clicked':
        record['outcome'] = 'blocked'
        record['block_reason'] = result.get('message')
        import cv2

        px, py = cand.point
        for name, image in (('before', cand.observation.frame), ('after', ctrl.w.capture())):
            crop = image.bgr[max(0, py - 75) : py + 76, max(0, px - 136) : px + 137]
            if crop.size:
                cv2.imwrite(str(ctrl.w.settings.parent / f'blocked-{tag}-{name}.png'), crop)
        return
    ev = result['mouse']
    assert ev['transport'] == 'isolated-window-message'
    score = panel.score()
    record.update(
        pressed=True,
        press_ms=inv(ev['press'] - seen.end),
        click_ms=inv(ev['returned'] - seen.end),
        trigger_ms=inv(ev['returned'] - trigger),
        effect_ms=inv(score['ack'] - seen.end),
        correct=bool(score['effect'] and ev['child'] == panel.goal),
        selection=score['after']['selection'],
        length=score['after']['length'],
        status_pixels=score['after'].get('changed_status_pixels'),
    )
    record['outcome'] = 'verified' if record['correct'] else 'no effect'


def check_layouts(out):
    """Exercise just the clock observer and private windows, with no model or clicks."""
    from livecu.focus import compact_regions
    import cv2

    for preset in ['large', 'dual']:
        group = out / preset
        group.mkdir()
        with workspace(group, preset, 1) as (d, ed, panel, _):
            for dest in ['find', 'replace']:
                old = d.capture()
                base = panel.w.capture('print')
                start = clock()
                gui.PostMessage(ed.h, con.WM_COMMAND, 43001 if dest == 'find' else 43003, 0)
                observed = changed_client(panel.w, base, start)
                frame = d.capture()
                assert changes(old, frame) > 0.00055, 'tab invisible on composite'
                assert observed.end >= start and ed.length() == 121
                board, tiles = compact_regions(frame)
                assert len(tiles) == 2
                assert cv2.imwrite(str(group / (dest + '.png')), board)
                print('observed', preset, dest, 'from private client pixels', board.shape)


def main():
    out = ROOT / 'results' / sys.argv[1]
    out.mkdir(exist_ok=False)
    if sys.argv[2:] == ['layouts']:
        return check_layouts(out)
    rounds = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    assert 1 <= rounds <= 10
    plan = [
        ('find', 'Find Next', 'find'),
        ('replace', 'Replace', 'replace'),
        ('find', 'Count', 'count'),
        ('replace', 'Replace All', 'all'),
    ]
    rng = random.Random(68914)
    rows = []
    with engines('response-' + sys.argv[1]) as (q, v):
        front = Frontend('cuda:0', ('direct',))
        audio = {}
        for _, _, name in plan:
            samples = read(ROOT / 'samples' / (name + '.wav'))
            signal = front.process(samples, 'direct')
            assert signal.executable
            audio[name] = (samples, signal)
        for i in range(rounds):
            for preset in ['large', 'dual']:
                group = out / (preset + str(i))
                group.mkdir()
                with workspace(group, preset, i) as (d, ed, panel, _):
                    events = queue.Queue()
                    with Controller(q, v, front, d, notify=events.put) as ctrl:
                        ctrl.video.latest(timeout=10)
                        for dest, label, name in plan:
                            row = dict(
                                i=len(rows),
                                layout=preset,
                                width_index=i,
                                dest=dest,
                                goal=label,
                                phase_ms=round(rng.random() * 100, 3),
                                hit=False,
                                pressed=False,
                                correct=False,
                            )
                            try:
                                one(row, ctrl, events, ed, panel, *audio[name])
                            except Exception as ex:
                                traceback.print_exc()
                                row['outcome'] = 'test error'
                                row['error'] = str(ex)[:200]
                            finally:
                                ctrl.stop('end of trial')
                            rows.append(row)
                            with (out / 'trials.jsonl').open('a', encoding='utf8') as f:
                                print(json.dumps(row, ensure_ascii=False), file=f)
                            print(row['i'], preset, label, row['outcome'], row.get('click_ms'), flush=True)
    ok = [r for r in rows if r['correct']]
    times = sorted(r['click_ms'] for r in ok)
    summary = dict(
        total=len(rows),
        correct=len(ok),
        pressed=sum(r['pressed'] for r in rows),
        errors=sum(r['outcome'] == 'test error' for r in rows),
        scope='private composite, scripted approvals',
        median_ms=statistics.median(times) if times else None,
        p95_ms=statistics.quantiles(times, n=100, method='inclusive')[94] if len(times) > 1 else None,
    )
    print(summary)
    (out / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), 'utf8')
    if summary['errors']:
        raise RuntimeError('See the failed trials')


if __name__ == '__main__':
    main()
