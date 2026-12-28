"""Matched first command, varying the inserted silence before the same stop command.
Runs only on a named private desktop. The main screen and audio devices are never opened.
"""

from isolated import require_private

require_private()
import hashlib, json, random, sys, threading, time
import numpy as np
from film_take import Take
from live_run import (
    Controller,
    Editor,
    Panel,
    Frontend,
    Window,
    engines,
    send,
    gui,
    con,
    isolated_only,
    dpi,
    hit,
    clock,
)
from livecu.pcm import RATE, ROOT, read, extent, trim

PAUSES = (560, 600, 640, 660, 680, 700, 720, 760, 800, 900, 1000, None)
SEED = 4379


def sounds():
    # Keep the exact 560 ms demo, including its first and last sample. Change only the zero-filled interval.
    a, b = (read(ROOT / 'data/examples_Yaoyao' / f'{k}.wav') for k in ('longall', 'wait'))
    cut = extent(a)[1]
    source = np.concatenate((a[:cut], np.zeros(560 * 16, 'f4'), b[extent(b)[0] :]))
    x = trim(source, 120, 90)
    if not np.array_equal(x, read(ROOT / 'samples/retract.wav')):
        raise ValueError('Run scripts/make_samples.py with the default Yaoyao voice')
    end = cut - max(0, extent(source)[0] - 120 * 16)
    assert end > 0 and x[end - 1] and x[end + 560 * 16] and not x[end : end + 560 * 16].any()
    return x[:end], x[end + 560 * 16 :]


def play(q, v, front, editor, doc, rep, gap, parts):
    first, second = parts
    if gap is None:
        x = np.concatenate((first, np.zeros(round(0.09 * RATE), 'f4')))
    else:
        x = np.concatenate((first, np.zeros(gap * 16, 'f4'), second))
    key = f'r{rep:02d}_' + (str(gap) if gap else 'control')
    with Panel(editor, 'replace', 0) as b:
        assert b.w.owner == editor.p.pid and editor.length() == 121
        trace = []

        def capture():
            return [b.w.capture('blt').bgr, doc.capture('blt').bgr[:180, :800].copy()]

        with Controller(q, v, front, b.w, notify=trace.append, autocheck=isolated_only) as s:
            s.video.latest(5)
            b.score_setup('Replace All')
            time.sleep(0.35)
            take = Take(key, capture)

            def pause(seconds):
                until = clock() + seconds
                while clock() < until:
                    take.capture()
                    time.sleep(0.003)

            pause(0.76)
            start = []
            errors = []

            def push():
                try:
                    t = clock()
                    start.append(t)
                    s.replay(x)
                except Exception as err:
                    errors.append(err)

            worker = threading.Thread(target=push, daemon=True)
            worker.start()
            while worker.is_alive():
                take.capture()
                worker.join(0.003)
                if clock() - take.start > 15:
                    raise TimeoutError(key)
            if errors:
                raise errors[0]
            take.sound(x, start[0], '你帮我点一下替换全部' + (' … 停一下' if gap is not None else ''))
            pause(1.0)
            events = [e for e in trace if e['time'] >= start[0]]

            def subset(kind):
                return [e for e in events if e['event'] == kind]

            end = start[0] + len(first) / RATE
            clicks = subset('clicked')
            assessment = b.score()
            effect = bool(assessment['effect'] and editor.length() == 129)
            direct = (
                len(clicks) == 1
                and clicks[0]['mouse']['child'] == b.goal
                and hit(b.rect, clicks[0]['mouse']['at'])
            )
            unchanged = (
                editor.length() == 121
                and editor.selected() == b.initial['selection']
                and bool(gui.IsWindowVisible(b.w.hwnd))
            )
            valid_stop = not clicks and unchanged and bool(subset('declined')) and not subset('fault')
            status = 'applied' if direct and effect else 'withheld' if valid_stop else 'check'

            def ms(a):
                return round(1000 * (a - end), 3)

            def first_after(kind):
                return next((ms(e['time']) for e in subset(kind) if e['time'] > end), None)

            row = dict(
                id=key,
                block=rep,
                gap_ms=gap,
                status=status,
                clicks=len(clicks),
                document_bytes=editor.length(),
                tentative=bool(subset('tentative')),
                resumed=any(e.get('resumed') for e in subset('onset')),
                declined=bool(subset('declined')),
                faults=len(subset('fault')),
                stop_onset_ms=first_after('onset'),
                release_ms=ms(clicks[0]['mouse']['returned']) if clicks else None,
                first_end_s=round(end - take.start, 7),
                sha256_pcm=hashlib.sha256(np.rint(x * 32768).astype('<i2').tobytes()).hexdigest(),
            )
            take.finish(trace, row)
            return row


def main():
    tag = sys.argv[1]
    blocks = 5 if len(sys.argv) == 2 else int(sys.argv[2])
    assert 1 <= blocks <= 30 and tag.replace('_', '').isalnum()
    target = ROOT / 'results' / (tag + '.json')
    assert not target.exists()
    rng = random.Random(SEED)
    rows = []
    parts = sounds()
    plan = []
    for rep in range(1, blocks + 1):
        order = list(PAUSES)
        rng.shuffle(order)
        plan.extend((rep, gap) for gap in order)
    info = dict(
        seed=SEED,
        plan=plan,
        blocks=blocks,
        first_samples=len(parts[0]),
        second_samples=len(parts[1]),
        rows=rows,
    )

    def save():
        target.write_text(json.dumps(info, ensure_ascii=False, indent=1) + '\n', 'utf8')

    save()
    dpi()
    with engines(tag) as (q, v), Editor() as ed:
        front = Frontend('cuda:0', ('direct',))
        send(ed.sci, 2630, 0, 0)
        send(ed.sci, 2373, 5, 0)
        gui.RedrawWindow(ed.sci, None, None, con.RDW_INVALIDATE | con.RDW_UPDATENOW | con.RDW_ALLCHILDREN)
        doc = Window(ed.sci, ed.p.pid)
        for rep, gap in plan:
            row = play(q, v, front, ed, doc, rep, gap, parts)
            rows.append(row)
            save()
            print(
                'done',
                len(rows),
                len(plan),
                row['id'],
                row['status'],
                row['clicks'],
                row['document_bytes'],
                row['release_ms'],
                flush=True,
            )
            if row['faults']:
                raise RuntimeError('A controller fault occurred; inspect the saved events')
    print('finished', len(rows), 'trials', sum(r['status'] == 'check' for r in rows), 'need review')


if __name__ == '__main__':
    main()
