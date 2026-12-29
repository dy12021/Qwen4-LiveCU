"""Paired desktop-location diagnostic in a never-switched Windows desktop.

No click path is called. The same real client pixels are arranged on canvases of different
sizes. Windows' button rectangles are read ONLY for scoring. This is not an accuracy estimate
for arbitrary software or arbitrary monitor arrangements.
"""

import sys, json, random, statistics
from contextlib import nullcontext
from isolated import require_private

require_private()
from desktop_fixture import workspace
from editor import ROOT
from livecu.window import Frame, clock, Window
from livecu.desktop import Scene, Layer, inside
from livecu.video import observe
from livecu.engine import engines
from livecu.policy import Policy
from livecu.speech import Frontend, Signal
from livecu.pcm import read
from livecu.focus import verify_region
import numpy as np
import cv2


def main(tag, alternate=False, models=None):
    out = ROOT / 'results' / tag
    out.mkdir(exist_ok=False)
    rows = []
    with workspace(out, 'large', 2 if alternate else 0, alternate=alternate) as (desk, ed, panel, msg):
        sources = [w.capture('print') for w in (panel.w, msg.w)]
        descriptions = {
            'Find Next': 'Click the Find Next button',
            'Replace': 'Click the Replace button',
            'Replace All': 'Click the Replace All button',
            'Close': 'Click the Close button',
            'Yes': '点击提示框里的“是(Y)”按钮',
            'No': '点击提示框中的“否(N)”按钮',
            'Cancel': '点击提示框里的取消按钮',
        }
        wavs = [('find', 'Find Next'), ('replace', 'Replace'), ('all', 'Replace All')]
        if alternate:
            descriptions = {
                'Find Next': '点击 Find Next',
                'Close': 'Click the Close button',
                'Count': '点击 Count 按钮',
                'OK': '点击提示框的确定按钮',
                'Cancel': 'Click Cancel in the popup',
            }
            wavs = [('count', 'Count'), ('find', 'Find Next')]
            background = Window(ed.h, ed.p.pid).capture('print')
        scores = {}
        for label in descriptions:
            a = panel if label in panel.choices else msg
            a.score_setup(label)
            scores[label] = (int(a is msg), a.rect)
        with engines('desk-' + tag) if models is None else nullcontext(models) as (q, vision):
            front = Frontend('cuda:0', ('direct',))
            signals = [(key, Signal(None, 'text', text, 'target')) for key, text in descriptions.items()]
            for name, label in wavs:
                wav = ROOT / 'samples' / (name + '.wav')
                signal = front.process(read(wav), 'direct')
                assert signal.executable
                signals.append((label, signal))
            policy = Policy(q)
            random.Random(482).shuffle(signals)
            # Keep the original application geometry and never distort its pixels.
            sizes = [(1920, 1080), (2560, 1600), (3200, 2136), (3840, 1080)]
            if alternate:
                sizes = [(2048, 1280), (2736, 1824), (3440, 1440), (4480, 1440)]
            for job, (width, height) in enumerate(sizes):
                width = max(width, sum(f.rect[2] for f in sources) + 160)
                height = max(height, max(f.rect[3] for f in sources) + 135)
                for flip in (False, True):
                    offset = -(1920 if alternate and width >= 4480 else width // 2) if job == 3 else 0
                    monitors = (
                        ((0, 0, width + offset, height), (offset, 0, 0, height))
                        if offset
                        else ((0, 0, width, height),)
                    )
                    image = np.empty((height, width, 3), 'uint8')
                    image[:] = (63, 50, 42)
                    layers = []
                    placements = []
                    if alternate:
                        # A live editor toolbar and document replace part of the flat backdrop.
                        bh, bw = background.bgr.shape[:2]
                        top = max(0, (height - bh) // 2)
                        left = width - bw - 20 if flip else 12
                        assert 0 <= left < left + bw <= width and top + bh <= height
                        image[top : top + bh, left : left + bw] = background.bgr
                    for j, f in enumerate(sources):
                        w, h = f.rect[2:]
                        right = bool(j) != flip
                        l = width - w - 72 if right else 65
                        t = (height - h) // 2 + (-36 if j == 0 else 42)
                        if alternate:
                            t = (height - h) // (4 if right else 3) + 28
                        image[t : t + h, l : l + w] = f.bgr
                        layers.append(Layer(f.hwnd, f.pid, (l + offset, t, l + offset + w, t + h)))
                        placements.append((l, t))
                    if alternate:
                        layers.append(Layer(ed.h, ed.p.pid, (left + offset, top, left + offset + bw, top + bh)))
                    frame = Frame(
                        image,
                        clock(),
                        clock(),
                        (offset, 0, width, height),
                        0,
                        0,
                        Scene(monitors, tuple(layers)),
                    )
                    o = observe(vision, frame)
                    file = f'layout-{job}-{int(flip)}.png'
                    assert cv2.imwrite(str(out / file), image)
                    for label, signal in signals:
                        tag = policy.gate.new('location benchmark')
                        c = policy.predict(tag, o, signal)
                        v = verify_region(policy, vision, c)
                        policy.gate.cancel('no execution in benchmark')
                        k, (x, y, r, b) = scores[label]
                        l, t = placements[k]
                        bounds = [x + l, y + t, r + l, b + t]
                        hit = lambda pt: bool(pt is not None and inside(bounds, pt))
                        row = dict(
                            layout=file,
                            size=[width, height],
                            mirrored=flip,
                            label=label,
                            mode=signal.mode,
                            raw=c.answer.get('output'),
                            finish=c.answer.get('finish'),
                            original=c.point,
                            focused=v.point,
                            bounds=bounds,
                            before=hit(c.point),
                            after=hit(v.point),
                            tokens=o.anchor.n,
                            focus=v.answer.get('focus'),
                            decision_ms=c.ms,
                        )
                        rows.append(row)
                        with (out / 'trials.jsonl').open('a', encoding='utf8') as fh:
                            print(json.dumps(row, ensure_ascii=False), file=fh)
                    last = rows[-len(signals) :]
                    print(
                        file,
                        width,
                        height,
                        'full',
                        sum(r['before'] for r in last),
                        'local',
                        sum(r['after'] for r in last),
                        flush=True,
                    )
    summary = dict(
        bench='desktop_ground',
        variant='extra' if alternate else 'primary',
        scope='isolated mixed native client pixels, no execution',
        total=len(rows),
        before=sum(r['before'] for r in rows),
        after=sum(r['after'] for r in rows),
        fixed=sum(r['after'] and not r['before'] for r in rows),
        regressed=sum(r['before'] and not r['after'] for r in rows),
        no_proposal=sum(r['focused'] is None for r in rows),
        extra_ms_median=statistics.median(r['focus']['elapsed_ms'] if r['focus'] else 0 for r in rows),
    )
    (out / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), 'utf8')
    print('finished', summary)


if __name__ == '__main__':
    if sys.argv[2:] == ['both']:
        tag = sys.argv[1]
        for name in (tag, tag + 'Extra'):
            if (ROOT / 'results' / name).exists():
                raise FileExistsError(name)
        with engines('desk-' + tag) as pair:
            main(tag, False, pair)
            main(tag + 'Extra', True, pair)
    elif sys.argv[2:] in ([], ['extra']):
        main(sys.argv[1], bool(sys.argv[2:]))
    else:
        raise ValueError('Expected extra, both, or no option')
