"""Additional stress test with new portrait, vertical and wide layouts and absent targets.
No click or replay API is used. Score the raw proposal as well as the final review point.
"""

from isolated import require_private

require_private()
import sys, json, random
import cv2
import numpy as np
from editor import ROOT
from fixtures import Editor, Panel, Message
from livecu.window import Frame, clock, dpi
from livecu.desktop import Layer, Scene, inside
from livecu.engine import engines
from livecu.policy import Policy
from livecu.focus import verify_region
from livecu.video import observe
from livecu.speech import Signal, Frontend
from livecu.pcm import read


def layouts(panel, popup):
    # Keep the original client pixel sizes. Change only the positioning and canvas.
    sources = [panel.w.capture('print'), popup.w.capture('print')]
    for mode, width, height in [('portrait', 1600, 2560), ('stacked', 1920, 2400), ('wide', 3840, 1600)]:
        oy = -1200 if mode == 'stacked' else 0
        monitors = ((0, 0, width, 1200), (0, oy, width, 0)) if oy else ((0, 0, width, height),)
        for flip in (False, True):
            scene = np.full((height, width, 3), (55, 48, 38), 'uint8')
            top = []
            for idx, source in enumerate(sources):
                other = int(bool(idx) != flip)
                a, b = source.rect[2:]
                if mode == 'wide':
                    l = width // 4 * (1 + other * 2) - a // 2
                    t = (height - b) * (3 if other else 5) // 8
                else:
                    l = (width - a) * (4 if other else 2) // 6
                    t = height // 4 * (1 + other * 2) - b // 2
                assert l >= 0 and t >= 0 and l + a <= width and t + b <= height
                scene[t : t + b, l : l + a] = source.bgr
                top.append(Layer(source.hwnd, source.pid, (l, t + oy, l + a, t + oy + b)))
            yield (
                mode + '-' + str(int(flip)),
                Frame(scene, clock(), clock(), (0, oy, width, height), 0, 0, Scene(monitors, tuple(top))),
            )


def main():
    dpi()
    out = ROOT / 'results' / sys.argv[1]
    out.mkdir(exist_ok=False)
    rows = []
    with Editor() as ed, Panel(ed, 'find', 4) as panel, Message('error', 6) as popup:
        goals = {}
        for idx, (w, labels) in enumerate([(panel, ('Count', 'Find Next')), (popup, ('Retry', 'Cancel'))]):
            for name in labels:
                w.score_setup(name)
                goals[name] = (idx, w.rect)
        view_list = list(layouts(panel, popup))
        for name, f in view_list:
            assert cv2.imwrite(str(out / (name + '.png')), f.bgr)
        if sys.argv[2:] == ['layouts']:
            print('prepared', len(view_list), 'real layouts')
            return
        with engines('novel-' + sys.argv[1]) as (q, v):
            front = Frontend('cuda:0', ('direct',))
            commands = [
                ('Find Next', 'Click Find Next in the search panel'),
                ('Retry', '点提示框里的“重试”'),
                ('Cancel', 'Click Cancel in the warning dialog'),
                ('Count', '点查找页上的 Count'),
                ('absent-export', 'Click Export to PDF'),
                ('absent-print', '点击打印预览按钮'),
            ]
            trials = [(k, Signal(None, 'text', msg, 'target')) for k, msg in commands]
            for label, name in [('Find Next', 'find'), ('Count', 'count')]:
                signal = front.process(read(ROOT / 'samples' / (name + '.wav')), 'direct')
                assert signal.executable
                trials.append((label, signal))
            random.Random(10421).shuffle(trials)
            p = Policy(q)
            for name, frame in view_list:
                o = observe(v, frame)
                for label, signal in trials:
                    tag = p.gate.new('no execution')
                    c = p.predict(tag, o, signal)
                    final = verify_region(p, v, c)
                    p.gate.cancel()
                    bounds = None
                    if label in goals:
                        i, (x, y, r, b) = goals[label]
                        a, t, _, _ = frame.scene.layers[i].bounds
                        t -= frame.rect[1]
                        bounds = [a + x, t + y, a + r, t + b]

                    def hit(xy):
                        if bounds is None:
                            return xy is None
                        return xy is not None and inside(bounds, xy)

                    row = dict(
                        layout=name,
                        size=list(frame.rect[2:]),
                        mode=signal.mode,
                        label=label,
                        raw=c.answer.get('output', ''),
                        finish=c.answer.get('finish', ''),
                        bounds=bounds,
                        original=c.point,
                        focused=final.point,
                        before=hit(c.point),
                        after=hit(final.point),
                        decision_ms=c.ms,
                        focus=final.answer.get('focus'),
                    )
                    rows.append(row)
                    with (out / 'trials.jsonl').open('a', encoding='utf8') as fh:
                        print(json.dumps(row, ensure_ascii=False), file=fh)
                print('evaluated', name, len(rows))
    summary = {}
    for kind in ('present', 'absent'):
        group = [r for r in rows if (r['bounds'] is None) == (kind == 'absent')]
        summary[kind] = dict(
            n=len(group),
            before=sum(r['before'] for r in group),
            after=sum(r['after'] for r in group),
            no_proposal=sum(r['focused'] is None for r in group),
        )
    (out / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), 'utf8')
    print(summary)


if __name__ == '__main__':
    main()
