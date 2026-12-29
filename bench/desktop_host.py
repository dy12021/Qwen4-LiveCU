"""QA-only Python entry point. No access to the input desktop, real cursor or microphone."""

from pathlib import Path
import sys, os, json, time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from isolated import require_private

require_private()
from desktop_fixture import PrivateDesktop
import app, capsule_host


def forbidden(*args, **kwargs):
    raise AssertionError('Physical microphone prohibited in the fixture')


app.Desktop = PrivateDesktop
app.Microphone = forbidden
source = app.Controller._event
pixels_match = app.same_pixels
target_valid = PrivateDesktop.valid_target


def check_pixels(old, new, point):
    same = pixels_match(old, new, point)
    if not same:
        import cv2

        require_private()
        folder = Path(os.environ['LIVE_TEST_LAYOUT']).parent
        n = time.monotonic_ns()
        x, y = point
        for name, frame in [('old', old), ('new', new)]:
            crop = frame.bgr[max(y - 80, 0) : y + 81, max(x - 150, 0) : x + 151]
            if crop.size:
                cv2.imwrite(str(folder / f'veto-{n}-{name}.png'), crop)
    return same


def check_binding(desk, frame, point, target):
    match = target_valid(desk, frame, point, target)
    if not match:
        require_private()
        (Path(os.environ['LIVE_TEST_LAYOUT']).parent / 'binding-veto').touch()
    return match


app.same_pixels = check_pixels
PrivateDesktop.valid_target = check_binding


def trace(self, name, **fields):
    if self.desktop and name in (
        'onset',
        'speech',
        'prediction',
        'preview',
        'uncover',
        'clicked',
        'blocked',
        'declined',
        'stop',
        'fault',
    ):
        now = time.perf_counter()
        brief = {
            k: fields[k]
            for k in (
                'tag',
                'point',
                'screen',
                'serial',
                'key',
                'final',
                'last_voice',
                'stable',
                'reused_partial',
                'reason',
                'manual',
                'message',
            )
            if k in fields
        }
        if name == 'prediction':
            item = fields['trace']
            brief.update(
                {k: item.get(k) for k in ('point', 'focus', 'decision_ms', 'prior_turns', 'current_tokens')}
            )
        path = Path(os.environ['LIVE_TEST_LAYOUT']).parent / 'events.jsonl'
        with path.open('a', encoding='utf8') as f:
            print(json.dumps(dict(time=now, event=name, **brief), ensure_ascii=False), file=f)
    source(self, name, **fields)


app.Controller._event = trace
if __name__ == '__main__':
    capsule_host.main()
