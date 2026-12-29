"""Paired CPU replay under simulated room acoustics. No microphone, clicks or network.

Run with the complete local speech stack after voice_continuous.py --prepare.
The 4 continuous synthetic streams are development data. The additional 263
Audio-CMN recordings use a separate acoustic profile. Outcomes are per input
on a sample clock, not timings or labels from the model.
"""
import argparse
import csv
import hashlib
import json
import re
from pathlib import Path
import sys

import numpy as np
from scipy import signal

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bench.voice_audit import as_pcm, resample
from bench.voice_continuous import CASES, HOME, clips
from livecu.pcm import FRAME, RATE, read, extent, trim, chunks
from livecu.listening import SmartSegmenter
from livecu.speech import Frontend

CONDITIONS = ('room', 'hum', 'air', 'hiss')


def synthetic(case, timed=False):
    for i, (kind, voice, db, left, gap, right) in enumerate(CASES):
        original = [trim(read(HOME / r['file']), 120, 90) for r in clips(i)]
        if original:
            x = original[0]
            if right:
                b = original[1]
                x = np.r_[x[:extent(x)[1]], np.zeros(gap * 16), b[extent(b)[0]:]]
        else:
            x = np.zeros(RATE * 2)
        end = extent(x)[1]
        x = np.pad(x, (0, FRAME * (-(-len(x) // FRAME) + 90) - len(x)))
        rng = np.random.default_rng(732811 + i)
        t = np.arange(len(x)) / RATE
        # Simple early reflections and a decaying tail, not a measured room.
        k = np.zeros(int(.4 * RATE))
        k[0] = 1.
        k[[218, 541, 948, 1161, 1594]] = [.29, -.24, .17, .10, -.08]
        k += rng.normal(0, .019, len(k)) * np.exp(-np.arange(len(k)) / 800)
        x = signal.fftconvolve(x, k)[:len(x)] * 10.**(db / 20)
        n = rng.normal(0, .0004, len(x))
        phase = rng.random() * 6.28
        w = 2 * np.pi * (50, 60)[i % 2] * t + phase
        rumble = np.sin(w) + .09 * np.sin(2*w) - .04 * np.cos(3*w)
        wind = signal.sosfilt(signal.butter(2, 140, fs=RATE, btype='low', output='sos'),
                              rng.normal(0, .018, len(x)))
        if case == 'hum':
            n += .005 * rumble
        elif case == 'air':
            n += .003 * rumble + wind
        elif case == 'hiss':
            n += rng.normal(0, .0028, len(x))
        else:
            assert case == 'room'
            n += .00035 * rumble
        row = dict(case=case, i=i, kind=kind, voice=voice, db=db, text=left + right)
        if timed:
            row.update(end=end, gap=gap)
        yield row, as_pcm(x + n)


def recorded(root):
    """Vary mains frequency, level and reverberation independently of the word."""
    base = root / 'data' / 'mandarin'
    data = []
    for name in ('index', 'negative'):
        meta = json.loads((base / (name + '.json')).read_text('utf8'))
        data.extend(meta['rows'] if isinstance(meta, dict) else meta)
    assert len(data) == 263
    rng = np.random.default_rng(421012)
    rng.shuffle(data)
    for i, r in enumerate(data):
        assert re.fullmatch(r'(?:hsk|negative)-\d{3}\.mp3', r['file'])
        path = base / r['file']
        content = path.read_bytes()
        assert hashlib.sha1(b'blob ' + str(len(content)).encode() + b'\0' + content).hexdigest() == r['git']
        x = trim(resample(path), 120, 90)
        x = np.pad(x, (FRAME * 19, FRAME * (-(-len(x) // FRAME) + 90) - len(x)))
        db = (-18, -26, -32, -36)[i % 4]
        k = np.zeros(4800)
        k[0] = 1.
        k[[123, 411, 879, 1027, 1343]] = [.21, .18, -.15, -.13, .06]
        k += rng.normal(0, .012, len(k)) * np.exp(-np.arange(len(k)) / 720)
        y = signal.fftconvolve(x, k)[:len(x)] * 10.**(db / 20)
        f = (50, 60)[(i // 4) % 2] + rng.uniform(-.65, .65)
        w = 2 * np.pi * f * np.arange(len(x)) / RATE + rng.uniform(0, 2*np.pi)
        y += rng.uniform(.002, .007) * (np.sin(w) - .12 * np.sin(2*w) + .05 * np.cos(3*w))
        y += rng.normal(0, .00033, len(x))
        kind = 'ask' if r['group'] == 'command' else 'hold'
        yield dict(case='cmn', i=i, kind=kind, voice='CMN', db=db, text=r['text']), as_pcm(y)


def evaluate(front, stream, enabled):
    outcomes = [[] for _ in stream]
    threshold = np.cumsum([len(x) for _, x in stream])
    tag = 0
    cached = None

    def start(_):
        nonlocal tag
        tag += 1
        return tag

    def received(p):
        nonlocal cached
        if not (p.stable or p.final):
            return
        if p.reason:
            heard, verdict = '', p.reason.replace(' ', '_')
        elif cached and cached[0] == p.tag and cached[1] is p.samples:
            heard, verdict = cached[2:]
        else:
            s = front.process(p.samples, 'smart')
            heard, verdict = s.preview, s.decision
        if p.final:
            outcomes[np.searchsorted(threshold, p.onset)].append((heard, verdict))
            cached = None
        else:
            cached = p.tag, p.samples, heard, verdict
            seg.feedback(p, verdict, heard)

    seg = SmartSegmenter(start, received, on_resume=start, room_filter=enabled)
    sample = 0
    for _, x in stream:
        assert len(x) % FRAME == 0
        for a in chunks(x.astype('f4') / 32768.):
            sample += FRAME
            seg.push(a, sample)
    # No reset at the joins, no artificial end marker.
    for (row, x), events in zip(stream, outcomes):
        yield dict(row, filtered=int(enabled), pcm_sha256=hashlib.sha256(x.tobytes()).hexdigest(),
                   heard=' / '.join(item[0] for item in events),
                   decisions=' '.join(item[1] for item in events))


def main():
    if not __debug__:
        raise RuntimeError('Use Python without -O')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, default=ROOT)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--case', choices=CONDITIONS + ('cmn',))
    args = parser.parse_args()
    front = Frontend('cpu', ('smart',))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('x', encoding='utf8', newline='') as f:
        fields = 'case i kind voice db text filtered pcm_sha256 heard decisions'.split()
        writer = csv.DictWriter(f, fields, lineterminator='\n')
        writer.writeheader()
        for case in ([args.case] if args.case else ('cmn',) + CONDITIONS):
            stream = list(recorded(args.data_root) if case == 'cmn' else synthetic(case))
            for enabled in (False, True):
                rows = list(evaluate(front, stream, enabled))
                writer.writerows(rows)
                f.flush()
                ok = sum(r['decisions'] == 'target' and r['kind'] == 'ask' for r in rows)
                false = sum('target' in r['decisions'] and r['kind'] != 'ask' for r in rows)
                print(case, 'filter', enabled, len(rows), 'forwarded', ok, 'false', false, flush=True)


if __name__ == '__main__':
    main()
