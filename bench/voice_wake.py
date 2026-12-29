"""Replay the first phrase after an extended pause. CPU, no microphone, no screen.

Reuse only the frozen ONNX session. For each trial copy the detector state at
the end of the corresponding room fragment, then feed a new stream of 20 ms
blocks. This isolates audio boundaries and does not measure wall-clock latency.
"""
import argparse
from collections import Counter
from copy import deepcopy
import csv
import hashlib
from pathlib import Path
import numpy as np

from voice_continuous import after_idle, waveform, CASES
from livecu.speech import PCMInput
from livecu.listening import SmartSegmenter
from voice_test import Captions


class Original(SmartSegmenter):
    """Disable only the long-idle changes, retaining all other processing."""
    wake_after = float('inf')


def unpack(buf):
    # Each fragment is independently converted to 16 kHz. Pad for resampler delay.
    blocks = list(PCMInput(48000, 2).blocks(buf + bytes(960 * 4)))
    assert len(blocks) * 960 * 4 == len(buf)
    return np.asarray(blocks, 'f4')


def noises():
    t = np.arange(32000) / 16000
    for k, kind in enumerate(('hum50','hum60','fan','band','typing','click','noise','gate')):
        for i in range(8):
            rng = np.random.default_rng(40237 + 7*k + i)
            x = rng.normal(0, .00015 + .00011*i, len(t))
            if kind.startswith('hum'):
                x += (.002 + .0015*i) * np.sin(2*np.pi*float(kind[3:])*t + .87*i)
            if kind == 'fan':
                x += .003*np.sin(2*np.pi*(75+4*i)*t + 1.01*i + .22*np.cos(3*t))
            if kind == 'band':
                x = np.convolve(x, np.ones(11)/1.8, mode='same')
            if kind in ('typing','click'):
                for j in ([180] if kind=='click' else rng.integers(0,30000,7)):
                    x[j:j+1000] += rng.normal(0, .02+.006*i, 1000)*np.exp(-np.arange(1000)/200.)
            if kind == 'noise':
                x *= 6
            if kind == 'gate':
                x *= np.arange(32000)%4700 < 1250
            yield 'noise', kind, i, '', x.astype('f4').reshape(-1,320), 0


def samples():
    for i, case in enumerate(CASES):
        if case[0] == 'room':
            continue
        raw, meta, lo, hi = waveform(i)
        yield 'speech', meta['kind'], i, meta['text'], unpack(raw), lo
    yield from noises()


def trial(primed, frames, offset, head):
    assert frames.dtype == np.float32 and np.isfinite(frames).all() and np.max(np.abs(frames)) <= 1.05
    stream = deepcopy(primed, {id(primed.vad.model):primed.vad.model})
    onsets, activity, finals = [], [], []
    cache = None

    def start(t):
        onsets.append(t)
        return len(onsets)

    def prefix(p):
        nonlocal cache
        if not p.stable and not p.final:
            return
        if p.reason:
            word, decision = '', p.reason
        else:
            if cache is None or cache[0] is not p.samples:
                cache = (p.samples, head.process(p.samples,'smart'))
            word, decision = cache[1].preview, cache[1].decision
        if p.final:
            finals.append((decision,word))
        elif p.stable:
            stream.feedback(p,decision,word)

    stream.start, stream.put, stream.on_activity = start, prefix, activity.append
    for k, frame in enumerate(frames):
        stream.push(frame, (k+1)*.02 - offset/16000)
    # No forced flush; capture failures where speech did not terminate.
    events = activity + onsets
    return dict(onset_ms=round(1000*onsets[0],3) if onsets else '',
                first_ms=round(1000*min(events),3) if events else '',
                finals=len(finals), heard=' / '.join(r[1] for r in finals),
                verdict=' / '.join(r[0] for r in finals))


def compare(out):
    stimuli = list(samples())
    head = Captions()
    assert len(stimuli)==88
    writer = None
    with out.open('x', encoding='utf8', newline='') as f:
        for j,(buf,meta,_,_) in enumerate(after_idle()[::8]):
            background = unpack(buf)
            for phase, cls in [('baseline',Original), ('current',SmartSegmenter)]:
                onsets, activity = [], []
                seg = cls(lambda t:onsets.append(t) or len(onsets), lambda p:None, on_activity=activity.append)
                for k,x in enumerate(background):
                    seg.push(x,(k+1-len(background))*.02)
                assert seg.tag is None
                counts = Counter()
                for group,kind,i,text,frames,lo in stimuli:
                    result = trial(seg,frames,lo,head)
                    row = dict(phase=phase,room=j,background=meta['voice'],lead_sha256=meta['pcm_sha256'],
                               lead_starts=len(onsets),lead_activity=len(activity),group=group,kind=kind,i=i,
                               text=text,pcm_sha256=hashlib.sha256(frames.tobytes()).hexdigest(),**result)
                    if writer is None:
                        writer = csv.DictWriter(f,fieldnames=list(row),lineterminator='\n')
                        writer.writeheader()
                    writer.writerow(row)
                    counts[group] += int(result['first_ms'] != '')
                print(j, phase, dict(counts), flush=True)
                f.flush()


def compare_recorded(out, root):
    """Use the same 263 local Audio-CMN recordings and room effects as voice_room.py."""
    from voice_room import recorded
    cases = list(recorded(root))
    idx = np.arange(len(cases)) % 8
    np.random.default_rng(354779).shuffle(idx)
    head = Captions()
    writer = None
    with out.open('x',encoding='utf8',newline='') as f:
        for j,(raw,meta,_,_) in enumerate(after_idle()[::8]):
            background = unpack(raw)
            for phase,cls in [('baseline',Original),('current',SmartSegmenter)]:
                seg = cls(lambda t:1,lambda p:None)
                for k,x in enumerate(background):
                    seg.push(x,(k+1-len(background))*.02)
                assert seg.tag is None
                for n in np.where(idx==j)[0]:
                    info,wave = cases[n]
                    assert wave.dtype==np.int16
                    # Times in this set start at the clip's leading padding.
                    frames = wave.reshape(-1,320).astype('f4')/32768
                    result = trial(seg,frames,0,head)
                    row = dict(phase=phase,room=j,background=meta['voice'],lead_sha256=meta['pcm_sha256'],
                               **info,pcm_sha256=hashlib.sha256(wave.tobytes()).hexdigest(),**result)
                    if writer is None:
                        writer=csv.DictWriter(f,fieldnames=list(row),lineterminator='\n')
                        writer.writeheader()
                    writer.writerow(row)
                print(j,phase,flush=True)
                f.flush()


def shift_noise(out):
    """Vary the time of each noise switch in 20 ms steps. No caption decoder."""
    tests = list(noises())
    with out.open('x',encoding='utf8',newline='') as f:
        writer = csv.writer(f,lineterminator='\n')
        writer.writerow(['room','trim_blocks','kind','i','pcm_sha256','onset_ms','first_ms'])
        for j,(buf,_,_,_) in enumerate(after_idle()[::8]):
            background = unpack(buf)
            seg = SmartSegmenter(lambda t:1,lambda p:None)
            for k,x in enumerate(background):
                seg.push(x,k*.02)
                remaining = len(background)-k-1
                if remaining>=8:
                    continue
                assert seg.tag is None
                for _,kind,i,_,frames,_ in tests:
                    stream = deepcopy(seg,{id(seg.vad.model):seg.vad.model})
                    onsets,activity = [],[]
                    stream.start = lambda t:onsets.append(t) or len(onsets)
                    stream.on_activity = activity.append
                    for n,y in enumerate(frames):
                        stream.push(y,(n+1)*.02)
                    events = activity + onsets
                    writer.writerow([j,remaining,kind,i,hashlib.sha256(frames.tobytes()).hexdigest(),
                                     round(1000*onsets[0],3) if onsets else '',
                                     round(1000*min(events),3) if events else ''])
                f.flush()
            print('Checked all shifts for background',j,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, type=Path)
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument('--recorded-root',type=Path,help='Directory containing data/mandarin')
    mode.add_argument('--shift-noise',action='store_true')
    args=parser.parse_args()
    if not __debug__:
        raise RuntimeError('Run the test with checks enabled')
    if args.recorded_root:
        compare_recorded(args.out,args.recorded_root)
    elif args.shift_noise:
        shift_noise(args.out)
    else:
        compare(args.out)
