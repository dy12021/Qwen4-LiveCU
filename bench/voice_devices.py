"""Offline sample-rate and channel compatibility, using the three trial utterances.

Supply --out with a new CSV path. Requires SciPy and the trial samples. No
PortAudio, microphone, screen, GPU or timing claims. Simulated callback lengths
are deliberately short and uneven. Each case starts a new virtual device.
"""
import argparse
import csv
import hashlib
import math
from pathlib import Path
import sys

import numpy as np
from scipy.signal import resample_poly

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from livecu.listening import SmartSegmenter
from livecu.pcm import RATE
from livecu.speech import PCMInput
from voice_test import Captions, sample


def sources():
    for i in range(3):
        original = np.pad(sample(i), (0, round(RATE*1.56)))
        for rate in (8000,16000,44100,48000,96000,192000):
            div = math.gcd(RATE,rate)
            z = resample_poly(original,rate//div,RATE//div)
            a = np.clip(np.rint(z*32768),-32767,32767).astype('<i2')
            zero = np.zeros_like(a)
            for layout,channels in (('mono',(a,)),('stereo',(a,a)),('left',(a,zero)),
                                    ('right',(zero,a)),('inverted',(a,-a))):
                yield i,rate,layout,np.stack(channels,axis=1)


def check(head,rate,sound):
    bridge = PCMInput(rate, sound.shape[1])
    rows = []
    count = frames = 0
    def begin(t):
        nonlocal count
        count += 1
        return count
    def record(p):
        if not (p.final or p.stable):
            return
        s = head.process(p.samples,'smart')
        verdict = p.reason or s.decision
        if p.final:
            rows.append((verdict,s.preview))
        else:
            seg.feedback(p,verdict,s.preview)
    seg = SmartSegmenter(begin,record)
    # Vary the buffer length across the whole stream. No flush between callbacks.
    start = step = 0
    while start<len(sound):
        n = max(32,round(rate*(.005,.013,.023,.011,.031,.017)[step%6])+step%7-3)
        for x in bridge.blocks(sound[start:start+n].tobytes()):
            frames += 1
            seg.push(x,frames*.02)
        start += n
        step += 1
    return rows,step,frames


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    head = Captions()
    results = []
    for i,rate,layout,sound in sources():
        rows,packets,frames = check(head,rate,sound)
        expected = 'stop' if i==2 else 'target'
        result = ' '.join(x for x,_ in rows)
        results.append(dict(i=i,rate=rate,layout=layout,pcm_sha256=hashlib.sha256(sound.tobytes()).hexdigest(),
                            packets=packets,frames=frames,expected=expected,verdict=result,
                            heard=' / '.join(x for _,x in rows)))
        if result!=expected:
            print('Unexpected decision',i,rate,layout,rows)
    assert 'pyaudio' not in sys.modules and 'torch' not in sys.modules
    with args.out.open('x',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(results[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(results)
    print('Cases',len(results),'single expected decision',sum(r['expected']==r['verdict'] for r in results),
          'withdrawals misrouted',sum('target' in r['verdict'] and r['expected']=='stop' for r in results))


if __name__=='__main__':
    main()
