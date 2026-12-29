"""Offset test for a change of phase in background hum. No live device or desktop.

After the same spoken request, vary the delay before the interruption by one
20 ms packet. Keep the input worker's resampler, filter and VAD state across
the join. Only the initial command's endpoint is supplied as target feedback.
This isolates the acoustic onset callbacks without running the classifier or
the desktop model. All times here are offsets on the PCM sample clock.
"""
import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np

from voice_interrupt import probes
from livecu.speech import PCMInput
from livecu.listening import SmartSegmenter


def inputs():
    for row,lead,tail,probe,lo,hi in probes():
        if row['condition']!='hum':
            continue
        for n in range(52,112):
            parts = (lead, tail[:n], probe[:50])
            digest = hashlib.sha256()
            for data in parts:
                digest.update(data.tobytes())
            label = dict(i=row['i'],kind=row['kind'],n=n,probe_sha256=row['pcm_sha256'],
                         pcm_sha256=digest.hexdigest())
            yield label,parts,lo


def shift_hum(packets,hz,phase,amp):
    # The baseline synthetic hum uses 60 Hz and peak amplitude .006.
    # Replace it on both channels, preserving the original polarity and hiss.
    t=np.arange(packets.size//2)*(2*np.pi/48000)
    delta=amp*np.sin(t*hz+phase)-.006*np.sin(t*60)
    y=np.clip(np.rint(packets[:,:,0].reshape(-1)+delta*32768),-32767,32767).astype('<i2')
    return np.stack((y,-y),axis=1).reshape(-1,960,2)


def variants(series):
    if series=='mains':
        frequencies=(49.8,50.,59.7,60.2)
        peaks=(.0035,.009)
        delays=(59,64,71,78,85,99)
    else:
        frequencies=(49.5,50.,50.4,59.8,60.,60.35)
        peaks=(.0028,.005,.0085,.011)
        delays=(56,63,73,78,85)
    for row,lead,tail,probe,lo,hi in probes():
        if row['condition']!='hum':
            continue
        for hz in frequencies:
            for amp in peaks:
                for n in delays:
                    seed=(500+n if series=='mains' else 10583+2*n)+row['i']+int(hz*100)
                    phase,shift=np.random.default_rng(seed).uniform(0,2*np.pi,size=2)
                    # Hum is continuous up to the cut-in, then the phase jumps.
                    parts=(shift_hum(lead,hz,phase,amp),
                           shift_hum(tail[:n],hz,phase+2*np.pi*hz*.02*len(lead),amp),
                           shift_hum(probe[:50],hz,shift,amp))
                    digest=hashlib.sha256()
                    for part in parts:
                        digest.update(part.tobytes())
                    yield dict(i=row['i'],kind=row['kind'],hz=hz,amp=amp,n=n,
                               pcm_sha256=digest.hexdigest()),parts,lo


def measure(parts,lo):
    events=[]
    def begin(t):
        events.append(t)
        return 1
    def prefix(p):
        if p.stable and p.ready<0:
            seg.feedback(p,'target')
    seg=SmartSegmenter(begin,prefix,on_activity=events.append)
    bridge=PCMInput(48000,2)
    for data in parts[:2]:
        for packet in data:
            for x in bridge.blocks(packet.tobytes()):
                seg.push(x,-1000)
    assert seg.tag is None, 'Prior command still active'
    events.clear()
    for i,packet in enumerate(parts[2]):
        for x in bridge.blocks(packet.tobytes()):
            ms=round((i+1)*20-(lo or 0)/16,3)
            seg.push(x,ms)
    return events


def describe(label,events):
    return dict(label,first_ms=events[0] if events else '',
                speech_ms=next((t for t in events if t>=0 and label['kind']=='stop'),''))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--series',choices=['offsets','mains','extended'],default='offsets')
    args=parser.parse_args()
    source=inputs() if args.series=='offsets' else variants(args.series)
    cases=[describe(label,measure(parts,lo)) for label,parts,lo in source]
    with args.out.open('x',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(cases[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(cases)
    print('Probes',len(cases),'early or noise activity',
          sum(r['first_ms']!='' and (r['kind']!='stop' or r['first_ms']<0) for r in cases),
          'missed speech',sum(r['kind']=='stop' and r['speech_ms']=='' for r in cases))


if __name__=='__main__':
    main()
