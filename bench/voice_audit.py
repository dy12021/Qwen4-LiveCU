"""CPU acoustic regression. No screen, network, microphone or click.

Run from a checkout with locally prepared examples. Audio-CMN and the larger
WinRT development set are optional. To measure an old release on the very same
PCM, run this script in the new tree with --legacy-root pointing at a trusted
local checkout of that release (including its own models). No files are fetched.
"""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import sys
from collections import Counter, defaultdict

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.voice_samples import PHRASES, SPEAKERS, signal, join
from livecu.pcm import read, chunks, trim, FRAME, RATE

SAMPLES=['all','correction','count','find','longall','longfind','repeat','replace','reset','retract','stop','tabs','wait']


def as_pcm(x):
    return np.clip(np.rint(x * 32768),-32768,32767).astype('<i2')


def resample(path):
    import av
    with av.open(str(path)) as f:
        converter=av.AudioResampler(format='fltp',layout='mono',rate=RATE)
        rows=[y.to_ndarray().ravel().copy() for a in f.decode(audio=0) for y in converter.resample(a)]
        rows.extend(y.to_ndarray().ravel().copy() for y in converter.resample(None))
    return np.concatenate(rows).astype('f4')


def sources(args):
    if args.dialogue:
        from scripts.voice_dialogue import sources as dialogue
        yield from dialogue()
        return
    base=args.data_root
    for db,sigma in ((0,0),(-20,0),(-32,0),(-40,0),(-32,.0004)):
        for i,k in enumerate(SAMPLES):
            data=read(base/'samples'/(k+'.wav'))
            y=data*np.float32(10**(db/20))
            if sigma:
                y+=np.random.default_rng(419+i).normal(0,sigma,len(y)).astype('f4')
            group='samples'+str(db)+('noise' if sigma else '')
            yield group,k,('veto' if k in ('wait','stop','retract') else 'request'),y
    for speaker in SPEAKERS:
        for i,(kind,text) in enumerate(PHRASES):
            if kind=='fragment':continue
            group='spoken-'+('request' if i<12 else kind)
            yield group,f'{speaker}-{i:02d}',('request' if i<12 else 'veto'),signal(i,speaker)
        for gap in (140,360,560,620,780):
            yield 'resume',speaker+str(gap),'request',join(28,29,gap,speaker)
            if gap<=620:
                yield 'retraction',speaker+str(gap),'veto',join(31,30,gap,speaker)
    for k in range(10):
        rng=np.random.default_rng(73+k)
        t=np.arange(RATE*4)/RATE
        for label,n in (
            ('hiss',rng.normal(0,.002,len(t))),
            ('fan',.007*np.sin(t*2*np.pi*(50+2*k))+rng.normal(0,.001,len(t))),
            ('silence',np.zeros_like(t)),
            ('typing',rng.normal(0,.00045,len(t))),
        ):
            if label=='typing':
                for a in rng.integers(0,len(t)-700,size=9):
                    n[a:a+640]+=rng.normal(0,.08,640)*np.exp(-np.arange(640)/100)
            yield 'noise',f'{label}{k}','veto',n.astype('f4')
    if args.extended:
        folder=base/'data/mandarin'
        for name in ('index','negative'):
            meta=json.loads((folder/(name+'.json')).read_text('utf8'))
            for row in meta['rows'] if isinstance(meta,dict) else meta:
                g=row['group']
                yield 'human-'+g,name+str(row['id']),('request' if g=='command' else 'veto'),trim(resample(folder/row['file']),120,90)
        rows=json.loads((base/'data/independent-plan.json').read_text('utf8'))['utterances']
        for r in rows:
            goal='veto' if r['target'] in ('Stop','Other') else 'request'
            yield r['group'],str(r['id']),goal,trim(read(base/r['file']),120,90)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=('smart','free','direct'))
    sample=p.add_mutually_exclusive_group()
    sample.add_argument('--extended',action='store_true')
    sample.add_argument('--dialogue',action='store_true')
    p.add_argument('--legacy-root',type=Path)
    p.add_argument('--data-root',type=Path,default=ROOT)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    if args.legacy_root:
        if args.mode=='smart':raise ValueError('smart is new')
        # Use only a locally trusted checkout. Keep the common PCM reader
        # and input corpus anchored to the caller, not to the old tree.
        for name in list(sys.modules):
            if name=='livecu' or name.startswith('livecu.'):del sys.modules[name]
        sys.path.insert(0,str(args.legacy_root.resolve(strict=True)))
    from livecu.speech import Frontend, Segmenter
    if args.mode=='smart':
        from livecu.listening import SmartSegmenter
        Segmenter=SmartSegmenter
    if args.legacy_root:
        assert Path(sys.modules['livecu.speech'].__file__).resolve().is_relative_to(args.legacy_root.resolve())
    front=Frontend('cpu',(args.mode,))
    counters=defaultdict(Counter)
    args.out.parent.mkdir(exist_ok=True,parents=True)
    with args.out.open('x',encoding='utf8',newline='') as out:
        columns='group key expected pcm_sha256 starts finals requests stops other rejected vetoed_before_final'.split()
        writer=csv.DictWriter(out,fieldnames=columns)
        writer.writeheader()
        for idx,(group,key,expect,samples) in enumerate(sources(args)):
            starts=[]
            finals=[]
            cache={}
            def onset(t):
                starts.append(t)
                return len(starts)
            def received(prefix):
                if not prefix.final and (not prefix.stable or args.mode!='smart'):return
                if prefix.reason:
                    if prefix.final:finals.append(prefix.reason)
                    return
                if id(prefix.samples) in cache and cache[id(prefix.samples)][0] is prefix.samples:
                    item=cache[id(prefix.samples)][1]
                else:
                    item=front.process(prefix.samples,args.mode)
                    cache[id(prefix.samples)]=(prefix.samples,item)
                if prefix.final:
                    finals.append(item.decision)
                else:
                    seg.feedback(prefix,item.decision,item.preview)
            seg=Segmenter(onset,received,on_resume=onset)
            x=as_pcm(samples)
            # The model is evaluated synchronously on a frame clock. No wall
            # time claim: paced end-to-end timings are in voice_scene.py.
            stream=np.pad(x.astype('f4')/32768,(0,(seg.tail+6)*FRAME))
            for k,block in enumerate(chunks(stream)):
                seg.push(block,(k+1)*.02)
            counts=Counter(finals)
            row=dict(group=group,key=key,expected=expect,pcm_sha256=hashlib.sha256(x.tobytes()).hexdigest(),
                     starts=len(starts),finals=len(finals),requests=counts['target'],stops=counts['stop'],other=counts['other'],
                     rejected=len(finals)-counts['target']-counts['stop']-counts['other'],
                     vetoed_before_final=max(0,len(starts)-len(finals)))
            writer.writerow(row)
            stats=counters[group]
            stats.update(n=1,heard=bool(finals),split=len(finals)>1,
                         forwarded=bool(counts['target']),stop=bool(counts['stop']))
            if idx%100==0:out.flush();print(idx,flush=True)
    for g,c in counters.items():print(g,dict(c))


if __name__=='__main__':main()
