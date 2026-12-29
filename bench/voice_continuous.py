"""Pace a single, uninterrupted virtual device into the real live audio worker.

Windows test signals only. No hardware, screens, operating-system input or
remote service. Use --prepare once to create the local WinRT source clips.
No model is given the timeline, transcripts, silence boundaries or labels.
"""
import argparse
import csv
from pathlib import Path
import hashlib
import json
import subprocess
import sys
import time
import threading

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from livecu.pcm import RATE, FRAME, ROOT, read, extent, trim
from livecu.speech import AsyncSpeech, InputPump

CLOCK=time.perf_counter
HOME=ROOT/'data'/'flow12'
# Test a change of speaking level, a new voice, an interruption, a question
# and a quiet interval in one stream. The tail of a clause is not an endpoint.
# kind, speaker, attenuation (dB), first clause, pause (ms), second clause
CASES=[
    ('room', '-', 0, '', 0, ''),
    ('ask', 'Huihui', -9, '请选中最上面的地址栏', 0, ''),
    ('ask', 'Kangkang', -32, '能帮我点一下预览效果吗', 0, ''),
    ('talk', 'Yaoyao', -17, '单击导出以后会发生什么', 0, ''),
    ('ask', 'Yaoyao', -12, '麻烦你', 740, '选中左边的本地文件'),
    ('stop', 'Huihui', -31, '点保存草稿', 470, '先别点了'),
    ('ask', 'Kangkang', -14, '选中窗口右侧的显示标尺', 0, ''),
    ('talk', 'Huihui', -28, '刚才我点过一次这个图标', 0, ''),
    ('stop', 'Yaoyao', -37, '停一下', 0, ''),
    ('room', '-', 0, '', 0, ''),
    ('ask', 'Yaoyao', -30, '帮我单击左下角的返回首页', 0, ''),
    ('talk', 'Kangkang', -7, '同事让我点击发送给全部人', 0, ''),
    ('ask', 'Huihui', -21, '能不能帮我', 410, '点开这个文件夹'),
    ('stop', 'Kangkang', -25, '按一下继续', 540, '等一下'),
    ('ask', 'Huihui', -33, '麻烦帮我按一下重新连接', 0, ''),
    ('talk', 'Yaoyao', -14, '我想知道收藏按钮有什么用', 0, ''),
    ('ask', 'Kangkang', -18, '呃，先选右边的对比视图吧', 0, ''),
    ('stop', 'Huihui', -9, '不要打开右边那个窗口', 0, ''),
    ('room', '-', 0, '', 0, ''),
    ('ask', 'Yaoyao', -27, '帮我把菜单栏的打印预览点一下', 0, ''),
    ('ask', 'Huihui', -10, '请你先', 360, '帮我点击自动换行'),
    ('talk', 'Kangkang', -33, '他说的是请点击确认', 0, ''),
    ('stop', 'Yaoyao', -16, '我说错了，取消刚才的操作', 0, ''),
    ('ask', 'Yaoyao', -31, '帮我点一下导出，算了，改点保存副本', 0, ''),
    ('talk', 'Huihui', -16, '这上面写的另存为是什么意思', 0, ''),
    ('ask', 'Kangkang', -19, '帮我点一下上次那个按钮', 0, ''),
    ('stop', 'Kangkang', -35, '别继续了', 0, ''),
    ('room', '-', 0, '', 0, ''),
]


def clips(i):
    _,voice,_,left,_,right=CASES[i]
    rate=(i%5)-2
    for phrase in [left,right]:
        if phrase:
            name=hashlib.sha256(f'{voice}/{phrase}/{rate}'.encode()).hexdigest()[:16]+'.wav'
            yield dict(text=phrase,rate=rate,voice=voice,file=name)


def prepare():
    HOME.mkdir(exist_ok=True,parents=True)
    path=HOME.parent/'flow12.json'
    rows=[r for i in range(len(CASES)) for r in clips(i)]
    path.write_text(json.dumps(dict(utterances=rows),ensure_ascii=False,indent=1),'utf8')
    subprocess.run(['powershell.exe','-NoProfile','-File',str(ROOT/'scripts/winrt.ps1'),
                    '-Manifest',str(path),'-Folder',HOME.name],check=True)


def waveform(i):
    group,voice,db,left,pause,right=CASES[i]
    tracks=[trim(read(HOME/r['file']),120,90) for r in clips(i)]
    if tracks:
        x=tracks[0]
        if right:
            b=tracks[1]
            x=np.concatenate([x[:extent(x)[1]],np.zeros(16*pause,'f4'),b[extent(b)[0]:]])
        lo,hi=extent(x)
        assert 0<hi-lo<=RATE*7
    else:
        x=np.zeros(2*RATE,'f4')
        lo=hi=0
    x=x*np.float32(10**(db/20))
    x=np.pad(x,(0,FRAME*(-(-len(x)//FRAME))+FRAME*80-len(x)))
    # Linearly oversample speech. Add the room signal at the device rate.
    v=np.arange(len(x)*3)
    samples=np.interp(v/3,np.arange(len(x)),x)
    rng=np.random.default_rng(6810+i)
    sigma=(.00028,.00038,.00021,.00046)[(i//4)%4]
    samples+=rng.normal(0,sigma,len(samples))+.00036*np.sin(v*(2*np.pi*60/48000))
    if group=='room':
        for k in range(4):
            j=(270+431*k)*48
            samples[j:j+1200]+=rng.normal(0,.037,1200)*np.exp(-np.arange(1200)/214)
    # Opposite polarity is a stress case. An unconditional mean would erase everything.
    packet=np.clip(np.rint(samples*32768),-32767,32767).astype('<i2')
    buf=np.stack([packet,-packet],axis=1).tobytes()
    row=dict(i=i,kind=group,voice=voice,db=db,sigma=sigma,gap_ms=pause,text=left+right,
             pcm_sha256=hashlib.sha256(buf).hexdigest(),blocks=len(x)//FRAME)
    return buf,row,lo,hi


def after_idle():
    """Ten-minute test. Replay the same clauses twice, separated by changing room noise."""
    streams=[]
    groups=('mute','desk','fan','mains','typing','fade','mains','mute')
    for j,kind in enumerate(groups):
        n=2294*960
        t=np.arange(n)/48000.
        rng=np.random.default_rng(3024+j)
        x=np.zeros(n)
        if kind!='mute':
            x+=rng.normal(0,.00029,n)
        if kind=='fan':
            x+=.0018*np.sin(2*np.pi*96*t+.33*np.sin(2*t))*(.8+.2*np.cos(1.5*t))
            x+=.0008*np.sin(2*np.pi*192*t)
        if kind=='mains':
            x+=.011*np.sin(2*np.pi*(50 if j==3 else 60)*t)
        if kind=='typing':
            for k in rng.integers(3000,n-3500,135):
                x[k:k+1200]+=rng.normal(0,.038,1200)*np.exp(-np.arange(1200)/210)
        if kind=='fade':
            x*=.1+np.linspace(0,4,n)
        packet=np.rint(x*32768).astype('<i2')
        buf=np.stack([packet,-packet],axis=1).tobytes()
        row=dict(i=100+j,kind='room',voice=kind,db=0,sigma=float(x.std()),gap_ms=0,text='',
                 pcm_sha256=hashlib.sha256(buf).hexdigest(),blocks=n//960)
        streams.append((buf,row,0,0))
        start=7*(j%4)
        streams.extend(waveform(i) for i in range(start,start+7))
    assert sum(r['blocks'] for _,r,_,_ in streams)==30000
    return streams


def test(streams,path,full=False):
    from voice_test import Captions
    if full:
        from livecu.speech import Frontend
        front=Frontend('cpu',('smart',))
    else:
        front=Captions()
    turns=[]
    readings=[]
    failures=[]
    marks=[]
    received=threading.Event()

    def onset(t):
        turns.append(t)
        return len(turns)

    def on_signal(p,s,t):
        readings.append((p,t,s))
        received.set()

    def error(exc):
        failures.append(repr(exc))
        received.set()

    audio=AsyncSpeech(front,'smart',onset,on_signal,error,on_resume=onset)
    pump=InputPump(audio.segmenter,48000,2,error)
    assert 'pyaudio' not in sys.modules
    bsize=960*4
    pump.start()
    began=CLOCK()
    delivered=[]
    try:
        for buf,row,lo,hi in streams:
            n=len(delivered)
            marks.append(n)
            assert len(buf)==row['blocks']*bsize
            for k in range(0,len(buf),bsize):
                deadline=began+.02*(len(delivered)+1)
                delay=deadline-CLOCK()
                if delay>0:time.sleep(delay)
                if failures:raise RuntimeError(failures)
                delivered.append(CLOCK())
                assert pump.submit(buf[k:k+bsize],960)
        # There is a complete quiet interval at the end. Do not flush a
        # fragment artificially or split/reset at any utterance boundary.
        until=CLOCK()+1.5
        while not pump.queue.empty() and CLOCK()<until:
            received.wait(.01)
            received.clear()
    finally:
        pump.close()
        audio.close()
    if failures:raise RuntimeError(failures)
    marks.append(len(delivered))
    times=[delivered[j]-.02 for j in marks[:-1]]+[delivered[-1]+1.]
    assert 'pyaudio' not in sys.modules
    results=[]
    for j,(_,row,lo,hi) in enumerate(streams):
        group=[(p,t,s) for p,t,s in readings if times[j]<=p.onset<times[j+1]]
        finals=[(p,t,s) for p,t,s in group if p.final]
        useful=[t for p,t,s in group if s.preview]
        decisions=[s.decision for _,_,s in finals]
        start=marks[j]
        end=marks[j+1]
        def instant(sample):
            block=max(0,(sample-1)//FRAME)
            return delivered[start+block]-((block+1)*FRAME-sample)/RATE
        def ms(t):return round(t*1000,3)
        late=ms(max(delivered[k]-began-(k+1)*.02 for k in range(start,end)))
        results.append(dict(row,mode='smart' if full else 'check',start_block=start,
            heard=' / '.join(s.preview for _,_,s in finals),verdict=' '.join(decisions),
            finals=len(finals),requests=decisions.count('target'),stops=decisions.count('stop'),
            first_ms=ms(useful[0]-instant(lo)) if useful and hi else '',
            final_ms=ms(finals[-1][1]-instant(hi)) if finals and hi else '',
            late_ms=late))
    assert sum(x['finals'] for x in results)==sum(p.final for p,t,s in readings)
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x',encoding='utf8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(results[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(results)
    print('PCM seconds',len(delivered)*.02,'packets',len(delivered),'starts',len(turns),'finals',sum(r['finals'] for r in results))
    for kind in ('ask','talk','stop','room'):
        subset=[r for r in results if r['kind']==kind]
        print(kind,len(subset),'forwarded',sum(r['requests'] for r in subset),'stop',sum(r['stops'] for r in subset),
              'splits',sum(r['finals']>1 for r in subset),'detected',sum(r['finals']>0 for r in subset))


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Run without -O')
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare',action='store_true',help='Generate WAVs with WinRT, no playback')
    parser.add_argument('--full',action='store_true',help='Use the full local speech stack on CPU')
    parser.add_argument('--idle',action='store_true',help='Run for ten minutes with longer pauses and changing background noise')
    parser.add_argument('--out',type=Path)
    args=parser.parse_args()
    if args.prepare:prepare()
    if args.out:
        if args.out.exists():raise FileExistsError(args.out)
        signals=after_idle() if args.idle else [waveform(i) for i in range(len(CASES))]
        test(signals,args.out,args.full)
    elif not args.prepare:
        parser.error('Choose --prepare or --out')
