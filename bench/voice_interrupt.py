"""Speak over a pending real proposal on an isolated Windows desktop.

One simulated 48 kHz device, no microphone, no OS pointer, no live confirmation.
The speech worker sees PCM only. The driver knows reference onset and tests
a stale confirmation only after the corresponding permit has been invalidated.
"""
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from voice_continuous import CASES, clips, HOME
from livecu.pcm import RATE, FRAME, ROOT, read, extent, trim
from scripts.voice_samples import signal
from livecu.speech import InputPump

CLOCK = time.perf_counter
SOUNDS = [list(clips(i))[-1] for i,c in enumerate(CASES) if c[0]=='stop']
ROOMS = [('normal', -6, .00025, 0.), ('quiet', -32, .00035, 0.),
         ('faint', -40, .00026, 0.), ('hum', -35, .0004, .006)]
FRAMES = 960


def blocks(audio, room, seed, taps=False):
    """20 ms packets with opposite channel polarity and a deterministic noise floor."""
    x = np.pad(audio, (0, (-len(audio)) % FRAME))
    i = np.arange(3 * len(x))
    rng = np.random.default_rng(seed)
    a = np.interp(i/3, np.arange(len(x)), x)
    a += rng.normal(0,room[2],len(i)) + room[3]*np.sin(i*(2*np.pi*60/48000))
    if taps:
        for k in range(4):
            j = (270+431*k)*48
            a[j:j+1200] += rng.normal(0,.037,1200)*np.exp(-np.arange(1200)/214)
    v = np.clip(np.rint(a*32768), -32767,32767).astype('<i2')
    return np.stack((v,-v),axis=1).reshape(-1,FRAMES,2)


def probes():
    for k,room in enumerate(ROOMS):
        # The pending proposal always comes from a spoken command.
        cue = signal(4,'Huihui',db=-10)
        for j in range(8):
            uid = 8*k+j
            seed = 6193+uid
            if j<6:
                record = SOUNDS[j]
                audio = trim(read(HOME/record['file']),120,90)
                lo,hi = extent(audio)
                audio = np.pad(audio * np.float32(10**(room[1]/20)),(FRAME*8,FRAME*86))
                lo,hi = lo+FRAME*8,hi+FRAME*8
                kind,voice,text = 'stop',record['voice'],record['text']
            else:
                kind,voice,text = ('keys' if j==7 else 'room'),'-',''
                audio = np.zeros(RATE*2,'f4')
                lo = hi = None
            probe = blocks(audio,room,seed,j==7)
            lead = blocks(np.pad(cue,(FRAME*72,0)),room,seed+100)
            tail = blocks(np.zeros(RATE*10,'f4'),room,seed+200)
            row = dict(i=uid,condition=room[0],kind=kind,voice=voice,text=text,
                       db=room[1] if text else '',pcm_sha256=hashlib.sha256(probe.tobytes()).hexdigest())
            yield row,lead,tail,probe,lo,hi


class Device:
    def __init__(self, seg):
        self.failures = []
        self.audio = InputPump(seg,48000,2,self.failures.append)
        self.n = 0
        self.late = 0.
        self.audio.start()
        self.start = CLOCK()

    def send(self,packet):
        if self.failures:
            raise RuntimeError(self.failures)
        self.n += 1
        deadline = self.start + .02*self.n
        delay = deadline - CLOCK()
        if delay>0:
            time.sleep(delay)
        when = CLOCK()
        self.late = max(self.late, when-deadline)
        if not self.audio.submit(packet.tobytes(),FRAMES):
            raise RuntimeError(self.failures or ['Input queue closed'])
        return when


def reference(times,sample):
    j,offset = divmod(sample,FRAME)
    return times[j] - .02 + offset/RATE


def run(ctrl,ed,panel,out,plan,after_idle=False):
    from desktop_session import rejected
    from desktop_fixture import PrivateDesktop
    from isolated import require_private
    from livecu.desktop import inside
    require_private()
    assert type(ctrl.w) is PrivateDesktop and ctrl.w.for_test and ctrl.autocheck is None
    assert ctrl.desktop and not ctrl.policy.done and 'pyaudio' not in sys.modules
    before = ed.length(),ed.selected()
    driver = Device(ctrl.audio.segmenter)
    try:
        for row,lead,tail,probe,lo,hi in plan:
            driver.late = 0.
            start = CLOCK()
            for packet in lead:
                driver.send(packet)
            hold = 329 + 8 * (row['i'] % 8) if after_idle else 0
            pending = spotted = None
            for n,packet in enumerate(tail,1):
                driver.send(packet)
                if pending is None:
                    pending = ctrl.proposed
                    if pending is not None:
                        spotted = CLOCK()
                # Keep the first proposal even if noise revokes it during the wait.
                if pending is not None and n >= hold:
                    break
            if after_idle:
                row.update(room_ms=n*20,wait_ms=round((CLOCK()-spotted)*1000,3) if spotted is not None else '')
            row.update(ready=int(pending is not None),on_target=0)
            tag = pending.tag if pending else None
            if pending:
                assert pending.target and not pending.partial
                panel.score_setup('Find Next')
                left,top = panel.w.check()[:2]
                x,y = ctrl.w.rect[:2]
                a,b,r,d = panel.rect
                box = (x+left+a,y+top+b,x+left+r,y+top+d)
                target = pending.target
                row['on_target'] = int(target.child==panel.goal and target.layer.hwnd==panel.w.hwnd
                                       and inside(box,target.xy))
            marked = CLOCK()
            times = [driver.send(a) for a in probe]
            # Drain actual callbacks while the device keeps supplying noise.
            for packet in tail[:10]:
                driver.send(packet)
            events = [e for e in ctrl.timeline if e['time']>=start]
            assert not any(e['event'] in ('fault','clicked','blocked') for e in events), 'Unexpected controller action'
            intr = next((e['interrupt'] for e in events if e['event'] in ('veto','onset')
                         and e['interrupt']['tag']==tag), None)
            finals = [e for e in events if e['event']=='speech' and e['final'] and e['time']>=marked]
            revoked = bool(pending and not ctrl.policy.gate.valid(tag))
            stale = bool(revoked and rejected(ctrl,tag))
            row.update(revoked=int(revoked),stale_rejected=int(stale),finals=len(finals),
                       heard=' / '.join(f['diagnostic'] for f in finals),
                       decisions=' / '.join(f['decision'] for f in finals),
                       new_previews=sum(e['event']=='preview' and e['time']>=marked for e in events),
                       cancel_ms='',final_ms='',reason=intr['reason'] if intr else '',
                       max_late_ms=round(1000*driver.late,3))
            if lo is not None and intr:
                row['cancel_ms'] = round(1000*(intr['cancelled_at']-reference(times,lo)),3)
            if hi is not None and finals:
                row['final_ms'] = round(1000*(finals[-1]['time']-reference(times,hi)),3)
            assert not ctrl.policy.done and not ctrl.w.sent and before==(ed.length(),ed.selected())
            row.update(pressed=0,unchanged=1)
            ctrl.stop('End of interruption trial')
            with (out/'trials.jsonl').open('a',encoding='utf8') as f:
                f.write(json.dumps(row,ensure_ascii=False)+'\n')
            print(row['i'],row['condition'],row['kind'],row['ready'],row['on_target'],
                  row['revoked'],row['cancel_ms'],row['heard'],row['decisions'],flush=True)
    finally:
        driver.audio.close()
    assert not driver.failures and 'pyaudio' not in sys.modules
    print('PCM packets',driver.n,'peak delay ms in last trial',round(driver.late*1000,3))


def main():
    from isolated import require_private
    require_private()
    from desktop_fixture import workspace
    from desktop_session import Popup
    from livecu.engine import engines
    from livecu.controller import Controller
    from livecu.speech import Frontend
    if not __debug__:
        raise RuntimeError('Run the test with assertions enabled')
    out = ROOT/'results'/sys.argv[1]
    out.mkdir()
    plan = list(probes())
    assert len(plan)==32
    with workspace(out, 'dual', popup_factory=Popup) as (desk,ed,panel,msg):
        with engines('interrupt-'+sys.argv[1]) as (q,v):
            front = Frontend('cuda:0',('smart',))
            with Controller(q,v,front,desk,mode='smart') as ctrl:
                ctrl.video.latest(timeout=10)
                run(ctrl,ed,panel,out,plan,after_idle='--after-idle' in sys.argv[2:])
                assert msg.answer is None


if __name__ == '__main__':
    main()
