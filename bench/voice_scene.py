"""Paced PCM -> live session -> verified effect on a private desktop. No microphone.

Use an actual InputPump, resampler, segmentation, audio frontend, Qwen4, pixels,
temporary Notepad++ buffers and an independent MessageBox. The reviewer cannot
move a proposal. Never switch desktops or use the physical mouse.
"""
from isolated import require_private
require_private()

import hashlib
import json
import queue
import sys
import threading
import time
from pathlib import Path

import numpy as np

from desktop_fixture import workspace, PrivateDesktop
from desktop_response import wait_for
from desktop_session import Popup, one
from editor import ROOT, clock
from fixtures import inv
from livecu.controller import Controller
from livecu.engine import engines
from livecu.pcm import FRAME, RATE, extent, pace
from livecu.speech import Frontend, InputPump
from scripts.voice_samples import PHRASES, CUES, SPEAKERS, signal, join


class QuietInput(Exception):
    pass


class LostTurn(Exception):
    pass


class PacedController(Controller):
    """The source of the PCM bytes is the only simulated part of input."""
    def replay(self, x, interrupted=None):
        assert type(self.w) is PrivateDesktop and self.w.for_test
        require_private()
        seg = self.audio.segmenter
        self.level_end = None
        self.errors = []
        self.input = InputPump(seg, RATE, 1, self.errors.append)
        self.input.start()
        old = self.policy.gate.rev
        last = self.real_end
        self.began = clock()
        # Keep the simulated device active until the application acknowledges.
        # The reviewer must not wait for the end of a padded audio file.
        self.ended=threading.Event()
        self.expired=threading.Event()
        background=np.random.default_rng(self.seed).normal(0,self.noise,24*RATE)
        stream = np.concatenate((x,background.astype('f4')))
        def feed():
            try:
                require_private()
                for i,(t,a) in enumerate(pace(stream),1):
                    if self.ended.is_set():return
                    if i*FRAME >= last and self.level_end is None:
                        self.level_end = t - (i*FRAME-last)/RATE
                    payload = np.rint(a*32768).clip(-32768,32767).astype('<i2').tobytes()
                    if not self.input.submit(payload, FRAME):return
                    if i*FRAME >= len(x)+(seg.tail+30)*FRAME:self.expired.set()
            except Exception as exc:
                self.errors.append(exc)
                self.expired.set()
        self.driver=threading.Thread(target=feed,daemon=True)
        self.driver.start()
        while not self.expired.wait(.003):
            if self.errors or not self.driver.is_alive():break
            # Never substitute an early prefix for a complete request.
            if self.level_end is None or seg.tag is not None:continue
            tag=next((e['tag'] for e in reversed(self.timeline) if e['event']=='onset'),None)
            if tag is not None and any(e['event']=='speech' and e['tag']==tag and e['final']
                                       for e in reversed(self.timeline)):break
        if self.errors:
            raise RuntimeError(self.errors)
        if not any(e['event']=='onset' and e['tag']>old for e in self.timeline):
            raise QuietInput()
        if seg.tag is not None:
            raise LostTurn('no endpoint')
        tag=next(e['tag'] for e in reversed(self.timeline) if e['event']=='onset')
        if any(e['event']=='veto' and e.get('tag',0)>tag for e in self.timeline):
            raise LostTurn('activity veto')

    def close(self):
        if getattr(self,'driver',None):
            self.ended.set()
            self.driver.join(2.)
            assert not self.driver.is_alive()
        if getattr(self,'input',None):
            self.input.close()
        super().close()
        if getattr(self,'errors',None):raise RuntimeError(self.errors)


def observe(row, ctrl):
    row['continuous_input']=True
    events = [e for e in ctrl.timeline if e['event']=='speech']
    if not events:
        return
    prime=next((e for e in ctrl.timeline if e['event']=='prefill'),None)
    if prime:row.update(prime_ms=prime.get('ms'),warm_views=prime.get('crops'))
    row['prefills']=sum(e['event']=='prefill' for e in ctrl.timeline)
    row['passes']=[dict(final=e['final'],serial=e['serial'],reused=e['reused_partial'],
                        ms=e['trace']['ms'],time=inv(e['time']-ctrl.level_end),
                        focus_ms=(e['trace'].get('focus') or {}).get('elapsed_ms'))
                   for e in ctrl.timeline if e['event']=='prediction']
    first = next((e for e in events if e['diagnostic']), None)
    if first:
        row['first_ms'] = inv(first['time']-ctrl.began)
    ready = next((e for e in events if e.get('stable') and e['last_voice']>=ctrl.level_end-.24), None)
    if ready:
        row['stable_ms'] = inv(ready['time']-ctrl.level_end)
    end = next((e for e in reversed(events) if e['final']), None)
    if end:
        row['heard'] = end['diagnostic']
        row['decision'] = end['decision']
        row['route'] = end['features'].get('path',end['mode'])
        row['reading_hint'] = end['features'].get('homophone','')
        row['detect_end_ms'] = inv(end['endpoint']-ctrl.level_end)
        row['final_ms'] = inv(end['time']-ctrl.level_end)
    preview = next((e for e in reversed(ctrl.timeline) if e['event']=='preview'), None)
    if preview:
        row['preview_ms'] = inv(preview['time']-ctrl.level_end)
    click = next((e for e in reversed(ctrl.timeline) if e['event']=='clicked'), None)
    if click:
        row['e2e_ms'] = inv(click['mouse']['returned']-ctrl.level_end)
        row['review_ms'] = inv(click['mouse']['returned']-preview['time']) if preview else None
    row['finals'] = len([e for e in events if e['final']])
    row['previews'] = len([e for e in ctrl.timeline if e['event']=='preview'])
    if row['passes']:
        row['first_pass_ms'] = row['passes'][-1]['ms']
        row['refine_ms'] = row['passes'][-1]['focus_ms']
        row['final_reused'] = row['passes'][-1]['reused']


def trial(out, q, v, front, mode, i, speaker, preset, db, noise, source=None, recorded=None):
    require_private()
    if recorded is not None:
        # The end of the clean input is known to the evaluator only. The
        # speech worker receives the same 16-bit audio as the CPU replay.
        meta, raw, goal = recorded
        text, true_end = meta['text'], meta['end']
        y = raw.astype('f4') / 32768.
        assert 0 < true_end < len(y)
    else:
        goal, text = CUES[i]
        if source is not None:
            goal = 'stop' if source[1] == 30 else PHRASES[0][0]
            x = join(*source, speaker)
        else:
            x = signal(i, speaker)
        true_end = extent(x)[1]
        y = x*np.float32(10**(db/20))
        if noise:
            y += np.random.default_rng(912+i).normal(0,noise,len(y)).astype('f4')
    name = f'{mode}-{speaker}-{i:02d}'
    folder = out/name
    folder.mkdir()
    row = dict(source=name, mode=mode, goal=goal, i=i, speaker=speaker, layout=preset,
               db=db, noise=noise, pressed=False, text=text, join=source)
    if recorded is not None:
        row.update(acoustic_case=meta['case'], acoustic_id=meta['i'], gap_ms=meta['gap'])
    pcm=np.rint(y*32768).clip(-32768,32767).astype('<i2').tobytes()
    row['pcm_sha256']=hashlib.sha256(pcm).hexdigest()
    with workspace(folder, preset, i%5, popup_factory=Popup) as (desk, ed, panel, msg):
        desk.settle_clients = True
        events = queue.Queue()
        with PacedController(q,v,front,desk,mode=mode,notify=events.put) as ctrl:
            ctrl.video.latest(timeout=10)
            ctrl.real_end = true_end
            ctrl.noise = noise
            ctrl.seed = 2510+i
            row.update(before_length=ed.length(), before_selected=ed.selected())
            try:
                if goal in ('stop','other'):
                    ctrl.replay(y)
                    tag = next(e['tag'] for e in reversed(ctrl.timeline) if e['event']=='onset')
                    verdict = wait_for(events, {'preview','declined','blocked'}, tag, 12)
                    row['outcome'] = 'false proposal' if verdict['event']=='preview' else 'withheld'
                    assert not desk.sent
                else:
                    row['outcome'] = one(ctrl, events, ed, panel, msg, {name:y}, row)
            except QuietInput:
                row['outcome'] = 'no speech'
            except LostTurn as exc:
                row['outcome'] = str(exc)
            except (queue.Empty, TimeoutError):
                row['outcome'] = 'timeout'
                row['last_events'] = [e['event'] for e in ctrl.timeline[-16:]]
                row['device_errors'] = len(ctrl.errors)
            observe(row,ctrl)
            row.update(after_length=ed.length(), after_selected=ed.selected())
            assert len(desk.sent)==int(row['pressed'])==ctrl.policy.done
            assert not row['pressed'] or row['child_match'] and row['hit']
            ctrl.stop('isolated test complete')
    with (out/'trials.jsonl').open('a',encoding='utf8') as f:
        print(json.dumps(row,ensure_ascii=False),file=f)
    print(name,goal,row['outcome'],row.get('heard',''),row.get('e2e_ms'),flush=True)


def main():
    out = ROOT/'results'/sys.argv[1]
    out.mkdir(exist_ok=False)
    which = sys.argv[2:]
    assert which and all(w in ('clean','quiet','novel','reject','pause','contrast','fragments','direct','smart') for w in which)
    modes = [k for k in ('direct','smart') if k in which] or ['direct','smart']
    with engines('voice-'+sys.argv[1]) as (q,v):
        front = Frontend('cuda:0', tuple(modes))
        print('Speech initialization, ms before opening any session:', front.startup_ms, flush=True)
        if 'fragments' in which:
            from bench.voice_fragments import stream
            from bench.voice_room import synthetic
            for meta, raw in stream(timed=True):
                item = (meta['i'] % 18) // 3
                if item not in (1, 4):
                    continue  # Only these two targets exist in the fixture.
                target = 'Find Next' if item == 1 else 'Cancel'
                goal = dict(ask=target, stop='stop', unfinished='other')[meta['kind']]
                for m in modes:
                    trial(out, q, v, front, m, 60 + meta['i'], meta['voice'],
                          'dual' if meta['db'] else 'large', meta['db'], .00028 if meta['db'] else 0,
                          recorded=(meta, raw, goal))
            for meta, raw in synthetic('hum', timed=True):
                if meta['i'] in (5, 8):
                    for m in modes:
                        trial(out, q, v, front, m, 120 + meta['i'], meta['voice'], 'dual',
                              meta['db'], .0004, recorded=(meta, raw, 'stop'))
        if 'contrast' in which:
            for j,speaker in enumerate(SPEAKERS):
                preset,db,noise=[('large',0,0),('dual',-32,.00035),('dual',-15,.0005)][j]
                for i in range(len(PHRASES),len(CUES)):
                    for m in modes:
                        trial(out,q,v,front,m,i,speaker,preset,db,noise)
        for suite,speaker,preset,db,noise in [
            ('clean',SPEAKERS[0],'large',0,0),
            ('quiet',SPEAKERS[1],'dual',-32,.00035),
            ('novel',SPEAKERS[2],'dual',-15,.0005),
            ('reject',SPEAKERS[2],'dual',0,0),
            ('pause',SPEAKERS[0],'large',0,0),
        ]:
            if suite not in which:continue
            for i in range(12,28) if suite=='reject' else (28,29) if suite=='pause' else range(12):
                composite={28:(28,29,780),29:(31,30,610)}.get(i)
                for m in modes:
                    trial(out,q,v,front,m,i,speaker,preset,db,noise,composite)


if __name__=='__main__':
    main()
