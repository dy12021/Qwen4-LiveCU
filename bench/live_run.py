"""Actual wall-clock PCM into Controller, actual Win32 application effects. No microphone or speakers."""
from isolated import require_private
require_private()
from actual import *
from livecu.controller import Controller
from livecu.pcm import extent, RATE
from livecu.speech import classify_text
def isolated_only(w,frame,point,signal):
    require_private()
    return w.hwnd==frame.hwnd and pid(w.hwnd)==w.owner
def wait_event(trace,names,after=0,timeout=4):
    deadline=clock()+timeout
    while clock()<deadline:
        got=next((x for x in trace if x['event'] in names and x['time']>after),None)
        if got:return got
        time.sleep(.002)
    return None
def last_state(trace):
    return next((x for x in reversed(trace) if x['event'] in ('declined','blocked','clicked','fault','preview')),None)
def record_voice(s,b,corpus,trace,target,index=0,lang='zh',group='basic',what=None,utterance=None,split='test',alter=None,series='spoken',alone=False):
    x,meta=corpus.get(what or target,s.audio.mode,index,lang,group,utterance,split)
    b.score_setup(target)
    a0,a1=extent(x)
    mark=len(trace)
    start=clock()
    if alter:
        th=threading.Thread(target=alter,args=(s,b),daemon=True)
        th.start()
    s.replay(x)
    if alter:th.join(2)
    wait_event(trace,('declined','blocked','clicked','preview'),start,1.8)
    end=clock()
    rec=trace[mark:]
    result=dict(set=series,target=target,source=meta,start=start,voice_start=start+a0/RATE,voice_end=start+a1/RATE,wall_ms=inv(end-start),trace=rec,
        video=vars(s.video.stats).copy(),goal=b.rect,correct=False,hit=False,clicks=0)
    actions=[r for r in rec if r['event']=='clicked']
    preds=[r for r in rec if r['event']=='prediction' and r['final']]
    spikes=[r for r in rec if r['event']=='onset']
    result.update(partials=sum(1 for r in rec if r['event']=='speech' and not r['final']),partial_predictions=sum(1 for r in rec if r['event']=='prediction' and not r['final']),starts=len(spikes))
    if preds:result.update(answer=preds[-1]['trace']['output'],preview=preds[-1]['signal'],reuse=preds[-1]['reused_partial'],reused=preds[-1]['trace']['reused'])
    if actions:
        ev=actions[-1]['mouse']
        score=b.score()
        result.update(event=ev,clicks=len(actions),hit=hit(b.rect,ev['at']),outcome=score,
            correct=bool(len(actions)==1 and score['effect'] and hit(b.rect,ev['at']) and ev['child']==b.goal),
            time_from_last_sound_ms=inv(ev['returned']-result['voice_end']),time_from_speech_ms=inv(ev['returned']-result['voice_start']))
    else:
        out=last_state(rec)
        result['reason']=out.get('reason',out.get('message',out['event'])) if out else 'no event'
    # Save a view only when its actual encoded serial is available. Never reconstruct a missing frame.
    result['amplitude']=[round(float(np.max(np.abs(a))),4) for a in np.array_split(x,96) if len(a)]
    if preds:
        with s.video.cv:
            view=next((o for o in s.video.history if o.serial==preds[-1]['serial']),None)
        if view is not None:
            result['screen']=payload(view.frame.bgr,f'{sys.argv[1]}_{series}_{round(start*1000)}.png')
            result['captured']=view.frame.end
    return result
def change_tab(s,b):
    time.sleep(.25)
    gui.PostMessage(b.e.h,con.WM_COMMAND,43003,0)
    t=clock()
    until(lambda:gui.GetWindowText(b.w.hwnd)=='Replace',timeout=2.)
    b.kind='replace'
    b.changed=t
    edit=gui.FindWindowEx(gui.GetDlgItem(b.w.hwnd,1602),0,'Edit',None)
    settext(edit,'indigo')
    b.score_setup('Replace All')
def run(tag,full):
    dpi()
    rows=[];corpus=Corpus()
    def save(r):
        rows.append(r)
        dump(tag,rows)
        print(len(rows),r['set'],r.get('source',{}).get('text'),r.get('preview'),r.get('answer'),r.get('reuse'),r.get('time_from_last_sound_ms'),r.get('reason',''),r['correct'],flush=True)
    with engines(tag) as (q,v),Editor() as e:
        front=Frontend('cuda:0',guard='--original' not in sys.argv,**({'projector':'bridge-sequence.safetensors'} if '--original' in sys.argv or '--balanced' in sys.argv else {}))
        print('loaded',idle(),flush=True)
        def attach(b,mode='direct',auto=True,policy=None):
            trace=[]
            opts={'tail_ms':320} if '--balanced' in sys.argv or '--original' in sys.argv else {}
            s=Controller(q,v,front,b.w,mode=mode,notify=trace.append,autocheck=isolated_only if auto else None,policy=policy,**opts)
            try:s.video.latest(4)
            except Exception:s.close();raise
            return s,trace
        with Panel(e,'find') as b:
            f=b.w.capture()
            for mode,label in [('word','Yes'),('direct','Count'),('free','Count')]:
                x,_=corpus.get(label,mode)
                sig=front.process(x,mode)
                p=Policy(q)
                print('warm',mode,sig.preview,sig.decision,flush=True)
                if sig.executable:p.predict(p.gate.new('warm'),observe(v,f),sig)
        cases=[('direct','replace','Find Next'),('direct','replace','Replace All'),('direct','find','Count'),('direct','replace','Close'),('direct','replace','Replace'),('free','replace','Replace All'),('free','find','Count'),('free','replace','Close'),('free','replace','Find Next')]
        for j in range(2 if full else 1):
            for n,(mode,kind,label) in enumerate(cases):
                with Panel(e,kind,j+n,label=='Replace') as b:
                    s,tr=attach(b,mode)
                    with s:save(record_voice(s,b,corpus,tr,label,j,series='stream-'+mode))
        for j in range(5 if full else 2):
            for label in ['Yes','No']:
                with Message('question',j) as b:
                    s,tr=attach(b,'word')
                    with s:save(record_voice(s,b,corpus,tr,label,30+j,'en',series='stream-human'))
        for n,(kind,label) in enumerate([('replace','Replace All'),('find','Count'),('replace','Close')]):
            with Panel(e,kind,n) as b:
                s,tr=attach(b)
                with s:save(record_voice(s,b,corpus,tr,label,group='correction',series='correction'))
        # An unmodified app receives a sequence of actions from a single bounded model session.
        with Panel(e,'find',0) as b:
            s,tr=attach(b)
            with s:
                for j in range(6 if full else 3):
                    save(record_voice(s,b,corpus,tr,'Find Next',2*j-1 if j else 0,what='same button as last time' if j else None,series='followup'))
                    time.sleep(.1)
        # The same dialog is changed after the microphone stream has begun; final action sees temporal and current tensors.
        for j in range(4 if full else 2):
            with Panel(e,'find',j) as b:
                s,tr=attach(b)
                with s:
                    initial=s.video.latest()
                    # Score the final tab only. score_setup will be repeated by the staging thread.
                    b.label='Replace All'
                    r=record_voice(s,b,corpus,tr,'Replace All',index=j,series='joint',alter=change_tab)
                    r['original_visual']=initial.anchor.key
                    r['has_joint']=any(z['event']=='prediction' and z['final'] and z['trace']['joint_tokens']>0 for z in r['trace'])
                    r['correct']=r['correct'] and r['has_joint']
                    save(r)
        # A real held-out 'stop' waveform starts while prompt read or decode is active.
        for j,delay in enumerate(([.0,.035,.08,.125]*4) if full else [.0,.035,.08,.125]):
            with Panel(e,'replace',j) as b:
                s,tr=attach(b,'word')
                with s:
                    x,meta=corpus.get('Stop','word',j,'en')
                    x=x[max(0,extent(x)[0]-32):]
                    b.score_setup('Find Next')
                    before=e.selected()
                    before_view=s.video.latest()
                    orig=s.text('Click the Find Next button.')
                    until(lambda:q.inflight,timeout=2,step=.001)
                    t0=clock()
                    if delay:time.sleep(delay)
                    t=clock()
                    during=q.inflight
                    s.replay(x)
                    end=wait_event(tr,('declined','clicked','blocked'),t,1.)
                    onset=next((z for z in tr if z['event'] in ('onset','veto') and z['tag']!=orig),None)
                    stopped=next((z for z in tr if z['event']=='interrupted' and z['tag']==orig),None)
                    rec=dict(set='interrupt',trace=tr.copy(),source=meta,delay=delay,inflight=during,from_begin_ms=inv(t-t0),clicks=sum(z['event']=='clicked' for z in tr),
                             cancelled_ms=inv(onset['interrupt']['cancelled_at']-t) if onset else None,drain_ms=inv(stopped['time']-t) if stopped else None,
                             stop_sent=bool(onset and onset['interrupt']['stop_sent']),result=end and end.get('reason'),unchanged=e.selected()==before and e.length()==121)
                    rec['revoked']=bool(rec['clicks']==0 and rec['unchanged'] and rec['stop_sent'] and rec['inflight'])
                    rec['screen']=payload(before_view.frame.bgr,f'{tag}_interrupt_{j:02d}.png')
                    rec['goal']=b.rect
                    rec['correct']=bool(rec['revoked'] and rec['result']=='stop')
                    save(rec)
        for j in range(3 if full else 1):
            with Panel(e,'replace',j) as b:
                s,tr=attach(b,'direct',False)
                with s:
                    first=s.video.latest()
                    tag0=s.text('Click the Find Next button.')
                    preview=wait_event(tr,('preview','fault','declined'))
                    if preview and preview['event']=='preview':
                        gui.PostMessage(e.h,con.WM_COMMAND,43001,0)
                        until(lambda:gui.GetWindowText(b.w.hwnd)=='Find')
                        time.sleep(.16)
                        s.approve(tag0)
                    wait_event(tr,('clicked','blocked'),timeout=.8)
                    result=dict(set='stale',trace=tr.copy(),clicks=sum(z['event']=='clicked' for z in tr),
                                before=payload(first.frame.bgr,f'{tag}_stale_before_{j:02d}.png'),
                                screen=payload(s.video.latest().frame.bgr,f'{tag}_stale_after_{j:02d}.png'))
                    result['correct']=bool(not result['clicks'] and any(z['event']=='blocked' and 'Screen changed' in z['message'] for z in tr))
                    save(result)
        for group in sorted({r['set'] for r in rows}):
            rr=[r for r in rows if r['set']==group]
            print(group,sum(r['correct'] for r in rr),'/',len(rr),flush=True)
if __name__=='__main__':run(sys.argv[1],'--full' in sys.argv)
