"""Voice intent is prepared before an actual window appears. No pre-encoded visual target.
Records first changed pixels, independently captured model input, synchronous release and app effect.
"""
from isolated import require_private
require_private()
from fixtures import *
from livecu.policy import *
from livecu.video import settled
from livecu.speech import Frontend
from livecu.engine import engines,idle
import sys,traceback,collections
def dump(tag,items):
    target=ROOT/'results'/(tag+'.json')
    target.with_suffix('.tmp').write_text(json.dumps(items,ensure_ascii=False,indent=1),'utf8')
    target.with_suffix('.tmp').replace(target)
def summarize(rows):
    for k in sorted({r['set'] for r in rows}):
        group=[r for r in rows if r['set']==k]
        ok=[r for r in group if r.get('correct')]
        print('score',k,len(ok),'/',len(group),'predicted',sum(bool(r.get('hit')) for r in group),'clicks',sum('event' in r for r in group))
        if ok:print('success latency',np.percentile([r['change_ms'] for r in ok],[50,90,95]).round(2).tolist(),'all attempted',np.percentile([r['change_ms'] for r in group if 'change_ms' in r],[50,95]).round(2).tolist())
def run(tag,n=1,debounce=False):
    dpi()
    corpus=Corpus()
    trials=[]
    with engines(tag) as (q,v),Editor() as e:
        front=Frontend('cuda:0',guard='--original' not in sys.argv,**({'projector':'bridge-sequence.safetensors'} if '--original' in sys.argv or '--balanced' in sys.argv else {}))
        print('loaded',idle(),flush=True)
        for mode,label in [('word','Yes'),('direct','Close'),('free','Close')]:
            x,_=corpus.get(label,mode)
            front.process(x,mode)
        with Panel(e,'find') as panel:
            f=panel.w.capture()
            sig=front.process(corpus.get('Count')[0],'direct')
            policy=Policy(q)
            if not sig.executable:
                sig=front.process(cut(corpus.get('Find Next')[0])[-1].samples,'direct')
            for i in range(2):
                c=policy.predict(policy.gate.new('warm'),observe(v,f),sig)
                print('warm',i,c.answer['output'],c.answer['finish'],c.ms,sig.preview,flush=True)
        # Each group of six is a continuous context. Every width covers each control.
        schedule=[]
        for j in range(n):
            rng=random.Random(7722+j)
            spec=[('replace','Find Next'),('replace','Replace'),('replace','Replace All'),('replace','Close'),('find','Count'),('find','Find Next')]
            rng.shuffle(spec)
            for i,(kind,label) in enumerate(spec):
                schedule.append(('editor',j,i,kind,label,'direct','zh'))
            spec=[('question','Yes'),('question','No'),('question','Cancel'),('confirm','OK'),('error','Retry'),('notice','Ignore')]
            rng.shuffle(spec)
            for i,(kind,label) in enumerate(spec):schedule.append(('dialog',j,i,kind,label,'direct','zh'))
            spec=[('question','Yes'),('question','No')]*3
            rng.shuffle(spec)
            for i,(kind,label) in enumerate(spec):schedule.append(('human',j,i,kind,label,'word','en'))
        pos=collections.Counter()
        for k,(group,j,i,kind,label,mode,lang) in enumerate(schedule):
            if i==0:policy=Policy(q)
            idx=pos[(group,label)]
            pos[(group,label)]+=1
            x,r=corpus.get(label,mode,idx,lang)
            clips=[p for p in cut(x) if p.reason!='too short']
            s=front.process(clips[-1].samples,mode) if len(clips)==1 else Signal(None,mode,'','ambiguous')
            row=dict(i=k,set=group,block=j,step=i,window=kind,source=r,signal=s.preview,confidence=s.detail,
                     gate=s.decision,correct=False)
            version=policy.gate.new('await visual transition')
            facility=Panel(e,kind,j,label=='Replace') if group=='editor' else Message(kind,j*3+i)
            with facility as b:
                try:
                    read_start=clock()
                    f,reads=settled(b.w) if debounce else (b.w.capture(),1)
                    row.update(read_start=read_start,reads=reads,all_read_ms=inv(f.end-read_start))
                    o=observe(v,f)
                    row.update(origin=b.trigger,first_change=b.visible.end,observer=b.visible.observer,observer_ms=inv(b.visible.end-b.trigger),capture_start=o.frame.start,captured=o.frame.end,
                               capture_ms=round(o.frame.ms,3),vision_ms=o.visual_ms,visual_ready=o.ready,rect=o.frame.rect)
                    if not s.executable:raise RuntimeError('Speech declined: '+s.decision)
                    c=policy.predict(version,o,s)
                    row['prediction']=c.trace()
                    row['proposal_ready']=c.ready
                    b.score_setup(label)
                    row.update(box=b.rect,hit=hit(b.rect,c.point))
                    ev=policy.execute(c,b.w)
                    score=b.score()
                    row.update(event=ev,outcome=score,correct=bool(score['effect'] and row['hit'] and ev['child']==b.goal),
                        change_ms=inv(ev['returned']-b.visible.end),trigger_ms=inv(ev['returned']-b.trigger),
                        action_ms=inv(ev['release']-b.visible.end),return_ms=inv(ev['returned']-ev['release']),
                        confirm_ms=inv(score['ack']-b.visible.end) if score['ack'] else None)
                except Exception as ex:
                    if isinstance(ex,ViewChanged):
                        row['mismatch']=payload(ex.frame.bgr,f'{tag}_{k:03d}_stale.png')
                        row['changed_fraction']=changes(o.frame,ex.frame)
                    row['error']=str(ex);traceback.print_exc()
                if 'box' not in row:
                    try:b.score_setup(label);row['box']=b.rect
                    except Exception:pass
                row['frame']=payload(b.visible.bgr,f'{tag}_{k:03d}_onset.png')
                if row.get('captured'):row['screen']=payload(o.frame.bgr,f'{tag}_{k:03d}.png')
            trials.append(row)
            print(k,group,label,s.preview,row.get('prediction',{}).get('output'),row.get('prediction',{}).get('reused'),row.get('change_ms'),row['correct'],row.get('error',''),flush=True)
            dump(tag,trials)
        summarize(trials)
if __name__=='__main__':run(sys.argv[1],int(sys.argv[2]) if len(sys.argv)>2 else 1,'--settle' in sys.argv)
