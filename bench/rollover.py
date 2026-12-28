"""One model, one editor, scoped mouse clicks and live PCM. Cross the default context budget twice."""
from isolated import require_private
require_private()
from live_run import *
def run(tag,rounds):
    dpi()
    corpus=Corpus()
    rows=[]
    with engines(tag) as (q,v),Editor() as e:
        front=Frontend('cuda:0',('direct',))
        with Panel(e,'find',3) as b:
            tr=[]
            with Controller(q,v,front,b.w,notify=tr.append,autocheck=isolated_only) as s:
                s.video.latest(3)
                for j in range(rounds):
                    repeat=j%7!=0
                    meta='same button as last time' if repeat else 'Find Next'
                    r=record_voice(s,b,corpus,tr,'Find Next',j*2+1 if repeat else 1,what=meta,series='continue')
                    r.update(turn=j+1,kept=len(s.policy.history),rollovers=s.policy.rollovers,commits=s.policy.done)
                    ans=[z['trace'] for z in r['trace'] if z['event']=='prediction' and z['final']]
                    if ans:
                        r.update(n=ans[-1]['n'],new=ans[-1]['read'],old=ans[-1]['reused'],prior=ans[-1]['prior_turns'])
                    print(j+1,r['source']['text'],r['correct'],r.get('answer'),r.get('n'),r.get('new'),r['kept'],r['rollovers'],r.get('reason',''),flush=True)
                    rows.append(r);dump(tag,rows)
                    if not gui.IsWindowVisible(b.w.hwnd):break
                    time.sleep(.12)
                print('score',sum(r['correct'] for r in rows),'/',len(rows),'rollovers',s.policy.rollovers,'peak',max(r.get('n',0) for r in rows),flush=True)
                s.policy.clear()
                assert s.policy.history==[] and s.policy.done==0 and s.policy.rollovers==0
                print('cleared',idle(),flush=True)
if __name__=='__main__':run(sys.argv[1],int(sys.argv[2]) if len(sys.argv)>2 else 31)
