"""A command, a measured pause, then a retraction. Composed held-out speech only.
Same live Controller and real native editor. This tests a sentence continuing after the early position.
"""
from isolated import require_private
require_private()
from live_run import *
class Composite:
    def __init__(self,label,gap):
        rows=json.loads((ROOT/'data/sequence.json').read_text('utf8'))
        first=next(v for v in rows if v['target']==label and v['group']=='basic' and v['split']=='test' and v['text'].startswith('你帮我点一下'))
        last=next(v for v in rows if v['text']=='停一下' and v['split']=='test')
        a,b=read(ROOT/first['file']),read(ROOT/last['file'])
        self.x=np.concatenate([a[:extent(a)[1]],np.zeros(gap*16,'f4'),b[extent(b)[0]:]])
        self.x=trim(self.x,120,90)
        self.note=dict(id=[first['id'],last['id']],label=label,gap_ms=gap,text=first['text']+' … 停一下',voice=first['voice'],group='spliced',mode='direct')
    def get(self,*a):return self.x,self.note
def run(tag):
    rows=[]
    dpi()
    with engines(tag) as (q,v),Editor() as e:
        front=Frontend('cuda:0',('direct',))
        for delay in [180,400,560]:
            for kind,label in [('find','Find Next'),('replace','Replace All'),('find','Count'),('replace','Close')]:
                u=Composite(label,delay)
                with Panel(e,kind,2) as b:
                    trace=[]
                    with Controller(q,v,front,b.w,notify=trace.append,autocheck=isolated_only) as s:
                        s.video.latest(3)
                        length=e.length();select=e.selected()
                        r=record_voice(s,b,u,trace,label,series='retract')
                        r['unchanged']=e.length()==length and e.selected()==select and bool(gui.IsWindowVisible(b.w.hwnd))
                        r['discarded_tentative']=any(z['event']=='tentative' for z in r['trace'])
                        r['resumed']=sum(z['event']=='onset' and z.get('resumed',False) for z in r['trace'])
                        r['correct']=bool(r['unchanged'] and r['clicks']==0 and any(z['event']=='declined' for z in r['trace']))
                        print(delay,label,r['correct'],r.get('reason'),r['resumed'],r['discarded_tentative'],flush=True)
                        rows.append(r);dump(tag,rows)
        print('held back',sum(r['correct'] for r in rows),len(rows))
if __name__=='__main__':run(sys.argv[1])
