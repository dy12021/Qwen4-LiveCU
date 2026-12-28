"""Mandarin HSK audio control study on the real Win32 targets.
All recordings are licensed speech, no enrollment and no live mic access.
"""
from isolated import require_private
require_private()
from live_run import *
from scripts.mandarin import decode,folder
class Spoken:
    def __init__(self):
        self.records=json.loads((folder/'index.json').read_text('utf8'))['rows']
    def get(self,target,mode,index,lang,group,utterance,split):
        r=next(v for v in self.records if v['text']==utterance)
        assert target==r['target']
        return trim(decode(r),120,90),dict(id=r['id'],voice='Yue Tan',text=r['text'],lang=lang,mode=mode,label=target,group=group,split='human-mandarin')
def evaluate(tag):
    dpi()
    corpus=Spoken()
    cases=[('question','Yes','是'),('question','No','否'),('question','Cancel','取消'),
           ('confirm','OK','确定'),('notice','Ignore','忽略'),('notice','Abort','放弃'),
           ('replace','Close','关闭'),('replace','Replace','替换'),
           ('question','Yes','是的'),('question','No','不是'),('confirm','OK','好'),('confirm','OK','确认')]
    rows=[]
    with engines(tag) as (q,v),Editor() as e:
        front=Frontend('cuda:0',('direct',))
        with Panel(e,'find') as b:
            o=observe(v,b.w.capture())
            x=read(ROOT/'samples/count.wav')
            sig=front.process(x,'direct')
            print('warm',sig.preview,sig.decision)
            if sig.executable:
                p=Policy(q);p.predict(p.gate.new('warm'),o,sig)
        for j,(kind,target,text) in enumerate(cases):
            fixture=Panel(e,kind,2,target=='Replace') if kind=='replace' else Message(kind,10+j)
            with fixture as b:
                tr=[]
                with Controller(q,v,front,b.w,mode='direct',notify=tr.append,autocheck=isolated_only) as s:
                    s.video.latest(timeout=3)
                    r=record_voice(s,b,corpus,tr,target,utterance=text,series='real-mandarin')
                    rows.append(r)
                    print(j,text,r.get('answer'),r['correct'],r.get('time_from_last_sound_ms'),r.get('reason',''),flush=True)
                    dump(tag,rows)
        print(sum(r['correct'] for r in rows),'/',len(rows))
if __name__=='__main__':evaluate(sys.argv[1])
