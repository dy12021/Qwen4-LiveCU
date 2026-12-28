from isolated import require_private
require_private()
from actual import *
from livecu.practice import Practice
from livecu.speech import Signal
dpi()
tag=sys.argv[1]
terms=['查找下一个','替换','全部替换','计数','重置','关闭']
def main():
    device='cuda:0'
    corpus=Corpus()
    rows=[]
    p=Practice()
    try:
        w=Window(p.hwnd)
        with engines(tag) as (q,v):
            a=Frontend(device,('direct',))
            labels=['Find Next','Replace','Replace All','Count','Reset','Close']
            native=[]
            f=w.capture()
            obs=observe(v,f)
            payload(f.bgr,tag+'.png')
            for j,k in enumerate(terms):
                x,_=corpus.get(labels[j],text=k)
                sig=a.process(cut(x)[-1].samples,'direct')
                native.append(sig)
            for mode in ['native','native-pin','oracle','swap','zero','Chinese','zh-prompt']:
                policy=Policy(q,pin=mode=='native-pin')
                for j,k in enumerate(terms):
                    sig=native[j]
                    if mode=='swap':sig=native[(j+1)%len(terms)]
                    if mode=='zero':
                        from livecu.engine import audio_part
                        sig=Signal(audio_part(np.zeros((sig.part.n,2048),'f4')),'direct','','target')
                    if mode=='oracle':
                        sig=Signal(q.text(labels[j]),'direct',labels[j],'target')
                    if mode=='Chinese':
                        sig=Signal(None,'text','点击'+k,'target')
                    if mode=='zh-prompt':sig=Signal(sig.part,'free',sig.preview,'target')
                    tag0=policy.gate.new('new')
                    c=policy.predict(tag0,obs,sig,partial=mode=='native-pin')
                    rect=box(w.hwnd,p.controls[j+1])
                    rows.append(dict(condition=mode,expected=k,signal=sig.preview,box=rect,hit=hit(rect,c.point),**c.trace()))
                    print(mode,k,sig.preview,repr(c.answer['output']),c.answer['finish'],c.point,hit(rect,c.point),flush=True)
                dump(tag,rows)
    finally:p.close()
if __name__=='__main__':main()
