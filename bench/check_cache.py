"""A/B pass over held-out command vectors. Reuse identical image bytes, change audio only."""
from pathlib import Path
import sys,json
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
from livecu.engine import *
from livecu.video import *
from livecu.policy import *
from livecu.speech import Frontend,read,trim,ROOT
root=ROOT
def main():
    terms=['Find Next','Replace','Close','Replace All','Find Next','Close']
    agenda=json.loads((root/'data/sequence.json').read_text('utf8'))
    log=[]
    with engines('cache') as (q,v):
        front=Frontend('cuda:0',('direct',))
        signals={key:front.process(trim(read(root/next(r['file'] for r in agenda if r['target']==key and r['split']=='test' and r['group']=='basic'))),'direct') for key in terms}
        frames=[]
        for path in ['panel0.png','panel1.png','panel2.png']:
            bgr=cv2.imread(str(root/'results'/path))
            frames.append(observe(v,Frame(bgr,clock(),clock(),(0,0,bgr.shape[1],bgr.shape[0]),1,1)))
        print('loaded',idle(),flush=True)
        for pin in [False,True]:
            p=Policy(q,pin=pin)
            for t,o in enumerate(frames):
                for step,key in enumerate(terms):
                    c=p.predict(p.gate.new('audio'),o,signals[key],partial=True)
                    r=dict(enabled=pin,frame=t,step=step,label=key,**c.trace())
                    log.append(r)
                    print(pin,t,step,key,r['output'],r['pin'],r['n'],r['reused'],r['ms'],flush=True)
                    (root/'results/cache.json').write_text(json.dumps(log,indent=1),'utf8')
                # Cache protocol probe: append the actual model tokens only, no action is submitted.
                p.history.append(c.turn+[q.history_reply(c.answer)])
        print('finished',flush=True)
if __name__=='__main__':main()
