"""Review local Qwen4 phrasing before synthesis. No access to audio, adapter outputs, scores, or thresholds.
Lock the evaluation to the archived original author-output.json and log all exclusions.
"""
from pathlib import Path
import collections,random,json,hashlib,re
root=Path(__file__).resolve().parents[1]
data=root/'data'
load=lambda name:json.loads((data/name).read_text('utf8'))
raw=load('author-output.json')
base=load('sequence.json')
terms={}
for r in base:
    if r['split']=='train' and r['group']=='basic':terms.setdefault(r['target'],r['text'])
words=[k for k,v in terms.items() if len(v)>=2 and len(v)<=5 and 'button' not in k and 'time' not in k and not v.startswith(('不','第','最','左','右','同一','刚才','向')) and v not in ('是的','好的','中间','默认','那个','帮助')]
# Retain explicit operations, avoid "immediately launch", cancellation with a second command, and repeated placeholders.
keep={k:set(range(1,21)) for k in raw}
keep['polite']-={9}
keep['direct']={1,5,7,9}
keep['revision']-={10,13,17}
keep['deny']-={9}
keep['question']-={15}
earlier=base+load('conversation-plan.json')['utterances']+load('varied-plan.json')['utterances']+load('guard-plan.json')['utterances']+load('plan.json')['utterances']
rng=random.Random(735182)
elastic=lambda text:re.sub('[。，！？、…：,.\\s]','',text)
pattern=re.compile('|'.join(map(re.escape,sorted(set(terms.values()),key=len,reverse=True))))
def form(text):return elastic(pattern.sub('§',text))
seen={elastic(r['text']) for r in earlier}
known={form(r['text']) for r in earlier}
visited=set();selected=[];omitted=[];items=[]
for category,task in raw.items():
    lines=[x.strip() for x in task['answer']['output'].splitlines() if x.strip()]
    assert len(lines)==20,category
    for i,t in enumerate(lines,1):
        key=form(t.replace('【甲】','§').replace('【乙】','§'))
        rid=category+'-'+str(i)
        reason='manual review' if i not in keep[category] else 'seen pattern' if key in known else 'repeated pattern' if key in visited else ''
        if reason:omitted.append(dict(uid=rid,template=t,reason=reason));continue
        if t.count('【甲】')!=1:raise ValueError(t)
        visited.add(key);selected.append(dict(uid=rid,template=t))
        done=0
        for a in rng.sample(words,len(words)):
            b=rng.choice([k for k in words if k!=a])
            text=t.replace('【甲】',terms[a]).replace('【乙】',terms[b]).rstrip('。')
            if elastic(text) in seen or form(text) in known:continue
            seen.add(elastic(text))
            target='Stop' if category in ('abort','deny') else 'Other' if category in ('question','mention') else a
            items.append(dict(id=len(items),file='data/independent/%05d.wav'%len(items),rate=rng.choice((-1,0,1)),voice='Yaoyao',text=text,
                target=target,group=category,split='independent',uid=rid))
            done+=1
            if done==4:break
        assert done==4,rid
result=dict(author_sha256=hashlib.sha256((data/'author-output.json').read_bytes()).hexdigest(),selected=selected,excluded=omitted,utterances=items)
(data/'independent-plan.json').write_text(json.dumps(result,ensure_ascii=False,indent=1),'utf8')
print('templates',len(selected),'exclusions',collections.Counter(x['reason'] for x in omitted),'phrases',len(items),collections.Counter(x['group'] for x in items))
