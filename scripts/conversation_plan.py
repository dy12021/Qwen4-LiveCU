"""Natural Mandarin command, cancellation and non-action stress tests.
Only surfaces found in the TRAIN vocabulary are used. All templates are fixed before fitting.
'blind' is reserved for a separate final evaluation.
"""
from pathlib import Path
import json,random,collections,hashlib
root=Path(__file__).resolve().parents[1]
rows=json.loads((root/'data/sequence.json').read_text('utf8'))
seen={r['text'] for r in rows}
by={}
for r in rows:
    if r['split']=='train' and r['group']=='basic' and r['target'] not in by:
        by[r['target']]=r
def allowed(r):
    return r['text'] not in ['不要保存','不保存','不同意','是的','不是'] and 'button' not in r['target'] and 'time' not in r['target']
names=[r for r in by.values() if allowed(r)]
rng=random.Random(724912)
plan=[]
def add(r,phrase,category,voice,split):
    if phrase in seen:return
    seen.add(phrase)
    target,units=(r['target'],r['units']) if category in ('request','repair') else (('Stop' if category in ('negated','aborted') else 'Other'),[])
    if not units:units=next(a['units'] for a in rows if a['target']==target and a['split']=='train')
    plan.append(dict(id=len(plan),file='data/conversation/%05d.wav'%len(plan),rate=rng.choice([-2,-1,0,0,1,2]),voice=voice,text=phrase,
                     target=target,units=units,group=category,split=split))
banks={
'train':{
'request':'你点一下{}吧|麻烦按一下那个{}|给我选中{}|帮忙点击一下{}|你帮我选一下{}|我们来点{}|我想按一下{}|请帮忙点一下{}按钮|可以点一下{}|就点{}好了|选一下那个{}|点一下这个{}|替我把{}点一下|帮我点点{}|我选那个{}|帮忙找一下{}|请点击{}那个按钮|换成{}|点那个{}就行了|帮我按{}',
'negated':'这次不选{}|别去点击{}|不要帮我点{}|先别给我点{}了|不要按那个{}|我没让你点{}|现在不选{}了|千万别点{}|不要选择{}|别去碰{}|暂时别点{}|不用点{}了|请忽略{}|不要给我按{}|请停在{}之前|先别选择{}|我不是让你按{}|别再点{}了|我不想选{}|这个{}别动|不要再点{}|不用操作{}|先不操作{}|不能点那个{}',
'aborted':'点{}，还是算了|点击{}，先别动|你选{}，先等等|帮我点{}，停一下|我想点{}，别点了|点一下{}，先停|点{}，我改主意了|按{}，不对，算了|你点{}，等会儿|点{}，不要点|点{}，等等|{}，先别点|点{}，停|按{}，算了|点{}，啊不对',
'mention':'我在看{}|我刚点了{}|刚才点的是{}|这上面有{}|按钮叫做{}|{}在左边|{}在那儿|我自己会点{}|我只是在说{}|我说的是{}这个词|已经点过{}了|这个是{}|那个{}还挺好用|我按{}的时候|上面写着{}|{}按钮是灰的|我没看到{}|我注意到这里有{}|{}是个按钮|刚才那个是{}|这个{}挺有意思',
'question':'你能看清{}吗|{}按钮的功能是什么|哪里有{}|你能帮我看看{}在哪吗|为什么要点{}|这个是{}吗|我刚刚有没有点过{}|点{}会发生什么|要不要点{}呢|有几个{}|你看到一个{}了吗|{}是灰色的吗|{}是干什么的|这里能点{}吗|如何使用{}|你知道{}在哪里吗',
'repair':'点{1}，改成{0}|{1}，不是，是{0}|我想按{1}，不对按{0}|{1}先别按，选{0}|先不点{1}，我要{0}|别去点{1}，请按{0}|点{1}，哦不，点{0}|不要选{1}，选那个{0}'},
'dev':{
'request':'请替我点{}|给我点一下那个{}',
'negated':'我没有说要点击{}|你不要选择{}',
'aborted':'请点击{}，等一下再说|我要{}，先不点了',
'mention':'上面有个叫{}的按钮|{}这个按钮好小',
'question':'{}这个功能是什么意思|刚刚操作的是{}吗',
'repair':'{1}，哦说错了，{0}|先不要点击{1}，帮我点{0}'},
'blind':{
'request':'麻烦你帮我点一下{}好吧|咱们就选{}好了|就按那个叫{}的按钮|我需要你选中{}|劳驾点一下{}|帮忙点一下屏幕上的{}',
'negated':'千万不能给我按{}|{}千万别选|现在可不能点{}|这回不要去选{}|你先不要去点{}啊|我没让你选{}啊',
'aborted':'给我按{}，等一等|点那个{}，算了别动|帮忙点{}，还是别点了|{}，等等先不动|点击{}，先不按了|选择{}，打住',
'mention':'{}这个词我认识|刚刚我按的就是{}|有人点了{}|{}我已经自己点过了|这里有一个{}按钮|这个{}怎么又变色了',
'question':'点了{}以后会怎样|你看得到{}这个按钮吗|{}在哪个位置啊|我们刚才点了{}吗|{}这个可以按吗|什么情况下需要用到{}',
'repair':'我想选{1}，等等选{0}吧|不用{1}了，改选{0}|{1}，不对不对，要按{0}|先别按{1}，这回选{0}|点{1}，算了换成{0}|别点{1}了，按一下{0}'}}
# Training and development are separate from the final evaluation voice.
for split,groups in banks.items():
    for g,templates in groups.items():
        options=templates.split('|')
        subset=names.copy()
        rng.shuffle(subset)
        if split=='dev':subset=subset[:64]
        if split=='blind':subset=subset[:100]
        for i,r in enumerate(subset):
            for j,form in enumerate(rng.sample(options,6 if split=='train' else 1)):
                other=rng.choice([x for x in names if x['target']!=r['target']])
                utterance=form.format(r['text'],other['text'])
                voice='Yaoyao' if split=='blind' else ('Huihui','Kangkang')[(i+j)%2]
                add(r,utterance,g,voice,split)
(root/'data/conversation-plan.json').write_text(json.dumps(dict(utterances=plan),ensure_ascii=False),'utf8')
print(len(plan),len(names),collections.Counter((v['group'],v['split']) for v in plan))
