"""Declarative Chinese command grammar. No evaluation audio read. All target units already in training.
Text and complete prior challenge templates are excluded; the final evaluation is generated independently.
"""
from pathlib import Path
import random,json,collections,hashlib,re
root=Path(__file__).resolve().parents[1]
read=lambda name:json.loads((root/'data'/name).read_text('utf8'))
base=read('sequence.json');older=read('conversation-plan.json')['utterances']
seen={r['text'] for r in base+older}
targets={}
for r in base:
    if r['split']=='train' and r['group']=='basic' and r['target'] not in targets:
        targets[r['target']]=r['text']
units={r['target']:r['units'] for r in base if r['split']=='train'}
assert all(min(a)>0 for a in units.values())
words=[k for k,v in targets.items() if 'button' not in k and 'last time' not in k and v not in ('不同意','是的','不是','不保存','不要保存')]
# Exclude a whole template even if the held-out recording used a different button.
parts=sorted(set(targets.values()),key=len,reverse=True)
masker=re.compile('|'.join(map(re.escape,parts)))
def key(text):return masker.sub('#',text)
excluded={key(r['text']) for r in older if r['split']!='train'}
excluded.update(key(r['text']) for r in base if r['split']!='train' and r['group'] not in ('basic','order'))
plan=[]
rng=random.Random(745178)
def some(s):return rng.choice(s.split('|'))
def add(text,y,g,phase='train'):
    if len(text)>27 or text in seen or key(text) in excluded:return False
    seen.add(text)
    i=len(plan)
    voice=('Kangkang','Huihui')[rng.getrandbits(1)]
    plan.append(dict(id=i,voice=voice,file='data/varied/%05d.wav'%i,group=g,split=phase,target=y,
                     rate=rng.choice((-2,-1,0,0,1,2)),text=text,units=units[y]))
    return True
def intro():return some('||嗯|好的，|行，|好，|那|那么|接着|接下来|先|再|然后|现在|好啦|下一步|下面|这一步|今天|这一次|此时|继续|这样吧，|这里|这儿|最后|首先')
def subject():return some('|请|帮我|帮忙|帮个忙|你|你来|我们|咱们|咱|请你|麻烦|麻烦你|请你帮忙|请帮忙|我想|我想要|我希望你|请帮我|替我|帮我来|我希望|我打算|我要你|给我|劳烦你|咱俩|咱就|能否帮我|帮我们')
def verb():return some('点击|点|选|按|点一下|点下|单击|单击一下|点击一下|选中|选一下|按下|按一下|选择|按一下|选取|点按|按住再松开|去点|点一次|按一下|选下|选定|点开|点击下')
def locate():return some('||||这个|那个|这里的|上面的|里面的|对应的|当前的|页面里的|页面上的|窗口里的|对话框里的|标着|名字是|写着|文字是|写的是|显示的|叫作|屏幕里的|列表里的|我看到的|带有|标有|名叫')
def control():return some('|||||按钮|控件|键|那一项|选项|这个按钮|那个按钮|那颗按钮|这个键|的地方|那项|这个选项|这个功能|字样|那一栏|这一列|按键')
def end():return some('||||||吧|就行|呀|一下|啊|吧谢谢|就可以|就好|好了|嘛|就可以了|谢谢|哦|就行了|试一试|看看|试试看|好啦|就成|就够了|吧麻烦了')
def produce(label,g):
    term=targets[label]
    other=targets[rng.choice([a for a in words if a!=label])]
    if g=='natural':
        way=rng.random()
        if way<.60:return intro()+subject()+verb()+locate()+term+control()+end()
        if way<.79:return intro()+subject()+some('把|给我把|先把|就把')+locate()+term+control()+some('选上|点了|按下去|点一遍|点一下|选中|选上吧|按一下|挑出来|点击一下|选一下')+end()
        if way<.91:return intro()+term+control()+some('点一下|选它|就它了|给我按一下|帮我点一点|请选中它|给它点下|点它|按一下|选一下|来点一下|你给我点下')+end()
        return subject()+some('按一下|帮忙点一下|选一下|点击|点')+term+end()
    if g=='change':
        return some('点|请按|原先是|帮我选|按一下|不要|别点|点击|我要|选|')+other+some('，重新选|，不对，是|，改选|，换成|，点错了，选|不要了，现在按|先不点，去点|不行，选|，还是换到|，改主意了，点|，更正一下，选|，还是按|，算了，改成|，是我说错了，按|先放一边，选|，不，按|先放着，点|不对，应该是|，改为|，我说错了，点|，改一下，我要')+term+end()
    if g=='question2':
        return intro()+some('你知道|我想问|请问|我在想|说一下|告诉我|我想看看|我有个问题，|帮我看看|')+term+control()+some('有什么用|有多少个|能用吗|这是什么意思|是什么颜色|是干吗的|是做什么的|是什么功能|是什么样的|灰了没有|被选中了吗|怎么用啊|有什么作用|长什么样|在哪儿|可不可以用|有没有显示|有啥用|是啥|是否存在')
    if g=='discussion':
        return intro()+some('我看到了|我记得|之前用过|屏幕上出现了|这才是|以前的|这是|你上次按的|上一次的|我自己去按|我打算自己点|我说的是|我没找到|我记不清|我想了解一下|他刚刚操作了|刚才是我点的|已经选中|刚才打开了|刚才提到了|刚才按下了|我按过了')+term+control()+some('|||了|了吧|还在|在那儿|没有变化|的提示|这个词|这几个字|的样子|的用法')
    if g=='forbid':
        return intro()+some('我不需要|我暂时不想|我没说要|没必要|这时候不许|你不能|我并不想|我不要你|先不用|别再|你不要|你别|注意别|暂时不能|不准|禁止|我不让你|请勿|我不想|我没叫你|不可以|暂时不要|先不|先别|千万不要')+verb()+locate()+term+control()+end()
    if g=='withdraw':
        return subject()+verb()+term+some('，别动了|，不要了|，等等，不用了|，撤销刚才的话|，哦先别按了|，先停下来|，等会再说|，说错了，先停|，还是不操作了|，暂时不要动|，先等等再说|，不行，停止操作|，先算了吧|，不是，停下|，等等，先别按|，停一下，等我|，算啦|，别按了|，停住|，别动|，不点了|，我不想点了|，按错了，先停下')
for label in words:
    for group,count,out in [('natural',45,label),('change',9,label),('question2',6,'Other'),('discussion',6,'Other'),('forbid',10,'Stop'),('withdraw',8,'Stop')]:
        done=0
        for _ in range(300):
            if add(produce(label,group),out,group):done+=1
            if done==count:break
        assert done==count,(label,group,done)
# Same held-out voices stay absent from both training and development.
devs={'request_v':'帮我在这里点一下{}|我想让你按{}试试|就把{}选了吧|麻烦替我点点{}',
      'question_v':'你觉得这边的{}好用吗|{}是哪个功能啊',
      'retract_v':'这次我不准备按{}|请先别替我点{}|选择{}，等会吧先不选了',
      'mention_v':'刚刚那个按钮我看像是{}|{}这几个字我看过了',
      'repair_v':'先选{1}，说错了应该选{0}|{1}算了换一下，按{0}'}
for group,formats in devs.items():
    for label in rng.sample(words,100):
        k=rng.choice([a for a in words if a!=label])
        text=some(formats).format(targets[label],targets[k])
        y=label if group in ('request_v','repair_v') else 'Stop' if group=='retract_v' else 'Other'
        add(text,y,group,'dev')
(root/'data/varied-plan.json').write_text(json.dumps(dict(utterances=plan),ensure_ascii=False),'utf8')
print('total',len(plan),collections.Counter((v['split'],v['group']) for v in plan))
