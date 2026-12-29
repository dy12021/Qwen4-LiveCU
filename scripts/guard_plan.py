"""Negative vocabulary split by word, before training. Never fit to any evaluation recording.
Dictionary labels from Audio-CMN (2015), Yue Tan, Nicolas Vion, Hugo Pierre Lopez, CC BY-SA 4.0.
"""
from pathlib import Path
import os,sys,json,subprocess as sp,re,random,hashlib,collections,concurrent.futures as ft
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.mandarin import folder,REV,get,evaluation_sequence
root=Path(__file__).resolve().parents[1]
def main():
    cmn=json.loads((folder/'index.json').read_text('utf8'))['rows']
    seq=evaluation_sequence()
    plan=json.loads((root/'data/plan.json').read_text('utf8'))
    avoid={r['text'] for r in seq+cmn+plan['utterances']}
    avoid.update('没有 不 不要 不用 保存 记录 重复 清空 结束 关 开 查找 选 查 点击 设置 点击 删 停下 重做 复制 粘贴 重置 可以 切换 点 上 下 左 右 返回 前 后 第一 第二 打开 确定 启动 退出 继续 找 查找 上面 下面 说明 终止'.split())
    raw=sp.check_output(['git','-C',str(root/'data/cmn-index'),'-c','core.quotepath=false','ls-tree','-r',REV,'64k/hsk']).decode('utf8').splitlines()
    valid={}
    for line in raw:
        head,path=line.split('\t',1)
        match=re.fullmatch('64k/hsk/cmn-([\u4e00-\u9fff]{1,4})\\.mp3',path)
        if not match:continue
        k=match[1]
        if k not in avoid:valid[k]=dict(text=k,path=path,git=head.split()[-1])
    rng=random.Random(27831)
    ids=sorted(valid.keys());rng.shuffle(ids)
    hold=ids[:120];dev=ids[120:520];train=ids[520:4520]
    challenge=[dict(valid[k],id=i,file='negative-%03d.mp3'%i,target='Other',group='new_negative') for i,k in enumerate(hold)]
    (folder/'negative.json').write_text(json.dumps(challenge,ensure_ascii=False,indent=1),'utf8')
    if '--from-plan' in sys.argv:
        print(len(challenge),'evaluation items, no training files written')
        return
    items=[]
    def add(v,s,split):
        if s in avoid:return
        items.append(dict(voice=v,text=s,target='Other',split=split,group='distractor',rate=rng.choice([-2,-1,0,1,2]),file='data/avoid/%05d.wav'%len(items)))
    question=['我听说过{}','你了解{}吗','我在想{}','这个叫{}','{}是什么意思','刚刚说的是{}','让我想一想{}','我说的不是{}','我最近学了{}这个词','这个{}很好','昨天看到{}','有没有人知道{}','你说{}是吗','这是{}','我记得是{}','这个{}有点奇怪','我们今天就说说{}','你好，我是{}','我要去看{}','不用管{}','{}和你有什么关系']
    for v in ['Huihui','Kangkang','Yaoyao']:
        phase='guard_dev' if v=='Yaoyao' else 'guard_train'
        keys=dev if phase=='guard_dev' else train
        for k in keys:
            add(v,k,phase)
            if rng.random()<.48:add(v,rng.choice(question).format(k),phase)
    assert not {r['text'] for r in items}&set(hold)
    (root/'data/guard-plan.json').write_text(json.dumps(dict(utterances=items),ensure_ascii=False),'utf8')
    print('known control words excluded',len(valid),collections.Counter(r['split'] for r in items),len(hold),flush=True)
if __name__=='__main__':
    if '--challenge' not in sys.argv:main()
    else:
        rows=json.loads((folder/'negative.json').read_text('utf8'))
        with ft.ThreadPoolExecutor(max_workers=6) as pool:ok=list(pool.map(get,rows))
        print('verified',sum(bool(x) for x in ok),'of',len(ok),flush=True);assert all(ok)
