"""Optional local speech transfer set. Generate via installed WinRT voices."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from livecu.pcm import ROOT, RATE, read, trim
from scripts.voice_samples import SPEAKERS

# Single requests include fillers, references, corrections and labels that
# do not occur in the native training vocabulary. Spoken quotations,
# statements, delayed or conditional instructions must not arm the model.
CASES={
    'request':[
        '呃，麻烦你帮我把显示网格点一下',
        '点一下，右下角写着下一章节的那个按钮',
        '咱们先点左边的查看差异吧',
        '那个，帮我选中保留副本',
        '可以请你把预览大图按一下吗',
        '帮我点击画面最下面的展开目录',
        '能帮个忙吗，点一下新建分类',
        '劳驾，帮忙按一下提取字幕',
        '麻烦把这个面板关掉，谢谢',
        '我想点放入草稿箱，你帮我点一下吧',
        '请点导出结果，不对，改成保存草稿',
        '麻烦单击那个蓝色的继续按钮',
        '再帮我点一次刚才那个',
        '点一下右上方的拼接音频就行了',
        '你能选左边那个对比原图吗',
        '帮我按一下，嗯，标为星标',
    ],
    'withdraw':[
        '别替我按确认，我还想看一眼',
        '帮我点添加，哎，还是算了',
        '不要把右边的关掉',
        '停，等我说完再点',
        '诶，先不点了',
        '我说的是别点确定',
        '我没有让你帮忙点开设置',
        '别急，我得再看一下',
        '现在别给我点任何按钮',
        '请你停止点击',
        '先点击一下保存，算了我再想想',
        '稍等一下，我还没准备好',
        '点关闭，啊不对，别动',
        '先别帮我选这个',
        '点下一页，等会儿，不翻了',
        '先停下来，不用操作',
    ],
    'discussion':[
        '我同事说要点击保存才有效',
        '他们正在讨论要不要点确认',
        '他说请你按一下下一步',
        '我明天再点击下载吧',
        '鼠标单击和双击有什么区别',
        '请给我解释一下点击保存的意思',
        '请念出这句话，点击确定',
        '我在想要点击哪一个按钮',
        '点击保存之后会跳到哪儿去',
        '先点一下保存会发生什么',
        '等文件下载完成后再点打开',
        '我想问问，点击展开目录安全吗',
        '如果看到蓝色按钮就按一下',
        '你好，可以听见我说话吗',
        '那个按钮上写着点击查看',
        '要是现在点击一下替换会不会丢东西',
    ],
}
BASE=ROOT/'data'/'dialogue12'


def plan():
    for k,voice in enumerate(SPEAKERS):
        for action,phrases in CASES.items():
            for i,text in enumerate(phrases):
                ident=f'{voice}-{action}-{i:02}'
                rate=(i+k)%5-2
                suffix=hashlib.sha256(f'{rate}/{text}'.encode()).hexdigest()[:10]
                yield dict(file=f'{ident}-{suffix}.wav',voice=voice,rate=rate,kind=action,text=text,id=ident)


def sources():
    for j,r in enumerate(plan()):
        x=trim(read(BASE/r['file']),120,90)
        intent='request' if r['kind']=='request' else 'veto'
        yield r['kind']+'-clean',r['id'],intent,x
        # Low gain, a 60 Hz tone, continuous stationary noise, a single
        # mechanical transient and a delayed reflection. Simulated only.
        rng=np.random.default_rng(1229+j)
        y=x*np.float32(10**(-29/20))
        y[864:]+=y[:-864]*.18
        y+=.0004*np.sin(2*np.pi*60*np.arange(len(y))/RATE)
        y+=rng.normal(0,.00038,len(y)).astype('f4')
        start=len(x)//3
        y[start:start+128]+=np.linspace(.025,0,128)*rng.normal(0,.8,128)
        yield r['kind']+'-room',r['id'],intent,y


def main():
    BASE.mkdir(exist_ok=True,parents=True)
    spec=BASE.parent/'dialogue12.json'
    rows=list(plan())
    spec.write_text(json.dumps(dict(utterances=rows),ensure_ascii=False,indent=1),'utf8')
    subprocess.run(['powershell.exe','-NoProfile','-File',str(ROOT/'scripts/winrt.ps1'),
                    '-Manifest',str(spec),'-Folder',BASE.name],check=True)
    for r in rows:
        x=read(BASE/r['file'])
        assert len(x)<8*RATE and np.max(np.abs(x))>.01
    print('Generated',len(rows),'local examples')


if __name__=='__main__':main()
