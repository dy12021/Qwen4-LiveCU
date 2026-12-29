"""Fetch only licensed, spoken HSK vocabulary, identified by Git object ID. Never part of fit.
Audio-CMN (CC BY-SA 4.0, 2015) Yue Tan, Nicolas Vion, Hugo Pierre Lopez.
https://github.com/hugolpz/audio-cmn/  https://creativecommons.org/licenses/by-sa/4.0/
"""
from pathlib import Path
import io,subprocess as sp,sys,os,json,concurrent.futures as ft,hashlib,requests,collections,time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from livecu.pcm import *
REV='3b48e380c5eb5d23c1d3d815d52c182a812c81c8'
folder=ROOT/'data'/'mandarin'
def evaluation_sequence():
    """The word split only needs planned text, not trained features or audio."""
    if '--from-plan' in sys.argv:
        return json.loads((ROOT/'data/seq-plan.json').read_text('utf8'))['utterances']
    return json.loads((ROOT/'data/sequence.json').read_text('utf8'))

def manifest():
    orig=ROOT/'data/cmn-index'
    if not (orig/'.git').exists():
        sp.run(['git','clone','--filter=blob:none','--no-checkout','--depth=1','https://github.com/hugolpz/audio-cmn.git',str(orig)],check=True)
    if sp.run(['git','-C',str(orig),'cat-file','-e',REV+'^{commit}'],stderr=sp.DEVNULL).returncode:
        sp.run(['git','-C',str(orig),'fetch','--depth=1','origin',REV],check=True)
    listing=sp.check_output(['git','-C',str(orig),'-c','core.quotepath=false','ls-tree','-r',REV,'64k/hsk']).decode('utf8').splitlines()
    utterance={}
    for line in listing:
        head,p=line.split('\t',1)
        if p.startswith('64k/hsk/cmn-') and p.endswith('.mp3'):utterance[p[12:-4]]=(head.split()[-1],p)
    command={v['text']:v['target'] for v in evaluation_sequence() if v['split']=='test' and v['text'] in utterance}
    # Ordinary nouns only, selected before running inference.
    nouns='苹果 森林 大海 山谷 沙漠 面包 蓝天 空气 高山 明天 天气 北京 上海 足球 医生 老师 大学 学生 熊猫 饺子 食品 公司 机场 火车 牛奶 瓶子 医院 小孩 友谊 科学 音乐 夏天 老虎 高兴 春节 晚饭 蛋糕 早晨 地铁 体育 朋友 电视 气候 咖啡 蔬菜 火车站 鞋子 空调 城市 苹果 西瓜 花园 鸡蛋 雪 水果 太阳 月亮 农村 天空 飞机 司机 河流 游泳 早饭 篮球 牛肉 食堂 树木 广告 电影'.split()
    other={word:'Other' for word in nouns if word in utterance}
    assert not set(command)&set(other)
    rows=[]
    for k,v in sorted({**command,**other}.items()):
        oid,path=utterance[k]
        rows.append(dict(id=len(rows),file='hsk-%03d.mp3'%len(rows),text=k,target=v,path=path,git=oid,
                         group='noun' if k in other else ('halt' if v in ['Other','Stop'] else 'command')))
    return rows
def get(row):
    dest=folder/row['file']
    url='https://raw.githubusercontent.com/hugolpz/audio-cmn/'+REV+'/'+row['path']
    for n in range(4):
        try:
            if dest.exists():raw=dest.read_bytes()
            else:
                r=requests.get(url,timeout=(7,13))
                r.raise_for_status();raw=r.content
            if hashlib.sha1(f'blob {len(raw)}\0'.encode()+raw).hexdigest()!=row['git']:raise ValueError('Git digest mismatch')
            if not dest.exists():dest.write_bytes(raw)
            return row
        except Exception as e:
            if n==3:print('unavailable',row['id'],type(e).__name__,flush=True);return None
            time.sleep(1)
def decode(row):
    import av
    src=folder/row['file']
    with av.open(str(src)) as inp:
        res=av.AudioResampler(format='fltp',layout='mono',rate=RATE)
        parts=[out.to_ndarray().ravel().copy() for f in inp.decode(audio=0) for out in res.resample(f)]
        parts.extend(out.to_ndarray().ravel().copy() for out in res.resample(None))
    return np.concatenate(parts).astype('f4')
if __name__=='__main__':
    folder.mkdir(exist_ok=True)
    rows=manifest()
    print('evaluation only',len(rows),collections.Counter(r['group'] for r in rows),flush=True)
    (folder/'index.json').write_text(json.dumps(dict(source='https://github.com/hugolpz/audio-cmn',revision=REV,
                 credit='Audio-CMN (CC BY-SA 4.0, 2015), Yue Tan, Nicolas Vion, Hugo Pierre Lopez.',license='https://creativecommons.org/licenses/by-sa/4.0/',rows=rows),indent=1,ensure_ascii=False),'utf8')
    with ft.ThreadPoolExecutor(max_workers=6) as pool:completed=list(pool.map(get,rows))
    print(sum(bool(x) for x in completed),'verified',flush=True)
    assert all(completed)
    print('seconds',sum(len(decode(x)) for x in rows)/RATE,flush=True)
