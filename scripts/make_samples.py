"""Generate the exact LiveCU example utterances via Windows speech synthesis, without opening a microphone."""
import argparse, json, sys, subprocess
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from livecu.pcm import ROOT,read,write,trim,extent
ROWS=[
    ('find','查找下一个',-2),('repeat','再点一次',0),('count','计数',-2),('replace','替换',2),
    ('all','全部替换',-1),('reset','重置',1),('wait','停一下',-2),('tabs','你帮我点一下全部替换',0),
    ('correction','查找下一个，算了，选计数吧',0),('longfind','你帮我点一下查找下一个',1),('longall','你帮我点一下替换全部',1)]
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--speaker',default='Yaoyao',choices=['Yaoyao','Huihui','Kangkang'])
    args=p.parse_args()
    dest=ROOT/'samples';dest.mkdir(exist_ok=True)
    sub='examples_'+args.speaker
    d=ROOT/'data'/sub
    plan=ROOT/'data'/(sub+'.json')
    plan.parent.mkdir(exist_ok=True)
    plan.write_text(json.dumps({'utterances':[dict(text=t,rate=r,voice=args.speaker,file=k+'.wav') for k,t,r in ROWS]},ensure_ascii=False),'utf8')
    subprocess.run(['powershell.exe','-NoProfile','-File',str(ROOT/'scripts/winrt.ps1'),'-Manifest',str(plan),'-Folder',sub],check=True)
    index={}
    def add(k,t,x):
        if np.abs(x).max()<.01:raise ValueError('Empty sample '+k)
        write(dest/(k+'.wav'),x)
        index[t]=dict(wav=k+'.wav',speaker=args.speaker,origin='Windows WinRT speech',seconds=round(len(x)/16000,3))
    waves={}
    for key,text,rate in ROWS:
        waves[key]=read(d/(key+'.wav'))
        add(key,text,trim(waves[key],120,90))
    for key,source in [('stop','longfind'),('retract','longall')]:
        a=waves[source];b=waves['wait']
        y=np.concatenate([a[:extent(a)[1]],np.zeros(560*16,'f4'),b[extent(b)[0]:]])
        title=next(t for k,t,r in ROWS if k==source)+' … 停一下'
        add(key,title,trim(y,120,90))
    (dest/'samples.json').write_text(json.dumps(index,ensure_ascii=False,indent=2)+'\n','utf8')
    print('Generated',len(index),'examples under samples/')
if __name__=='__main__':main()