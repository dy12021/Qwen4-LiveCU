"""Keep a small selection of locally synthesized WinRT files beside the app, independent of the training cache."""
from pathlib import Path
import json,sys,hashlib
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from livecu.pcm import *
rows=json.loads((ROOT/'data/sequence.json').read_text('utf8'))
folder=ROOT/'samples';folder.mkdir(exist_ok=True)
paths={}
for key,title in [('find','查找下一个'),('repeat','再点一次'),('count','计数'),('replace','替换'),('all','全部替换'),('reset','重置'),('wait','停一下')]:
    row=next(v for v in rows if v['text']==title and v['split']=='test')
    x=trim(read(ROOT/row['file']),120,90)
    write(folder/(key+'.wav'),x)
    paths[title]=dict(wav=key+'.wav',index=row['id'],speaker=row['voice'],origin='Windows WinRT speech',seconds=round(len(x)/RATE,3))
(folder/'samples.json').write_text(json.dumps(paths,ensure_ascii=False,indent=1),'utf8')
print('prepared',len(paths))
