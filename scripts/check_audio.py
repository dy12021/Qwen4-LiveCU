from pathlib import Path
import hashlib,collections,sys,json
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from livecu.pcm import *
from collections import Counter
plan=json.loads((ROOT/'data/plan.json').read_text('utf8'))
def check(folder):
    groups=collections.defaultdict(list)
    rows=[]
    for i,s in enumerate(plan['utterances']):
        path=ROOT/'data'/folder/Path(s['file']).name
        signal=read(path)
        x=trim(signal)
        sha=hashlib.sha256(x.tobytes()).hexdigest()
        assert np.max(np.abs(x))>.01
        groups[sha].append(i)
        rows.append(dict(s,id=i,file=path.relative_to(ROOT).as_posix(),samples=len(x),sha=sha))
    dup=[ids for ids in groups.values() if len(ids)>1]
    print(folder,len(rows),'unique after trimming',len(groups),'repeated',len(dup),Counter(tuple(rows[j]['split'] for j in q) for q in dup))
    return rows,dup
if (ROOT/'data/wav/00000.wav').is_file():check('wav')
new,dups=check('winrt')
for x in [0,9,18,27,36,45,54,63,72,81]:
    print(new[x]['text'],[new[k]['samples'] for k in (x,x+763,1526+x//3)])
assert not any(len(set(new[i]['split'] for i in d))>1 for d in dups)
(ROOT/'data/speech.json').write_text(json.dumps(dict(vocab=plan['vocab'],rows=new),ensure_ascii=False,indent=1),'utf8')
print('no overlap')
