"""Compute measured percentiles and build an offline viewer directly from the raw per-action traces."""
from pathlib import Path
import sys,collections,json,hashlib,csv
import numpy as np
from PIL import Image
ROOT=Path(__file__).resolve().parents[1]
R=ROOT/'results'
def read(tag):return json.loads((R/(tag+'.json')).read_text('utf8'))
def save(name,payload):(R/name).write_text(json.dumps(payload,indent=1,ensure_ascii=False,allow_nan=False),'utf8')
def quant(values):
    vals=[x for x in values if x is not None and np.isfinite(x)]
    if not vals:return {'n':0,'p50':None,'p95':None}
    a,b=np.percentile(vals,[50,95])
    return {'n':len(vals),'p50':round(float(a),3),'p95':round(float(b),3)}
def zone(box,pt):
    return bool(box and pt and box[0]<=pt[0]<box[2] and box[1]<=pt[1]<box[3])
def ms(x):return round(x*1000,3)
def check_ms(a,b):
    if a is not None and b is not None:assert abs(a-b)<.002,(a,b)
LABEL={'editor':'Notepad++','dialog':'系统对话框 · 中文','human':'系统对话框 · 英文','anchor':'仅当前帧','paired':'双帧联合 + 当前帧',
       'real-mandarin':'真人普通话','stream-direct':'原生中文','stream-human':'真人英语','stream-free':'识别辅助','correction':'中途换目标','joint':'说话时换页','followup':'多轮跟随','interrupt':'推理中打断','stale':'过期画面','retract':'句中撤回','continue':'上下文滚动'}
def view(tag,i,r):
    key=r['set']
    part='view' if key in ('editor','dialog','human') else 'watch' if key in ('anchor','paired') else 'stop' if key in ('interrupt','stale','retract') else 'long' if key=='continue' else 'voice'
    hit=r.get('hit',False)
    okay=r.get('revoked',r['correct'])
    raw=r.get('source',{})
    trace=r.get('trace',[])
    final=[u for u in trace if u['event']=='prediction' and u['final']]
    latest=final[-1] if final else {}
    ans=r.get('prediction',latest.get('trace',{}))
    tentative=next((u for u in reversed(trace) if u['event']=='tentative' and u['tag']==latest.get('tag') and u['point']==ans.get('point') and u['serial']==latest.get('serial')),None)
    tentative_ms=ms(tentative['time']-r['voice_end']) if tentative and latest.get('reused_partial') and 'voice_end' in r else None
    ev=r.get('event',{})
    box=r.get('box',r.get('goal'))
    at=ev.get('at',ans.get('point'))
    act='returned' in ev
    if key=='stale':at=None
    if act:
        assert ev['start']<=ev['press']<=ev['release']<=ev['returned']
        if key not in ('retract','stale','interrupt'):
            assert hit==zone(box,ev['at']),(tag,i,hit,box,ev['at'])
            if okay:assert hit and r['outcome']['effect'] and r.get('clicks',1)==1
        if 'change_ms' in r:
            check_ms(r['change_ms'],ms(ev['returned']-r.get('first_change',r.get('observed'))))
            check_ms(r['trigger_ms'],ms(ev['returned']-r.get('origin',r.get('trigger'))))
        if 'time_from_last_sound_ms' in r:check_ms(r['time_from_last_sound_ms'],ms(ev['returned']-r['voice_end']))
    if key=='interrupt':
        okay=bool(r['unchanged'] and not r['clicks'] and r['stop_sent'] and r['inflight'])
        assert okay==r.get('revoked',okay)
    if key=='retract' and okay:assert r['unchanged'] and not r['clicks']
    if part!='stop' and okay:assert act
    latency=r.get('change_ms',r.get('time_from_last_sound_ms',r.get('cancelled_ms')))
    if part=='stop' and key!='interrupt':latency=None
    stages=[]
    if part in ('view','watch') and act and 'proposal_ready' in r:
        landmarks=[r.get('first_change',r.get('observed')),r['captured'],r['visual_ready'],r['proposal_ready'],ev['press'],ev['returned']]
        assert all(np.isfinite(landmarks))
        stages=[ms(b-a) for a,b in zip(landmarks,landmarks[1:])]
        assert abs(sum(stages)-latency)<.01
    dims=None
    for s in ('screen','frame','before','mismatch'):
        if r.get(s):
            file=R/r[s]
            assert file.parent==R and file.suffix=='.png' and file.is_file(),file
            with Image.open(file) as pic:
                if s=='screen':dims=list(pic.size)
                pic.verify()
    if dims and box and key!='stale':
        assert 0<=box[0]<box[2]<=dims[0] and 0<=box[1]<box[3]<=dims[1],(tag,i,box,dims)
    t0=r.get('start',trace[0]['time'] if trace else 0)
    trail=[]
    for u in trace:
        name=u['event']
        if name=='speech' and (u['final'] or u.get('stable')):
            trail.append([ms(u['time']-t0),'句末' if u['final'] else '暂停',u['diagnostic']+' / '+u['decision']])
        if name in ('veto','onset','interrupted','declined','blocked','clicked','tentative','preview'):
            n={'veto':'弱声音撤销','onset':'开始输入','interrupted':'推理退出','declined':'不执行','blocked':'拦截','clicked':'点击','tentative':'暂定','preview':'待确认'}[name]
            if u.get('resumed'):n='继续说话'
            trail.append([ms(u['time']-t0),n,u.get('reason',u.get('message',u.get('diagnostic','')))])
    cause=r.get('error',r.get('reason',''))
    if not okay and not cause:cause='wrong point' if act and not hit else 'effect not verified'
    if key=='interrupt':cause='stop' if r['correct'] else 'veto only' if okay else 'missed interrupt'
    if key=='stale' and okay:cause='stale'
    return dict(tab=part,group=key,groupName=LABEL[key],row=i+1,file=tag,ok=bool(okay),strict=r['correct'],hit=hit,clicked=act,
        action=raw.get('label',r.get('target','Find Next')),spoken=raw.get('text','切换标签页'),speaker=raw.get('voice',''),
        signal=r.get('signal',r.get('preview','')),latency=latency,trigger=r.get('trigger_ms',r.get('time_from_speech_ms')),confirm=r.get('confirm_ms'),
        early=tentative_ms,drain=r.get('drain_ms'),wait=r.get('from_begin_ms',raw.get('gap_ms')),
        box=box,point=at,screen=r.get('screen'),before=r.get('before',r.get('frame')),mismatch=r.get('mismatch'),dims=dims,stages=stages,
        error=cause,output=ans.get('output',''),tokens=ans.get('n'),read=ans.get('read'),reused=ans.get('reused'),audio=ans.get('audio_tokens'),
        joint=ans.get('joint_tokens'),visual=ans.get('current_tokens'),history=ans.get('prior_turns'),rollovers=r.get('rollovers'),
        check=ev.get('check_ms'),voice=r.get('amplitude'),trace=trail,effect=r.get('outcome',{}),source_id=raw.get('id'))
def describe(data):
    ok=[r for r in data if r['ok']]
    base=dict(total=len(data),good=len(ok),strict=sum(x['strict'] for x in data),clicks=sum(x['clicked'] for x in data),
              wrong_clicks=sum(x['clicked'] and not x['ok'] for x in data),misses=sum(not x['clicked'] and not x['ok'] for x in data))
    for key in ('latency','early','trigger','confirm','drain','check'):base[key]=quant([x[key] for x in ok])
    base['all_latency']=quant([x['latency'] for x in data])
    return base
def main():
    new='--preview' not in sys.argv
    files={'clickRelease':180,'watchRelease':40,'speechRelease':12,'flowRelease':60,'retractRelease':12,'rollingRelease':31} if new else {'production':180,'watchCU':40,'spokenCU':12,'liveCU':60}
    data=[];hashes={}
    for tag,n in files.items():
        rows=read(tag)
        assert len(rows)==n,(tag,len(rows),n)
        hashes[tag]=hashlib.sha256((R/(tag+'.json')).read_bytes()).hexdigest()
        for i,r in enumerate(rows):data.append(view(tag,i,r))
    summary={k:describe([v for v in data if k in (v['group'],v['tab'])]) for k in sorted({r[k] for r in data for k in ('tab','group')})}
    summary['english_speakers']=len({r['speaker'] for r in data if r['group']=='human'})
    summary['zh_voices']=len({r['speaker'] for r in data if r['group']=='real-mandarin'})
    summary['source_sha256']=hashes
    suffix='' if new else '-preview'
    save('summary'+suffix+'.json',summary)
    csvfields=['tab','group','row','file','spoken','speaker','action','signal','ok','strict','clicked','latency','early','drain','trigger','output','point','box','error','screen','tokens','read','reused','visual','joint','audio','history','rollovers']
    with (R/('trials'+suffix+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,csvfields,extrasaction='ignore')
        writer.writeheader()
        for record in data:writer.writerow(record)
    template=(ROOT/'scripts/viewer.html').read_text('utf8')
    payload=json.dumps(data,ensure_ascii=False,separators=(',',':'),allow_nan=False).replace('<',r'\u003c')
    html=template.replace('@@RECORDS@@',payload).replace('@@SUFFIX@@',suffix)
    (ROOT/('report'+suffix+'.html')).write_text(html,'utf8')
    for k,v in summary.items():
        if isinstance(v,dict) and 'good' in v:print(k,v['good'],v['total'],v['latency']['p50'],v['latency']['p95'],v['early']['p50'])
if __name__=='__main__':main()
