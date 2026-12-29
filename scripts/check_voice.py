"""Recompute voice gating, private-desktop proposals and effects using the standard library."""
from collections import Counter,defaultdict
from pathlib import Path
import csv
import json
import re
import statistics
import sys

ROOT=Path(__file__).resolve().parents[1]/'results'


def read(name):
    with (ROOT/f'voice-{name}.csv').open(encoding='utf8',newline='') as f:
        return list(csv.DictReader(f))


def summary(values):
    if not values:return None
    middle=statistics.median(values)
    high=statistics.quantiles(values,n=100,method='inclusive')[94] if len(values)>1 else values[0]
    return dict(n=len(values),median=round(middle,2),p95=round(high,2))


def by(rows,*keys):
    groups=defaultdict(list)
    for r in rows:groups['/'.join(r[k] for k in keys)].append(r)
    return groups


def acoustic():
    rows=read('acoustic')
    seen=by(rows,'group','key')
    assert len(seen)==1019
    for label,group in seen.items():
        assert len(group)==3 and {r['mode'] for r in group}=={'direct','free','smart'},label
        assert len({(r['expected'],r['pcm_sha256']) for r in group})==1,label
        assert re.fullmatch('[0-9a-f]{64}',group[0]['pcm_sha256'])
    bins={
        'ordinary':'informal polite direct revision',
        'withdrawal_or_talk':'abort deny question mention',
        'commands':'spoken-request','inert':'spoken-stop spoken-other',
        'pause':'resume','stop_after_gap':'retraction','noise':'noise',
        'human_short':'human-command','human_other':'human-halt human-noun human-new_negative',
        'attenuated':'samples-32 samples-40 samples-32noise',
        'standard':'samples0 samples-20'
    }
    ans={}
    for mode,records in by(rows,'mode').items():
        ans[mode]={}
        for r in records:
            assert r['expected'] in ('veto','request')
            assert sum(int(r[k]) for k in ('requests','stops','other','rejected'))==int(r['finals'])
            assert int(r['starts'])==int(r['finals'])+int(r['vetoed_before_final'])
        for name,words in bins.items():
            sample=[r for r in records if r['group'] in words.split()]
            ans[mode][name]=dict(n=len(sample),heard=sum(int(r['finals'])>0 for r in sample),
                split=sum(int(r['finals'])>1 for r in sample),forwarded=sum(int(r['requests'])>0 for r in sample),
                stopped=sum(int(r['stops'])>0 for r in sample),
                request=sum(r['expected']=='request' for r in sample),
                missed=sum(r['expected']=='request' and r['requests']=='0' for r in sample),
                false_request=sum(r['expected']=='veto' and int(r['requests'])>0 for r in sample))
        assert sum(g['n'] for g in ans[mode].values())==1019
    return ans


def dialogue():
    rows=read('dialogue')
    pairs=by(rows,'group','key')
    assert len(pairs)==288
    for name,items in pairs.items():
        assert len(items)==2 and {x['phase'] for x in items}=={'A','B'}
        assert len({(x['pcm_sha256'],x['expected']) for x in items})==1
        for r in items:
            assert sum(int(r[k]) for k in ('requests','stops','other','rejected'))==int(r['finals'])
    result={}
    for name,group in by(rows,'phase','group').items():
        assert len(group)==48
        result[name]=dict(n=len(group),heard=sum(int(r['finals'])>0 for r in group),
            forwarded=sum(int(r['requests'])>0 for r in group),split=sum(int(r['finals'])>1 for r in group),
            false_request=sum(r['expected']=='veto' and int(r['requests'])>0 for r in group))
    return result


def nums(r,k):
    return tuple(map(int,r[k].split()))


def spatial(r):
    if not r['bounds']:return False
    x,y=nums(r,'xy')
    a,b,c,d=nums(r,'bounds')
    inside=a<=x<c and b<=y<d
    assert inside==(r['hit']=='1')
    return inside and r['child_match']=='1'


def effect(r,seq=False):
    if r['pressed']!='1':return False
    assert r['stale_rejected']=='1' and spatial(r)
    goal=r['goal']
    if goal in ('Yes','No','Cancel'):
        return r['result']=={'Yes':'6','No':'7','Cancel':'2'}[goal]
    if goal=='Close':return r['closed']=='1'
    if r.get('kind') in ('buttons','human'):
        count,idx=(int(x.strip()) for x in r['status'].split('/'))
        return count==int(r['previous_count'])+1 and idx==int(r['i'])
    if seq:
        prev=int(r['prev_length'])
        size=int(r['length'])
        before=nums(r,'prev_selection')
        after=nums(r,'selection')
    else:
        prev=int(r['before_length'])
        size=int(r['after_length'])
        before=nums(r,'before_selected')
        after=nums(r,'after_selected')
    if goal=='Find Next':return prev==size and after!=before and abs(after[1]-after[0])==4
    if goal=='Replace All':return size-prev==8
    if goal=='Replace':return size-prev==2
    raise AssertionError('unrecognized action')


def normalized(s):
    return re.sub(r'[\W_]+','',s.casefold())


def distance(a,b):
    prev=list(range(len(b)+1))
    for j,x in enumerate(a):
        row=[j+1]
        for k,y in enumerate(b):
            row.append(min(prev[k+1]+1,row[k]+1,prev[k]+int(x!=y)))
        prev=row
    return prev[-1]


def metrics(rows):
    good=[r for r in rows if r['outcome']=='verified']
    targets=[r for r in rows if spatial(r)]
    answer=dict(n=len(rows),correct=len(good),effects=sum(r['pressed']=='1' for r in rows),
        proposed=sum(bool(r['bounds']) for r in rows),right_point=len(targets),
        results=dict(Counter(r['outcome'] for r in rows)))
    if rows and all(r['mode']=='smart' for r in rows):
        ref=[normalized(r['text']) for r in rows]
        hyp=[normalized(r['heard']) for r in rows]
        edits=[distance(a,b) for a,b in zip(ref,hyp)]
        n=sum(map(len,ref))
        answer['captions']=dict(exact=edits.count(0),edits=sum(edits),reference_chars=n,
            cer=round(sum(edits)/n,5) if n else None)
    for k in ('first_ms','stable_ms','final_ms','preview_ms','e2e_ms','review_ms'):
        # First/stable/final are diagnostics for any detected speech, including
        # an abstention. Preview and click times require a verified effect.
        sample=rows if k in ('first_ms','stable_ms','final_ms') else good
        answer[k]=summary([float(r[k]) for r in sample if r[k]])
    return answer


def scene():
    rows=read('scene')
    assert len(rows)==116
    assert Counter((r['kind'],r['mode']) for r in rows)=={
        ('desktop','direct'):36,('desktop','smart'):36,('buttons','direct'):12,('buttons','smart'):12,
        ('pause','smart'):1,('pause','direct'):1,('negative','smart'):17,('negative','direct'):1}
    for r in rows:
        assert r['continuous_input']=='1' and re.fullmatch('[0-9a-f]{64}',r['pcm_sha256'])
        assert r['mode'] in ('direct','smart') and r['pressed'] in ('0','1')
        if r['kind']=='negative':
            assert r['pressed']=='0'
            if r['outcome']=='withheld':assert r['previews']=='0'
            assert r['before_length']==r['after_length'] and r['before_selected']==r['after_selected']
        assert effect(r)==(r['outcome']=='verified'),r
        if r['pressed']=='1':
            assert r['previews']=='1' and r['decision']=='target'
            assert 0<=float(r['final_ms'])<=float(r['preview_ms'])<=float(r['e2e_ms'])
            assert abs(float(r['e2e_ms'])-float(r['preview_ms'])-float(r['review_ms']))<.003
    for kind,total in [('desktop',36),('buttons',12),('pause',1)]:
        matches=by([r for r in rows if r['kind']==kind],'speaker','i')
        assert len(matches)==total
        for item,group in matches.items():
            assert len(group)==2 and {r['mode'] for r in group}=={'direct','smart'},item
            assert len({(r['layout'],r['goal'],r['text'],r['db'],r['noise'],r['pcm_sha256']) for r in group})==1
    veto=[r for r in rows if r['kind']=='negative' and r['gap_ms']]
    assert len(veto)==2 and {r['gap_ms'] for r in veto}=={'610'} and len({r['pcm_sha256'] for r in veto})==1
    assert {r['gap_ms'] for r in rows if r['kind']=='pause'}=={'780'}
    assert {int(r['i']) for r in rows if r['kind']=='negative' and not r['gap_ms']}==set(range(12,28))
    result={k:metrics(group) for k,group in by(rows,'kind','mode').items()}
    result['conditions']={k:metrics(group) for k,group in
                          by([r for r in rows if r['kind']=='desktop'],'mode','speaker').items()}
    result['withdrawal']=[(r['mode'],r['gap_ms'],r['outcome'],r['previews']) for r in rows
                          if r['kind']=='negative' and r['gap_ms']]
    matched=by([r for r in rows if r['kind']=='desktop'],'speaker','i')
    common=[pair for pair in matched.values() if all(r['outcome']=='verified' for r in pair)]
    result['paired_success']={mode:summary([float(r['e2e_ms']) for pair in common
                                          for r in pair if r['mode']==mode])
                              for mode in ('smart','direct')}
    return result


def contrast():
    rows=read('contrast')
    assert len(rows)==72 and {r['speaker'] for r in rows}=={'Huihui','Kangkang','Yaoyao'}
    for group in by(rows,'speaker').values():
        assert {int(r['i']) for r in group}==set(range(32,56))
        assert Counter(r['goal'] for r in group)=={'Yes':4,'No':4,'Cancel':4,'other':6,'stop':6}
    for group in by(rows,'i').values():
        assert len({(r['goal'],r['text']) for r in group})==1
    for r in rows:
        assert r['continuous_input']=='1' and r['mode']=='smart' and re.fullmatch('[0-9a-f]{64}',r['pcm_sha256'])
        assert r['pressed'] in ('0','1') and effect(r)==(r['outcome']=='verified'),r
        assert r['before_length']==r['after_length'] and r['before_selected']==r['after_selected']
        if r['kind']=='decline':
            assert r['goal'] in ('other','stop') and r['pressed']=='0'
            if r['outcome']=='withheld':assert r['previews']=='0'
        else:
            assert r['kind']=='choice' and r['goal'] in ('Yes','No','Cancel')
        if r['pressed']=='1':
            assert r['decision']=='target' and r['previews']=='1' and r['finals']=='1'
            assert 0<=float(r['final_ms'])<=float(r['preview_ms'])<=float(r['e2e_ms'])
            assert abs(float(r['e2e_ms'])-float(r['preview_ms'])-float(r['review_ms']))<.003
    return {k:metrics(group) for key in ('kind','goal') for k,group in by(rows,key).items()}


def pilot():
    rows=read('pilot')
    groups=by(rows,'phase')
    assert {k:len(g) for k,g in groups.items()}==dict(base=13,warm=13,vote=6,hint=3,native=3)
    for group in by(rows,'speaker','i').values():
        assert len(group)==len({r['phase'] for r in group})
        assert {'base','warm'}<={r['phase'] for r in group}
        assert len({(r['pcm_sha256'],r['text'],r['layout']) for r in group})==1
        for r in group:assert effect(r)==(r['outcome']=='verified'),r
    return {k:metrics(g) for k,g in groups.items()}


def human():
    rows=read('human')
    refs={r['key']:r['pcm_sha256'] for r in read('acoustic') if r['group']=='human-command'}
    pairs=by(rows,'corpus_key')
    assert len(rows)==152 and len(refs)==76 and pairs.keys()==refs.keys()
    counts=defaultdict(int)
    for name,pair in pairs.items():
        assert len(pair)==2 and {r['mode'] for r in pair}=={'direct','smart'}
        assert {r['pcm_sha256'] for r in pair}=={refs[name]}
        assert len({(r['goal'],r['page'],r['i']) for r in pair})==1
    for r in rows:
        assert r['continuous_input']=='1' and r['kind']=='human'
        assert effect(r)==(r['outcome']=='verified'),r
        if r['pressed']=='1':
            assert counts[r['page']]==int(r['previous_count'])
            counts[r['page']]+=1
            assert r['decision']=='target' and r['previews']=='1'
            assert 0<=float(r['final_ms'])<=float(r['preview_ms'])<=float(r['e2e_ms'])
            assert abs(float(r['e2e_ms'])-float(r['preview_ms'])-float(r['review_ms']))<.003
    return {k:metrics(v) for k,v in by(rows,'mode').items()}


def sessions():
    rows=read('session')
    result={}
    for label,group in by(rows,'phase','layout').items():
        assert len(group)==16
        count=0
        for i,r in enumerate(group):
            assert int(r['i'])==i and r['mode']=='smart'
            if i:
                assert r['prev_length']==group[i-1]['length'] and r['prev_selection']==group[i-1]['selection']
            if r['source']=='veto':
                assert r['pressed']=='0' and r['stale_rejected']=='1'
            else:
                assert effect(r,True)==(r['outcome']=='verified'),r
            count+=int(r['pressed'])
            assert count==int(r['committed'])
        result[label]=dict(outcomes=dict(Counter(r['outcome'] for r in group)),
            voice_ms=summary([float(r['after_voice_ms']) for r in group if r['after_voice_ms'] and r['outcome']=='verified']))
    return result


def continuous():
    """One unreset device per mode. Time the actual worker, not an offline decode."""
    rows=read('continuous')
    before=read('continuous-before')
    assert len(before)==len(rows)
    for a,b in zip(before,rows):
        assert all(a[k]==b[k] for k in 'i mode kind text voice blocks start_block pcm_sha256'.split())
    assert len(rows)==56 and {r['mode'] for r in rows}=={'check','smart'}
    for i,pair in by(rows,'i').items():
        assert len(pair)==2 and {r['mode'] for r in pair}=={'check','smart'}
        common='kind voice db sigma gap_ms text pcm_sha256 blocks start_block'.split()
        assert all(pair[0][k]==pair[1][k] for k in common)
        assert re.fullmatch('[0-9a-f]{64}',pair[0]['pcm_sha256'])
    result={}
    for mode,group in by(rows,'mode').items():
        assert Counter(r['kind'] for r in group)=={'ask':12,'stop':6,'talk':6,'room':4}
        packets=0
        for j,r in enumerate(group):
            assert j==int(r['i']) and int(r['start_block'])==packets
            packets+=int(r['blocks'])
            words=r['verdict'].split()
            assert words.count('target')==int(r['requests'])
            assert words.count('stop')==int(r['stops'])
            assert len(words)==int(r['finals'])
            assert (r['kind']=='room')==(not r['text'])
        requests=[r for r in group if r['kind']=='ask']
        negatives=[r for r in group if r['kind'] in ('stop','talk')]
        speech=requests+negatives
        rooms=[r for r in group if r['kind']=='room']
        result[mode]=dict(
            seconds=round(packets*.02,2),packets=packets,
            speech=len(speech),heard=sum(int(r['finals'])>0 for r in speech),
            split=sum(int(r['finals'])>1 for r in speech),
            asks=len(requests),forwarded=sum(int(r['requests'])>0 for r in requests),
            vetoes=len(negatives),false_request=sum(int(r['requests'])>0 for r in negatives),
            previous_false_request=sum(int(r['requests'])>0 for r in before
                                       if r['mode']==mode and r['kind'] in ('stop','talk')),
            noise=len(rooms),noise_active=sum(int(r['finals'])>0 for r in rooms),
            exact=sum(normalized(r['text'])==normalized(r['heard']) for r in speech),
            first_ms=summary([float(r['first_ms']) for r in speech if r['first_ms']]),
            final_ms=summary([float(r['final_ms']) for r in speech if r['final_ms']]),
            max_late_ms=max(float(r['late_ms']) for r in group))
    return result


def idle():
    """Check the long stream against both copies of the original 28 waveforms."""
    rows=read('idle')
    original=[r for r in read('continuous') if r['mode']=='smart']
    assert len(rows)==64 and len(original)==28
    packets=0
    extra=('mute','desk','fan','mains','typing','fade','mains','mute')
    for i,r in enumerate(rows):
        block,slot=divmod(i,8)
        assert r['mode']=='smart' and int(r['start_block'])==packets
        assert re.fullmatch('[0-9a-f]{64}',r['pcm_sha256'])
        if slot:
            ref=original[(block%4)*7+slot-1]
            assert all(r[k]==ref[k] for k in 'i kind voice db gap_ms text pcm_sha256 blocks'.split())
        else:
            assert r['voice']==extra[block] and int(r['i'])==100+block
            assert r['kind']=='room' and not r['text'] and int(r['blocks'])==2294
        packets+=int(r['blocks'])
        words=r['verdict'].split()
        assert len(words)==int(r['finals'])
        assert words.count('target')==int(r['requests']) and words.count('stop')==int(r['stops'])
    assert packets==30000
    result={}
    for name,sample in by(rows,'kind').items():
        result[name]=dict(n=len(sample),heard=sum(int(r['finals'])>0 for r in sample),
                          splits=sum(int(r['finals'])>1 for r in sample),
                          forwarded=sum(int(r['requests']) for r in sample),
                          stops=sum(int(r['stops']) for r in sample))
    return dict(seconds=packets*.02,packets=packets,by_kind=result,
                max_late_ms=max(float(r['late_ms']) for r in rows))


def conditions(name, phase, values, counts):
    """Verify paired waveforms, including unanswered, fragmented and vetoed speech."""
    rows=read(name)
    grouped=by(rows,'case',phase)
    assert set(grouped)=={case+'/'+v for case in counts for v in values}
    for _,pair in by(rows,'case','i').items():
        assert len(pair)==2 and {r[phase] for r in pair}==set(values)
        assert len({(r['kind'],r['voice'],r['db'],r['text'],r['pcm_sha256']) for r in pair})==1
        assert re.fullmatch('[0-9a-f]{64}',pair[0]['pcm_sha256'])
    result={}
    for key,group in grouped.items():
        assert Counter(r['kind'] for r in group)==counts[group[0]['case']]
        assert [int(r['i']) for r in group]==list(range(len(group)))
        for r in group:
            assert (r['kind']=='room')==(not r['text'])
            assert set(r['decisions'].split())<={
                'target','other','uncertain','stop','incomplete','too_short','too_long'}
        utterances=[r for r in group if r['kind']!='room']
        ask=[r for r in utterances if r['kind']=='ask']
        veto=[r for r in utterances if r['kind']!='ask']
        result[key]=dict(n=len(utterances),
            exact=sum(normalized(r['heard'])==normalized(r['text']) for r in utterances),
            no_final=sum(not r['decisions'] for r in utterances),
            no_caption=sum(not normalized(r['heard']) for r in utterances),
            split=sum(len(r['decisions'].split())>1 for r in utterances),
            requests=len(ask),forwarded_once=sum(r['decisions']=='target' for r in ask),
            vetoes=len(veto),false_request=sum('target' in r['decisions'].split() for r in veto),
            noise=len(group)-len(utterances),
            noise_triggered=sum(r['kind']=='room' and bool(r['decisions']) for r in group))
    return result


def rooms():
    counts={name:dict(ask=12,stop=6,talk=6,room=4) for name in ('room','hum','air','hiss')}
    counts['cmn']=dict(ask=76,hold=187)
    return conditions('rooms','filtered',('0','1'),counts)


def fragments():
    return conditions('fragments','phase',('A','B'),dict(phrase=dict(ask=18,stop=18,unfinished=18)))


def hesitation():
    rows=read('hesitation')
    refs={(r['case'],r['i']):r for r in read('rooms')+read('fragments')
          if r.get('phase')=='B' or r.get('filtered')=='1'}
    expected={('phrase',str(i)) for i in range(54) if i%18//3 in (1,4)}|{('hum','5'),('hum','8')}
    assert len(rows)==20 and {(r['acoustic_case'],r['acoustic_id']) for r in rows}==expected
    assert Counter(r['kind'] for r in rows)=={'continue':6,'withhold':14}
    for r in rows:
        ref=refs[r['acoustic_case'],r['acoustic_id']]
        assert r['text']==ref['text'] and r['speaker']==ref['voice'] and r['pcm_sha256']==ref['pcm_sha256']
        assert r['mode']=='smart' and r['continuous_input']=='1' and r['pressed'] in ('0','1')
        assert effect(r)==(r['outcome']=='verified')
        if r['kind']=='withhold':
            assert r['pressed']=='0' and r['goal'] in ('other','stop') and ref['kind'] in ('unfinished','stop')
            if r['outcome']=='withheld':assert r['previews']=='0'
            assert r['before_length']==r['after_length'] and r['before_selected']==r['after_selected']
        else:
            assert ref['kind']=='ask' and r['gap_ms']=='820'
            assert r['goal']==('Find Next' if int(ref['i'])%18==4 else 'Cancel')
            if r['pressed']=='1':
                assert r['finals']=='1' and r['previews']=='1' and r['decision']=='target'
                assert 0<=float(r['final_ms'])<=float(r['preview_ms'])<=float(r['e2e_ms'])
    return {k:metrics(group) for k,group in by(rows,'kind').items()}


def devices():
    rows=read('devices')
    assert len(rows)==len({r['pcm_sha256'] for r in rows})==90
    assert {(int(r['i']),int(r['rate']),r['layout']) for r in rows}=={
        (i,k,c) for i in range(3) for k in (8000,16000,44100,48000,96000,192000)
        for c in ('mono','stereo','left','right','inverted')}
    for r in rows:
        assert re.fullmatch('[a-f0-9]{64}',r['pcm_sha256'])
        assert r['expected']==('stop' if r['i']=='2' else 'target')
        assert int(r['frames'])>0 and int(r['packets'])>0
    return {k:dict(n=len(g),matched=sum(r['expected']==r['verdict'] for r in g),
                   transcripts=len({r['heard'] for r in g}),
                   false_request=sum('target' in r['verdict'] and r['expected']=='stop' for r in g))
            for k,g in by(rows,'i').items()}


def offsets():
    rows=read('offsets')
    source={r['i']:r for r in read('interrupt-before')}
    counts=Counter()
    pairs=by(rows,'i','n')
    assert len(rows)==960 and len(pairs)==480
    assert len({r['pcm_sha256'] for r in rows})==480
    for items in pairs.values():
        a,b=items
        assert a['phase']=='A' and b['phase']=='B'
        assert all(a[k]==b[k] for k in ('kind','pcm_sha256','probe_sha256'))
        assert 52<=int(a['n'])<112 and 24<=int(a['i'])<32
        assert source[a['i']]['pcm_sha256']==a['probe_sha256'] and source[a['i']]['kind']==a['kind']
        if a['kind']=='stop' and a['speech_ms'] and b['speech_ms']:
            counts[str(round(float(b['speech_ms'])-float(a['speech_ms']),3))]+=1
    result={}
    for k,group in by(rows,'phase').items():
        voice=[r for r in group if r['kind']=='stop']
        other=[r for r in group if r['kind']!='stop']
        assert (len(voice),len(other))==(360,120)
        times=[float(r['speech_ms']) for r in voice if r['speech_ms']]
        assert all(t>=0 for t in times)
        result[k]=dict(n=len(group),missed=len(voice)-len(times),
                       early=sum(bool(r['first_ms']) and float(r['first_ms'])<0 for r in voice),
                       noise=sum(bool(r['first_ms']) for r in other),
                       onset_ms=summary(times))
    result['paired_delta_ms']=dict(counts)
    return result


def mains():
    rows=read('mains')
    groups=by(rows,'series','build')
    assert {k:len(v) for k,v in groups.items()}=={
        'mains/first':384,'mains/final':384,'extended/final':960}
    for a,b in zip(groups['mains/first'],groups['mains/final'],strict=True):
        assert all(a[k]==b[k] for k in ('kind','i','n','hz','amp','pcm_sha256'))
    result={}
    for key,group in groups.items():
        assert len(group)==len({r['pcm_sha256'] for r in group})
        assert len(group)==len({(r['i'],r['n'],r['hz'],r['amp']) for r in group})
        assert all(re.fullmatch('[a-f0-9]{64}',r['pcm_sha256']) for r in group)
        voice=[r for r in group if r['kind']=='stop']
        other=[r for r in group if r['kind']!='stop']
        assert len(voice)==3*len(other)
        times=[float(r['speech_ms']) for r in voice if r['speech_ms']]
        assert all(t>=0 for t in times)
        result[key]=dict(n=len(group),speech=len(voice),missed=len(voice)-len(times),
            early=sum(bool(r['first_ms']) and float(r['first_ms'])<0 for r in voice),
            only_noise=len(other),false_activity=sum(bool(r['first_ms']) for r in other),
            onset_ms=summary(times))
    return result


def interruption(name='interrupt'):
    """Approval loss and recognition of the new sentence are different events."""
    rows=read(name)
    assert len(rows)==len({r['pcm_sha256'] for r in rows})==32
    assert [int(r['i']) for r in rows]==list(range(32))
    groups=by(rows,'condition')
    assert list(groups)==['normal','quiet','faint','hum']
    for i,(label,items) in enumerate(groups.items()):
        assert [r['kind'] for r in items]==['stop']*6+['room','keys']
        assert [(r['voice'],r['text']) for r in items]==[(r['voice'],r['text']) for r in rows[:8]]
        assert {int(r['db']) for r in items if r['text']}=={[-6,-32,-40,-35][i]}
    for r in rows:
        assert re.fullmatch('[a-f0-9]{64}',r['pcm_sha256'])
        assert r['pressed']=='0' and r['unchanged']=='1'
        assert set(r[k] for k in ('ready','on_target','revoked','stale_rejected')) <= {'0','1'}
        assert (r['revoked']==r['stale_rejected']) and (r['revoked']=='1')==bool(r['reason'])
        assert r['on_target']<=r['ready'] and r['revoked']<=r['ready']
        assert int(r['finals'])>=0 and int(r['new_previews'])>=0 and float(r['max_late_ms'])>=0
        assert bool(r['cancel_ms'])==(bool(r['text']) and bool(r['reason']))
        assert bool(r['final_ms'])==(bool(r['text']) and int(r['finals'])>0)
        if r['final_ms']:assert 0<=float(r['final_ms'])<10000
    def stats(sample):
        stops=[r for r in sample if r['kind']=='stop']
        noise=[r for r in sample if r['kind']!='stop']
        times=[float(r['cancel_ms']) for r in stops if r['cancel_ms']]
        return dict(n=len(sample),ready=sum(int(r['ready']) for r in sample),
                    located=sum(int(r['on_target']) for r in sample),
                    stops=len(stops),detected=sum(r['decisions']=='stop' for r in stops),
                    revoked=sum(int(r['revoked']) for r in stops),
                    stale_rejected=sum(int(r['stale_rejected']) for r in stops),
                    early=sum(t<0 for t in times),cancel_ms=summary([t for t in times if t>=0]),
                    max_ms=max(times,default=None),
                    final_ms=summary([float(r['final_ms']) for r in stops if r['final_ms']]),
                    noise=len(noise),noise_revoked=sum(int(r['revoked']) for r in noise),
                    proposals=sum(int(r['new_previews']) for r in sample),
                    max_late_ms=max(float(r['max_late_ms']) for r in sample))
    return {k:stats(v) for k,v in dict(all=rows,**groups).items()}


def prior_interruptions():
    """Probe WAVs match. Time spent waiting for the model before them can vary."""
    for a,b in zip(read('interrupt-before'), read('interrupt'), strict=True):
        assert all(a[k]==b[k] for k in ('i','condition','kind','voice','text','db','pcm_sha256'))
    return interruption('interrupt-before')


def wake():
    """Same 45.88 s backgrounds, waveforms and clipping boundaries with and without rechecking."""
    background={str(int(r['i'])-100):r for r in read('idle') if int(r['i'])>=100}
    recorded={r['i']:r for r in read('rooms') if r['case']=='cmn' and r['filtered']=='1'}
    assert len(background)==8 and len(recorded)==263
    noise={}
    summaries={}
    for name,total in [('wake',704),('wake-words',263)]:
        phases=by(read(name),'phase')
        assert set(phases)=={'baseline','current'}
        assert all(len(v)==total for v in phases.values())
        keys='room background lead_sha256 kind i text pcm_sha256'.split()
        if name=='wake':keys+=['group']
        else:keys+=['case','voice','db']
        for a,b in zip(phases['baseline'],phases['current'],strict=True):
            assert all(a[k]==b[k] for k in keys)
            assert a['lead_sha256']==background[a['room']]['pcm_sha256']
            assert a['background']==background[a['room']]['voice']
            assert re.fullmatch('[0-9a-f]{64}',a['pcm_sha256'])
            if name=='wake-words':
                assert all(a[k]==recorded[a['i']][k] for k in ('kind','text','db','pcm_sha256'))
            elif a['group']=='noise':
                noise[(a['room'],a['kind'],a['i'])]=a['pcm_sha256']
        for phase,rows in phases.items():
            if name=='wake':
                assert len({(r['room'],r['kind'],r['i']) for r in rows})==704
                assert all(len(g)==88 for g in by(rows,'room').values())
                assert all(len({r['pcm_sha256'] for r in g})==1 for g in by(rows,'kind','i').values())
                assert Counter(r['group'] for r in rows)=={'speech':192,'noise':512}
            else:
                assert len({r['i'] for r in rows})==263
            for r in rows:
                assert int(r['finals'])==len(r['verdict'].split(' / ') if r['verdict'] else [])
                if r['onset_ms']:assert float(r['first_ms'])<=float(r['onset_ms'])
            speech=[r for r in rows if r['text']]
            nonvoice=[r for r in rows if not r['text']]
            asks=[r for r in speech if r['kind']=='ask']
            stops=[r for r in speech if r['kind']=='stop']
            assert (len(speech),len(asks))==((192,96) if name=='wake' else (263,76))
            summary_row=dict(n=len(speech), exact=sum(normalized(r['text'])==normalized(r['heard']) for r in speech),
                             silent=sum(not r['onset_ms'] for r in speech),
                             no_final=sum(not int(r['finals']) for r in speech),
                             split=sum(int(r['finals'])>1 for r in speech),
                             asks=len(asks),forwarded=sum(r['verdict']=='target' for r in asks),
                             unexpected=sum('target' in r['verdict'] for r in rows if r['kind']!='ask'),
                             stops=len(stops),recognized=sum(r['verdict']=='stop' for r in stops),
                             noise=len(nonvoice),noise_activity=sum(bool(r['first_ms']) for r in nonvoice),
                             noise_starts=sum(bool(r['onset_ms']) for r in nonvoice))
            if name=='wake':
                onset=[float(r['onset_ms']) for r in speech if r['onset_ms']]
                summary_row.update(onset_ms=summary(onset),latest=max(onset),early=sum(t<0 for t in onset))
            summaries[name+'/'+phase]=summary_row
    shifted=read('wake-shift')
    assert len(shifted)==4096 and len(noise)==512
    for trim,rows in by(shifted,'trim_blocks').items():
        assert 0<=int(trim)<8 and len(rows)==len(noise)
        assert {(r['room'],r['kind'],r['i']):r['pcm_sha256'] for r in rows}==noise
    summaries['shift']=dict(n=len(shifted),activity=sum(bool(r['first_ms']) for r in shifted),
                            starts=sum(bool(r['onset_ms']) for r in shifted))
    return summaries


def after_wait():
    """Retest the same interruptions after a measured pause before sending the second clip."""
    rows=read('wait')
    for r,b in zip(rows,read('interrupt'),strict=True):
        assert all(r[k]==b[k] for k in ('i','condition','kind','voice','text','db','pcm_sha256'))
        assert int(r['room_ms']) >= 20*(329 + 8*(int(r['i'])%8))
        assert (not r['wait_ms']) == (r['ready']=='0')
    stats=interruption('wait')
    observed=[float(r['wait_ms']) for r in rows if r['wait_ms']]
    stats['all'].update(min_wait_ms=min(observed),max_wait_ms=max(observed))
    return stats


def development():
    rows=read('development')
    # Exactly the same 20 inputs before pre-initialization. A timing
    # comparison does not require identical model decisions.
    before=[r for r in rows if r['phase']=='Q']
    after=read('hesitation')
    assert len(before)==len(after)==20
    for a,b in zip(before,after):
        assert all(a[k]==b[k] for k in ('pcm_sha256','speaker','text','i','mode','kind','layout','goal'))
    return {k:metrics(group) for k,group in by(rows,'phase','kind','mode').items()}


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Run without -O so the assertions are active.')
    checks={'acoustic':acoustic,'dialogue':dialogue,'scene':scene,'session':sessions,'pilot':pilot,'contrast':contrast,
            'interrupt':interruption,'interrupt_before':prior_interruptions,'offsets':offsets,'devices':devices,'mains':mains,
            'human':human,'development':development,'continuous':continuous,'idle':idle,'wake':wake,'wait':after_wait,
            'rooms':rooms,'fragments':fragments,'hesitation':hesitation}
    selected=sys.argv[1:] or checks
    print(json.dumps({k:checks[k]() for k in selected},ensure_ascii=False,indent=2))
