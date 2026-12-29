"""Build the offline Mandarin experiment viewer from the checked, public CSV files."""
import base64
import json
from pathlib import Path

import check_voice as check

ROOT = Path(__file__).resolve().parents[1]


def comparisons():
    checked = check.hesitation()
    effects = {(r['acoustic_case'], r['acoustic_id']): r for r in check.read('hesitation')}
    assert sum(item['n'] for item in checked.values()) == len(effects)
    groups = {}
    for name, key, values, summary in (
        ('rooms', 'filtered', ('0','1'), check.rooms()),
        ('fragments', 'phase', ('A','B'), check.fragments())
    ):
        for case, rows in check.by(check.read(name), 'case').items():
            source = check.by(rows, key)
            trials = []
            for a, b in zip(*(source[k] for k in values)):
                assert a['i'] == b['i'] and a['pcm_sha256'] == b['pcm_sha256']
                trials.append(dict(text=b['text'], kind=b['kind'], voice=b['voice'], db=int(b['db']),
                                   before=[a['heard'], a['decisions']], after=[b['heard'], b['decisions']]))
                result = effects.get((case, b['i']))
                if result:
                    trials[-1]['effect'] = {k:result[k] for k in (
                        'heard','decision','previews','outcome','e2e_ms','pressed','finals')}
            groups[case] = dict(rows=trials, stats=[summary[case+'/'+k] for k in values])
    return groups


def build():
    if not __debug__:
        raise RuntimeError('Run without -O to keep the data checks enabled')
    scenes = check.scene()
    human = check.human()
    opposed = check.contrast()
    acoustic = check.acoustic()
    session = check.sessions()
    dialogue = check.dialogue()
    flow = check.continuous()['smart']
    wake = check.wake()
    wake_rows = []
    samples = check.by(check.read('wake'),'phase')
    for a,b in zip(samples['baseline'],samples['current'],strict=True):
        if b['group']=='speech':
            wake_rows.append(dict(room=int(b['room']),i=int(b['i']),text=b['text'],
                                  pair=[[r['heard'],r['verdict'],r['onset_ms']] for r in (a,b)]))
    interruption = check.interruption()
    earlier = check.prior_interruptions()
    offsets = check.offsets()
    veto = [{k:r[k] for k in ('condition kind voice text db ready on_target revoked stale_rejected '
                              'heard decisions new_previews cancel_ms final_ms').split()}
            for r in check.read('interrupt')]
    for r,prior in zip(veto,check.read('interrupt-before'),strict=True):
        r['before_ms'] = prior['cancel_ms']
    flow_rows = []
    for a,b in zip(check.read('continuous-before'), check.read('continuous')):
        if b['mode']=='smart':
            flow_rows.append(dict(before=a['verdict'],**{k:b[k] for k in (
                'i kind voice db gap_ms text start_block heard verdict first_ms final_ms').split()}))
    rows = check.read('scene') + check.read('human') + check.read('contrast')
    pairs = {}
    cols = ('heard reading_hint agreement decision route final_reused outcome first_ms stable_ms final_ms preview_ms e2e_ms xy bounds '
            'pressed previews status previous_count after_length before_length after_selected before_selected result closed').split()
    for r in rows:
        kind = r['kind']
        key = (kind, r['speaker'], r['page'], r['i'])
        info = {k:r[k] for k in 'kind speaker text goal db noise layout gap_ms'.split()}
        entry = pairs.setdefault(key, info.copy())
        assert all(entry[k]==info[k] for k in info)
        assert r['mode'] not in entry
        entry[r['mode']] = {k:r[k] for k in cols if r[k]}
    assert len(pairs)==214 and all('smart' in pair for pair in pairs.values())
    groups = {k:{m:scenes.get(k+'/'+m) for m in ('smart','direct')}
              for k in ('desktop','buttons','pause','negative')}
    groups['human']=human
    for k in ('choice','decline'):
        groups[k]=dict(smart=opposed[k],direct=None)
    data = dict(rows=list(pairs.values()),groups=groups,gate=acoustic,flow=flow,stream=flow_rows,
                runs=session,more=dialogue,comparisons=comparisons(),interrupt=interruption,veto=veto,
                earlier=earlier['all'],offsets=offsets,idle=check.idle(),wake=wake,wakeRows=wake_rows,
                wait=check.after_wait()['all'],
                steps={k:[r['source'] for r in v] for k,v in check.by(check.read('session'),'phase','layout').items()})
    source=(ROOT/'scripts/voice_view.html').read_text('utf8')
    payload=json.dumps(data,ensure_ascii=False,separators=(',',':')).replace('<',r'\u003C')
    assert source.count('%%DATA%%')==1
    source=source.replace('%%DATA%%',payload)
    for name in ('check','hearing','review'):
        png=(ROOT/'results'/f'voice-{name}.png').read_bytes()
        assert png[:8]==b'\x89PNG\r\n\x1a\n' and source.count('%%'+name+'%%')==1
        source=source.replace('%%'+name+'%%','data:image/png;base64,'+base64.b64encode(png).decode('ascii'))
    with (ROOT/'voice.html').open('w',encoding='utf8',newline='\n') as out:
        out.write(source)
    print(f'voice.html, {len(rows)} measurements in {len(pairs)} cases')


if __name__=='__main__':
    build()
