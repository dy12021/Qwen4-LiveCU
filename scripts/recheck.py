"""Compare an isolated actual.py run with the release. Works without an ML stack."""
import argparse
import csv
import json
from collections import Counter
from math import isclose, isfinite
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ORIGINAL = ROOT/'results/clickRelease.json'
REPLAY = ROOT/'results/hub-replay.csv'


def require(ok, text):
    if not ok:
        raise ValueError(text)


def percentile(xs, p):
    values = sorted(xs)
    if not values:
        return None
    rank = p*(len(values)-1)
    i = int(rank)
    return round(values[i]+(values[min(i+1,len(values)-1)]-values[i])*(rank-i), 3)


def flatten(row):
    source = row['source']
    event = row.get('event') or {}
    effect = bool((row.get('outcome') or {}).get('effect'))
    box = row.get('box') or ['']*4
    x, y = event.get('at', ('', ''))
    delay = row.get('change_ms')
    if event:
        expected = (event['returned']-row['first_change'])*1000
        require(isclose(delay,expected,abs_tol=.00051), 'Inconsistent timestamps')
    return dict(trial=row['i']+1, group=row['set'], window=row['window'], label=source['label'],
                mode=source['mode'], sample=source['id'], gate=row['gate'], observer=row['observer'],
                sent=int(bool(event)), x=x, y=y, left=box[0], top=box[1], right=box[2], bottom=box[3],
                hit=int(bool(row.get('hit'))), effect=int(effect), success=int(row['correct']),
                window_ms='' if delay is None else delay,
                trigger_ms=row.get('trigger_ms') if event else '',
                confirmation_ms=row.get('confirm_ms') if event else '')


def load(path):
    if path.suffix.lower()=='.json':
        return [flatten(r) for r in json.loads(path.read_text(encoding='utf8'))]
    with path.open(encoding='utf-8-sig',newline='') as src:
        rows=list(csv.DictReader(src))
    for row in rows:
        for key in ('trial','sample','sent','hit','effect','success','x','y','left','top','right','bottom'):
            if row[key]!='':
                row[key]=int(row[key])
        for key in ('window_ms','trigger_ms','confirmation_ms'):
            if row[key]!='':
                row[key]=float(row[key])
    return rows


def check(original, replay):
    require(len(original)==len(replay)==180, 'Expected the complete 180-trial protocol')
    for i,(a,b) in enumerate(zip(original,replay),1):
        for key in ('trial','group','window','mode','sample','label'):
            require(a[key]==b[key],f'Mismatched schedule at trial {i} ({key})')
        if b['sent']:
            require(b['x']!='' and b['y']!='' and b['window_ms']!='',f'Missing click at {i}')
            require(isfinite(b['window_ms']) and b['window_ms']>=0,f'Invalid latency at {i}')
            if b['left']!='':
                in_box=(b['left']<=b['x']<b['right'] and b['top']<=b['y']<b['bottom'])
                require(in_box==bool(b['hit']),f'Incorrect hit test at {i}')
        else:
            require(b['x']==b['y']==b['window_ms']=='',f'Unexpected action at {i}')
        if b['success']:
            require(b['sent'] and b['hit'] and b['effect'],f'Unsubstantiated success at {i}')


def report(rows):
    ok=[r for r in rows if r['success']]
    def times(key, subset=ok):
        xs=[row[key] for row in subset if row[key]!='']
        return [percentile(xs,p) for p in (.5,.95)]
    return dict(success=len(ok), attempts=sum(r['sent'] for r in rows), total=len(rows),
                observers=dict(Counter(r['observer'] for r in rows)),
                window_p50_p95_ms=times('window_ms'), trigger_p50_p95_ms=times('trigger_ms'),
                confirmation_p50_p95_ms=times('confirmation_ms'),
                failures=[r['trial'] for r in rows if not r['success']])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('replay',nargs='?',type=Path,default=REPLAY)
    p.add_argument('--export',type=Path,help='Save a reduced CSV to a new path')
    args=p.parse_args()
    original=load(ORIGINAL)
    replay=load(args.replay)
    check(original,replay)
    if args.export:
        with args.export.open('x',newline='',encoding='utf8') as dst:
            writer=csv.DictWriter(dst,fieldnames=replay[0].keys(),lineterminator='\n')
            writer.writeheader()
            writer.writerows(replay)
    print(json.dumps(dict(original=report(original),replayed=report(replay),
                          changed_outcomes=[b['trial'] for a,b in zip(original,replay)
                                            if a['success']!=b['success']]),indent=2))
