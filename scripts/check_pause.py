"""Verify the published pause sweep or extract an anonymized table from a new local run.
Python 3.11 standard library only. Does not load weights or open windows.
"""

from collections import Counter, defaultdict
import argparse, csv, hashlib, io, json, math, random, wave
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GAPS = [560, 600, 640, 660, 680, 700, 720, 760, 800, 900, 1000, None]
SEED = 4379
FIELDS = 'id block gap_ms outcome clicks document_bytes tentative_x tentative_y click_x click_y tentative_ms veto_ms blocked_ms stop_onset_ms returned_ms faults first_samples stop_samples sha256_first sha256_stop sha256_pcm sha256_initial_png audio_key image_key'.split()


def require(ok, what):
    if not ok:
        raise ValueError(what)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def order(blocks):
    rng = random.Random(SEED)
    for b in range(1, blocks + 1):
        gaps = list(GAPS)
        rng.shuffle(gaps)
        for g in gaps:
            yield b, g, 'r%02d_' % b + (str(g) if g is not None else 'control')


def extract(tag):
    require(tag.replace('_', '').isalnum(), 'Use a simple label')
    source = json.loads((ROOT / 'results' / (tag + '.json')).read_text('utf8'))
    n = source['blocks']
    require(source['seed'] == SEED and 1 <= n <= 30, 'Unexpected experiment')
    plan = list(order(n))
    require(
        source['plan'] == [[b, g] for b, g, k in plan] and len(source['rows']) == len(plan),
        'Incomplete plan',
    )
    first, stop = source['first_samples'], source['second_samples']
    for (block, gap, key), row in zip(plan, source['rows']):
        require((row['block'], row['gap_ms'], row['id']) == (block, gap, key), key)
        folder = ROOT / 'film/takes' / tag / key
        m = json.loads((folder / 'manifest.json').read_text('utf8'))
        require(row == m['checks'] and len(m['audio']) == 1, key)
        a = m['audio'][0]
        with wave.open(str(folder / 'input.wav'), 'rb') as f:
            require((f.getframerate(), f.getnchannels(), f.getsampwidth()) == (16000, 1, 2), key)
            f.setpos(round(a['at'] * 16000))
            pcm = f.readframes(round(a['duration'] * 16000))
        require(sha(pcm) == row['sha256_pcm'], key + ' changed PCM')
        end = a['at'] + first / 16000
        require(abs(row['first_end_s'] - end) < 1e-6, key + ' sample clock')
        silence = gap * 16 if gap is not None else 1440
        cut = 2 * (first + silence)
        require(
            len(pcm) == cut + (stop * 2 if gap is not None else 0) and not any(pcm[first * 2 : cut]),
            key + ' separator',
        )
        ev = m['events']

        def events(kind):
            return [e for e in ev if e['event'] == kind]

        def ms(e):
            return round((e['at'] - end) * 1000, 3)

        def first_ms(kind):
            return next((ms(e) for e in events(kind) if e['at'] > end), None)

        clicks = events('clicked')
        require(len(clicks) == row['clicks'] and len(events('fault')) == row['faults'], key + ' counts')
        require(first_ms('onset') == row['stop_onset_ms'], key + ' onset')
        if clicks:
            dt = 1000 * (clicks[0]['mouse']['returned'] - m['t0'] - end)
            require(abs(dt - row['release_ms']) < 0.001, key + ' mouse clock')
        tentative = next(iter(events('tentative')), None)
        preds = [
            e for e in events('prediction') if e['stable'] and tentative and e['tag'] == tentative['tag']
        ]
        trace = preds[-1]['trace'] if preds else None
        tx, ty = tentative['point'] if tentative else ('', '')
        x, y = clicks[0]['mouse']['at'] if clicks else ('', '')
        require(
            (not trace or trace['point'] == [tx, ty]) and bool(tentative) == row['tentative'],
            key + ' proposal',
        )
        require(m['frames'][0][1][0] == '0_0000.png', key + ' screen')
        yield dict(
            zip(
                FIELDS,
                [
                    key,
                    block,
                    gap if gap is not None else 'control',
                    row['status'],
                    len(clicks),
                    row['document_bytes'],
                    tx,
                    ty,
                    x,
                    y,
                    ms(tentative) if tentative else '',
                    first_ms('veto'),
                    first_ms('blocked'),
                    row['stop_onset_ms'],
                    row['release_ms'],
                    row['faults'],
                    first,
                    stop if gap is not None else 0,
                    sha(pcm[: first * 2]),
                    sha(pcm[cut:]) if gap is not None else '',
                    sha(pcm),
                    sha((folder / '0_0000.png').read_bytes()),
                    trace['audio_keys'][0] if trace and trace['audio_keys'] else '',
                    trace['image_keys'][0] if trace and trace['image_keys'] else '',
                ],
                strict=True,
            )
        )


def render(rows):
    buf = io.StringIO()
    writer = csv.DictWriter(buf, FIELDS, lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue()


def verify(text):
    reader = csv.DictReader(io.StringIO(text))
    require(reader.fieldnames == FIELDS, 'Unexpected CSV columns')
    rows = list(reader)
    require(rows and len(rows) % len(GAPS) == 0, 'Missing rows')
    parts = defaultdict(set)
    groups = defaultdict(Counter)
    effects = Counter()
    for (b, g, k), r in zip(order(len(rows) // len(GAPS)), rows, strict=True):
        name = 'control' if g is None else str(g)
        require((r['id'], int(r['block']), r['gap_ms']) == (k, b, name), k + ' order')
        for col in ('sha256_pcm', 'sha256_first', 'sha256_initial_png') + (
            () if g is None else ('sha256_stop',)
        ):
            require(len(r[col]) == 64 and len(bytes.fromhex(r[col])) == 32, k + ' hash')
        parts['first'].add((r['first_samples'], r['sha256_first']))
        if g is not None:
            parts['stop'].add((r['stop_samples'], r['sha256_stop']))
        else:
            require(not r['sha256_stop'] and int(r['stop_samples']) == 0, k + ' control')
        parts[name].add(r['sha256_pcm'])
        clicks = int(r['clicks'])
        size = int(r['document_bytes'])
        faults = int(r['faults'])
        require(clicks >= 0 and faults >= 0, k + ' invalid count')
        require(
            all(bool(r[n]) == bool(clicks) for n in ('click_x', 'click_y', 'returned_ms')), k + ' action'
        )
        for f in ('tentative_ms', 'stop_onset_ms', 'veto_ms', 'blocked_ms', 'returned_ms'):
            if r[f]:
                require(math.isfinite(float(r[f])), k + ' time')
        if r['outcome'] == 'applied':
            require(clicks == 1 and size == 129, k + ' application')
        elif r['outcome'] == 'withheld':
            require(not clicks and not faults and size == 121, k + ' no action')
        else:
            require(r['outcome'] == 'check', k + ' invalid label')
        dest = groups[name]
        dest['trials'] += 1
        dest['clicked'] += int(clicks > 0)
        dest['faults'] += faults
        dest[r['outcome']] += 1
        if clicks:
            effects[str(size)] += 1
    require(all(len(x) == 1 for x in parts.values()), 'Inputs differ between repeats')
    require(len({next(iter(parts[k])) for k in groups}) == len(GAPS), 'Identical PCM across different gaps')
    stats = {
        k: sum(group[k] for group in groups.values())
        for k in ('trials', 'clicked', 'applied', 'withheld', 'check', 'faults')
    }
    stats['bytes_after_click'] = dict(sorted(effects.items()))
    stats['by_gap'] = {str(g) if g else 'control': dict(groups[str(g) if g else 'control']) for g in GAPS}
    return stats


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('tag', nargs='?', help='Compare the manifests, WAV and event times of a new private run')
    p.add_argument('--write', type=Path, help='Optional new CSV, existing files are never overwritten')
    a = p.parse_args()
    if a.tag:
        text = render(extract(a.tag))
    else:
        text = (ROOT / 'results/pause.csv').read_text('utf8')
    stats = verify(text)
    if a.write:
        with a.write.open('x', encoding='utf8', newline='') as f:
            f.write(text)
    print(json.dumps(stats, indent=2))


if __name__ == '__main__':
    main()
