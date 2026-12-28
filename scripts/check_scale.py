"""Recompute the matched Windows trials. Standard library only. No model and no desktop access."""

from pathlib import Path
from collections import Counter, defaultdict
import json, random, math, argparse

ROOT = Path(__file__).resolve().parents[1]
TARGETS = dict(
    longall='Replace All',
    all='Replace All',
    tabs='Replace All',
    replace='Replace',
    find='Find Next',
    count='Count',
)
WIDTHS = [617, 707, 801, 660, 744]


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def quantiles(values):
    data = sorted(values)
    if not data:
        return None

    def get(p):
        n = (len(data) - 1) * p
        i = int(n)
        return round(data[i] + (n - i) * (data[math.ceil(n)] - data[i]), 3)

    return {'median': get(0.5), 'p95': get(0.95)}


def expected(blocks):
    rng = random.Random(91537)
    prev = {}
    for b in range(blocks):
        pairs = [(word, w) for word in TARGETS for w in range(5)]
        rng.shuffle(pairs)
        for key in pairs:
            if b % 2 == 0:
                order = [100, 125]
                rng.shuffle(order)
                prev[key] = order
            else:
                order = prev[key][::-1]
            yield dict(block=b + 1, word=key[0], seed=key[1], scales=order)


def verify(data):
    plan = data['plan']
    rows = data['rows']
    require(
        0 < len(plan) <= 180 and len(plan) % 30 == 0 and len(rows) == 2 * len(plan), 'Incomplete run'
    )
    require(data['rng'] == 91537 and plan == list(expected(len(plan) // 30)), 'Mismatched randomization')
    groups = defaultdict(list)
    pairs = Counter()
    deltas = []
    audio_match = 0
    for i, p in enumerate(plan):
        cases = rows[2 * i : 2 * i + 2]
        require([c['scale'] for c in cases] == p['scales'], f'Order in pair {i + 1}')
        for k in ('box', 'width', 'height', 'file_sha256', 'speech', 'target'):
            require(cases[0][k] == cases[1][k], f'Pair {i + 1} differs on {k}')
        if cases[0]['audio_key'] and cases[0]['audio_key'] == cases[1]['audio_key']:
            audio_match += 1
        for r in cases:
            require(
                r['pair'] == i + 1 and r['speech'] == p['word'] and r['block'] == p['block'],
                'Task identity',
            )
            require(
                r['target'] == TARGETS[p['word']] and r['width'] == WIDTHS[p['seed']],
                'Unexpected fixture',
            )
            require(len(bytes.fromhex(r['file_sha256'])) == 32, 'WAV hash')
            require(isinstance(r['clicks'], int) and r['clicks'] >= 0, 'Invalid click count')
            cond = bool(r['clicks'])
            require(
                cond == (r['point'] is not None) == (r['speech_end_to_return_ms'] is not None),
                'Incomplete click',
            )
            if cond:
                x, y = r['point']
                l, t, right, bottom = r['box']
                require((l <= x < right and t <= y < bottom) == r['hit'], 'Geometry')
                require(math.isfinite(r['speech_end_to_return_ms']), 'Timing')
                if r['target'] in ('Replace', 'Replace All'):
                    amount = {'Replace': 123, 'Replace All': 129}[r['target']]
                    require(r['effect'] == (r['document_bytes'] == amount), 'Replacement count')
            if r['correct']:
                require(
                    r['clicks'] == 1 and r['hit'] and r['effect'] and not r['fault'], 'Incorrect pass'
                )
            groups[r['scale']].append(r)
        a, b = sorted(cases, key=lambda r: r['scale'])
        pairs[
            {
                (True, True): 'both',
                (False, True): 'enlarged_only',
                (True, False): 'native_only',
                (False, False): 'neither',
            }[(a['correct'], b['correct'])]
        ] += 1
        if a['correct'] and b['correct']:
            deltas.append(b['speech_end_to_return_ms'] - a['speech_end_to_return_ms'])
    results = {}
    for scale in (100, 125):
        g = groups[scale]
        results[str(scale)] = dict(
            trials=len(g),
            clicks=sum(r['clicks'] for r in g),
            success=sum(r['correct'] for r in g),
            faults=sum(r['fault'] for r in g),
            clicked_without_success=sum(bool(r['clicks']) and not r['correct'] for r in g),
            success_by_width={
                w: sum(r['correct'] for r in g if r['width'] == w) for w in sorted(WIDTHS)
            },
            nonclicks=dict(Counter(r['reason'] for r in g if not r['clicks'])),
            visual_tokens=quantiles([r['tokens'] for r in g if r['tokens'] is not None]),
            first_image_ms=quantiles([r['visual_ms'] for r in g]),
            successful_speech_end_to_return_ms=quantiles(
                [r['speech_end_to_return_ms'] for r in g if r['correct']]
            ),
        )
    return dict(
        conditions=results,
        pairs=dict(pairs),
        matching_audio_keys=audio_match,
        paired_delta_ms=quantiles(deltas),
    )


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('file', type=Path, nargs='?', default=ROOT / 'results/scale-windows.json')
    print(json.dumps(verify(json.loads(p.parse_args().file.read_text('utf8'))), indent=2))
