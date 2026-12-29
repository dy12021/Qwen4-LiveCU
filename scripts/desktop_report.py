"""Embed only the measured positions, times, and private QA images in an offline report."""

from pathlib import Path
import json, argparse, struct, base64

root = Path(__file__).resolve().parents[1]


def picture(path):
    data = path.read_bytes()
    assert data[:8] == b'\x89PNG\r\n\x1a\n'
    return 'data:image/png;base64,' + base64.b64encode(data).decode('ascii')


def load(folder, dual):
    def read(name):
        return json.loads((folder / name).read_text('utf8'))

    effects = read('effects.json')
    bounds = read('expected.json')
    assert effects['desktop'] == 'private-composite' and effects['physical_input'] is False
    assert effects['length'] == 121 and effects['find']['effect'] and effects['yes']['effect']
    assert effects['yes']['result'] == 6 and not read('ok.json')['jsErrors']
    displays = effects['monitors']
    assert len(displays) == (2 if dual else 1)
    ox, oy = min(m[0] for m in displays), min(m[1] for m in displays)
    w, h = struct.unpack('>2I', (folder / 'layout.png').read_bytes()[16:24])
    assert (w, h) == (max(m[2] for m in displays) - ox, max(m[3] for m in displays) - oy)
    logs = [json.loads(s) for s in (folder / 'events.jsonl').read_text('utf8').splitlines()]
    previews = [e for e in logs if e['event'] == 'preview']
    clicks = [e for e in logs if e['event'] == 'clicked']
    assert len(previews) == 4 and all(e['manual'] for e in clicks)
    assert [e['tag'] for e in clicks] == [previews[1]['tag'], previews[3]['tag']]
    assert any(e.get('reason') == 'stop' and e['event'] == 'declined' for e in logs)
    stages = []
    for i, (e, name) in enumerate(zip(previews, ['before-move', 'review-left', 'repeat-left', 'review-right'])):
        stream = [k for k in logs if k.get('tag') == e['tag']]
        start = next(k for k in stream if k['event'] == 'onset')['time']
        final = next((k for k in stream if k['event'] == 'speech' and k['final']), None)
        origin = final['last_voice'] if final else start
        prediction = next(k for k in stream if k['event'] == 'prediction' and k['final'])
        focus = prediction['focus'] or {}
        x, y = e['screen']
        assert [x - ox, y - oy] == e['point'] == prediction['point']
        a, b, c, d = bounds['yes' if i == 3 else 'find']
        assert a <= x < c and b <= y < d
        if i in [0, 2]:
            nxt = next(k for k in logs if k['time'] > e['time'] and k['event'] in ('stop', 'clicked', 'onset'))
            assert nxt['event'] == 'stop' and nxt['reason'] == ('changed' if i == 0 else 'manual')
        assert (final is not None) == (i != 3)
        stages.append(
            dict(
                point=e['point'],
                xy=e['screen'],
                raw=focus.get('initial', e['point']),
                latency=round((e['time'] - origin) * 1000),
                review=picture(folder / (name + '.png')),
            )
        )
    return dict(
        width=w,
        height=h,
        offset=[ox, oy],
        screens=displays,
        layout=picture(folder / 'layout.png'),
        steps=stages,
        selection=[effects['find'][mode]['selection'] for mode in ('before', 'after')],
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('single', type=Path)
    ap.add_argument('dual', type=Path)
    ap.add_argument('out', type=Path)
    a = ap.parse_args()
    data = [load(a.single, False), load(a.dual, True)]
    doc = (root / 'desktop.html').read_text('utf8')
    blob = json.dumps(data, separators=(',', ':'))
    assert '<' not in blob
    tag = '<script type="application/json" id="evidence">'
    first, sep, rest = doc.partition(tag)
    assert sep and '</script>' in rest
    out = first + tag + blob + '</script>' + rest.split('</script>', 1)[1]
    with a.out.open('x', encoding='utf8', newline='\n') as f:
        f.write(out)
    print('Embedded 8 checked proposals and 10 images in', len(out.encode()), 'bytes')


if __name__ == '__main__':
    main()
