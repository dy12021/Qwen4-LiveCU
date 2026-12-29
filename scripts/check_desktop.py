"""Recompute location and effect outcomes from the distributed, de-identified CSVs."""

from pathlib import Path
import csv, json, statistics, collections

root = Path(__file__).resolve().parents[1] / 'results'


def rows(name):
    with (root / ('desktop-' + name + '.csv')).open(encoding='utf8', newline='') as f:
        return list(csv.DictReader(f))


def nums(data):
    return tuple(int(x) for x in data.split())


def valid(xy, bounds):
    if not bounds:
        return not xy
    if not xy:
        return False
    x, y = nums(xy)
    l, t, r, b = nums(bounds)
    return l <= x < r and t <= y < b


def times(data):
    if not data:
        return None
    p95 = statistics.quantiles(data, n=100, method='inclusive')[94] if len(data) > 1 else data[0]
    return dict(median=round(statistics.median(data), 2), p95=round(p95, 2))


def locations():
    data = rows('locations')
    sets = collections.defaultdict(list)
    seen = set()
    for r in data:
        key = r['group'], r['case']
        assert key not in seen
        seen.add(key)
        w, h = int(r['width']), int(r['height'])
        for p in ('global_xy', 'packed_xy', 'review_xy'):
            if r[p]:
                x, y = nums(r[p])
                assert 0 <= x < w and 0 <= y < h
        if r['bounds']:
            l, t, u, b = nums(r['bounds'])
            assert 0 <= l < u <= w and 0 <= t < b <= h
        else:
            assert r['group'] in ('challenge','repeated-challenge') and r['label'].startswith('absent-')
        a, b = valid(r['global_xy'], r['bounds']), valid(r['review_xy'], r['bounds'])
        assert a == int(r['initial_ok']) and b == int(r['final_ok'])
        assert len(r['layout_sha256']) == 64
        r.update(before=a, after=b)
        name = r['group']
        if name in ('challenge','repeated-challenge'):
            name += '-present' if r['bounds'] else '-absent'
        sets[name].append(r)
    expected = {
        'earlier-A': 80,
        'earlier-B': 56,
        'primary': 80,
        'extra': 56,
        'challenge-present': 36,
        'challenge-absent': 12,
        'repeat-A': 80,
        'repeat-B': 56,
        'repeated-challenge-present': 36,
        'repeated-challenge-absent': 12,
    }
    assert {k: len(g) for k, g in sets.items()} == expected
    sets['paired'] = sets['primary'] + sets['extra']
    sets['repeated'] = sets['repeat-A'] + sets['repeat-B']
    sets['previous'] = sets['earlier-A'] + sets['earlier-B']

    def key(r):
        return tuple(r[k] for k in ('mode', 'label', 'bounds', 'layout_sha256'))

    identical = collections.Counter(map(key, sets['paired'])) == collections.Counter(map(key, sets['previous']))
    summary = {}
    for name, group in sets.items():
        no_proposal = sum(not r['review_xy'] for r in group)
        total = len(group)
        after = sum(r['after'] for r in group)
        summary[name] = dict(
            total=total,
            before=sum(r['before'] for r in group),
            after=after,
            no_proposal=no_proposal,
            incorrect_point=total - no_proposal - (after if group[0]['bounds'] else 0),
            fixed=sum(not r['before'] and r['after'] for r in group),
            regressed=sum(r['before'] and not r['after'] for r in group),
            detail_ms=times([float(r['detail_ms']) for r in group]),
        )
    return summary, identical


def responses(name='response'):
    data = rows(name)
    by_run = collections.defaultdict(list)
    for r in data:
        by_run[r['run']].append(r)
    if name=='initial-response':
        assert set(by_run)==set('ABCD')
        return {code: response_block(block) for code,block in by_run.items()}
    assert set(by_run)=={'E'}
    return response_block(data)


def response_block(data):
    assert len(data) == 24 and [int(r['i']) for r in data] == list(range(24))
    correct = []
    for r in data:
        assert int(r['joint']) in (0, 1)
        pressed = bool(int(r['pressed']))
        hit = bool(r['bounds'] and valid(r['screen_xy'], r['bounds']))
        assert not pressed or (hit and int(r['child_match']))
        if pressed:
            assert (
                float(r['decision_ms']) <= float(r['press_ms']) <= float(r['click_ms']) <= float(r['effect_ms'])
            )
            assert abs(float(r['trigger_ms']) - float(r['visible_ms']) - float(r['click_ms'])) < 0.003
            n = int(r['length'])
            if r['goal'] == 'Find Next':
                a, b = nums(r['selection'])
                effect = b - a == 4 and n == 121
            elif r['goal'] == 'Count':
                effect = int(r['status_pixels']) > 30 and n == 121
            elif r['goal'] == 'Replace':
                effect = n == 123
            elif r['goal'] == 'Replace All':
                effect = n == 129
            else:
                raise ValueError('Unknown goal')
            if effect:
                correct.append(r)
            assert effect == bool(int(r['success']))
        else:
            assert not r['click_ms'] and not int(r['success'])
        assert (r['outcome'] == 'verified') == bool(int(r['success']))
    assert all(sum(r['goal'] == k for r in data) == 6 for k in ['Count', 'Replace', 'Replace All', 'Find Next'])
    return dict(
        total=len(data),
        joint=sum(int(r['joint']) for r in data),
        correct=len(correct),
        pressed=sum(int(r['pressed']) for r in data),
        outcomes=dict(collections.Counter(r['outcome'] for r in data)),
        **{
            k: times([float(r[k]) for r in correct])
            for k in ('decision_ms', 'script_ms', 'press_ms', 'click_ms', 'effect_ms')
        },
    )


def sessions():
    data = rows('session')
    runs = collections.defaultdict(list)
    for row in data:
        runs[row['run']].append(row)
    assert runs
    out = {}
    for run, group in runs.items():
        assert len(group) == 32
        changes = 0
        for layout in ('large', 'dual'):
            seq = [r for r in group if r['layout'] == layout]
            assert [int(r['step']) for r in seq] == list(range(16))
            assert sum(r['source'] == 'veto' for r in seq) == 1
            previous_n, previous_xy, sent, rolls = 121, (28, 32), 0, 0
            for r in seq:
                label, result = r['goal'], r['outcome']
                was = int(r['prev_length'])
                now = int(r['length'])
                old, new = nums(r['prev_selection']), nums(r['selection'])
                assert was == previous_n and old == previous_xy
                previous_n, previous_xy = now, new
                ok = bool(r['bounds'] and valid(r['screen_xy'], r['bounds']) and int(r['child_match']))
                if int(r['pressed']):
                    sent += 1
                    assert ok and r['source'] != 'veto' and int(r['stale_rejected'])
                    assert float(r['decision_ms']) <= float(r['click_ms'])
                    if label == 'Find Next':
                        effect = now == was and new != old and new[1] - new[0] == 4
                    elif label == 'Replace':
                        effect = now == was + 2
                    elif label == 'Close':
                        effect = bool(int(r['closed']))
                    elif label == 'Yes':
                        effect = int(r['result']) == 6
                    else:
                        raise ValueError(label)
                    assert (result == 'verified') == effect
                    if r['source'] in ('repeat', 'replace', 'find'):
                        assert 0 <= float(r['last_audio_ms']) <= float(r['after_voice_ms'])
                        assert float(r['after_voice_ms']) < float(r['click_ms'])
                else:
                    assert result != 'verified' and not r['click_ms']
                    assert old == new and was == now
                    if result == 'revoked':
                        assert r['source'] == 'veto' and ok and int(r['stale_rejected'])
                assert int(r['committed']) == sent
                assert int(r['retained']) <= sent and int(r['rollovers']) >= rolls
                rolls = int(r['rollovers'])
            changes += rolls
        ops = [r for r in group if r['source'] != 'veto']
        good = [r for r in ops if r['outcome'] == 'verified']
        spoken = [r for r in good if r['after_voice_ms']]
        repeat = [r for r in ops if r['source'] == 'repeat']
        out[run] = dict(
            actions=len(ops),
            correct=len(good),
            pressed=sum(int(r['pressed']) for r in group),
            revoked=sum(r['outcome'] == 'revoked' for r in group),
            rollovers=changes,
            outcomes=dict(collections.Counter(r['outcome'] for r in group)),
            repeats=len(repeat),
            repeat_correct=sum(r['outcome'] == 'verified' for r in repeat),
            spoken_success=len(spoken),
            after_voice_ms=times([float(r['after_voice_ms']) for r in spoken]),
            text_ms=times([float(r['click_ms']) for r in good if r['source'] == 'text']),
        )
    return out


if __name__ == '__main__':
    summary, matched = locations()
    print(
        json.dumps(
            dict(
                locations=summary,
                identical_layouts=matched,
                response=responses(),
                initial_response=responses('initial-response'),
                session=sessions(),
            ),
            ensure_ascii=False,
            indent=2,
        )
    )
