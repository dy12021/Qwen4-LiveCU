"""Pair native and 1.25x visual inputs on a disposable editor. Never run on the interactive desktop."""

from isolated import require_private

require_private()
import json, random, sys, time, hashlib
from livecu.detail import Enlarged
from live_run import (
    Controller,
    Editor,
    Panel,
    Frontend,
    engines,
    isolated_only,
    dpi,
    record_voice,
    ROOT,
)
from livecu.pcm import read

CONDITIONS = {
    'longall': 'Replace All',
    'all': 'Replace All',
    'tabs': 'Replace All',
    'replace': 'Replace',
    'find': 'Find Next',
    'count': 'Count',
}
SEED = 91537


class Utterance:
    def __init__(self, name):
        p = ROOT / 'samples' / (name + '.wav')
        self.x = read(p)
        self.meta = dict(name=name, sha256=hashlib.sha256(p.read_bytes()).hexdigest())

    def get(self, *a):
        return self.x, self.meta


def trial(q, v, front, ed, word, seed, scale):
    trace = []
    kind = 'find' if word == 'count' else 'replace'
    with Panel(ed, kind, seed, select=word == 'replace') as b:
        assert b.w.owner == ed.p.pid and ed.length() == 121
        voice = Utterance(word)
        vis = v if scale == 100 else Enlarged(v)
        with Controller(q, vis, front, b.w, notify=trace.append, autocheck=isolated_only) as s:
            obs = s.video.latest(5)
            time.sleep(0.22)
            res = record_voice(s, b, voice, trace, CONDITIONS[word], series='scale')
            pred = next(
                (e for e in reversed(res['trace']) if e['event'] == 'prediction' and e['final']), None
            )
            t = pred['trace'] if pred else {}
            return dict(
                speech=word,
                scale=scale,
                width=obs.frame.rect[2],
                height=obs.frame.rect[3],
                tokens=t.get('current_tokens'),
                visual_ms=round(obs.visual_ms, 3),
                motion_tokens=t.get('joint_tokens'),
                file_sha256=voice.meta['sha256'],
                image_key=(t.get('image_keys') or [''])[0],
                audio_key=(t.get('audio_keys') or [''])[0],
                target=res['target'],
                box=list(b.rect),
                clicks=res['clicks'],
                point=res.get('event', {}).get('at'),
                hit=bool(res['hit']),
                effect=bool(res.get('outcome', {}).get('effect')),
                correct=res['correct'],
                speech_end_to_return_ms=res.get('time_from_last_sound_ms'),
                document_bytes=ed.length(),
                fault=any(e['event'] == 'fault' for e in trace),
                reason=res.get('reason', ''),
            )


def main():
    tag = sys.argv[1]
    blocks = int(sys.argv[2]) if len(sys.argv) == 3 else 2
    assert tag.isalnum() and 1 <= blocks <= 6
    rng = random.Random(SEED)
    plan = []
    for block in range(blocks):
        tasks = [(name, seed) for name in CONDITIONS for seed in range(5)]
        rng.shuffle(tasks)
        for word, seed in tasks:
            # Reverse the within-pair order on the second pass.
            if block % 2 == 0:
                order = [100, 125]
                rng.shuffle(order)
            else:
                order = next(
                    t['scales'][::-1]
                    for t in plan
                    if t['block'] == block and t['word'] == word and t['seed'] == seed
                )
            plan.append(dict(block=block + 1, word=word, seed=seed, scales=order))
    log = ROOT / 'results' / (tag + '.json')
    assert not log.exists()
    rows = []

    def save():
        log.write_text(json.dumps(dict(rng=SEED, plan=plan, rows=rows), indent=1) + '\n', 'utf8')

    save()
    dpi()
    with engines(tag) as (q, v), Editor() as ed:
        front = Frontend('cuda:0', ('direct',))
        for n, pair in enumerate(plan, 1):
            for scale in pair['scales']:
                result = trial(q, v, front, ed, pair['word'], pair['seed'], scale)
                rows.append(dict(pair=n, block=pair['block'], **result))
                save()
                print(
                    len(rows),
                    '/',
                    len(plan) * 2,
                    pair['word'],
                    result['width'],
                    scale,
                    result['correct'],
                    result['point'],
                    result['document_bytes'],
                    flush=True,
                )
                if result['fault']:
                    raise RuntimeError('Capture or inference fault, check recorded rows')
    print('done', len(rows), 'rows', sum(x['correct'] for x in rows), 'correct')


if __name__ == '__main__':
    main()
