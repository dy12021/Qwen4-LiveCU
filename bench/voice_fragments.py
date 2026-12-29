"""Hesitation after a verb. CPU replay only, see VOICE.md."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bench.voice_room import evaluate
from bench.voice_audit import as_pcm
from livecu.pcm import FRAME, extent, read, trim
from livecu.speech import Frontend
from scripts.voice_samples import SPEAKERS

BASE = ROOT / 'data' / 'fragments12'
SPLITS = (
    ('请帮我点一下', '预览大图'),
    ('麻烦帮我按一下', '查找下一个'),
    ('能不能帮我选中', '第二个文件夹'),
    ('帮我点击', '左上角的输入框'),
    ('点一下右边窗口里的', '取消按钮'),
    ('可以帮我选择', '下面的字号'),
)
STOP = '先别点了'


def clip(voice, text):
    name = hashlib.sha256(f'{voice}/{text}'.encode()).hexdigest()[:16]
    return dict(voice=voice, rate=0, file=name + '.wav', text=text)


def prepare():
    BASE.mkdir(exist_ok=True, parents=True)
    prompts = [s for pair in SPLITS for s in pair] + [STOP]
    rows = [clip(v, s) for v in SPEAKERS for s in prompts]
    spec = BASE.with_suffix('.json')
    spec.write_text(json.dumps(dict(utterances=rows), ensure_ascii=False, indent=1), 'utf8')
    subprocess.run(['powershell.exe', '-NoProfile', '-File', str(ROOT / 'scripts/winrt.ps1'),
                    '-Manifest', str(spec), '-Folder', BASE.name], check=True)


def stream(timed=False):
    def load(s):
        return trim(read(BASE / clip(voice, s)['file']), 120, 90)

    i = 0
    for voice, db in zip(SPEAKERS, (0, -28, -14)):
        for left, right in SPLITS:
            a = load(left)
            for kind, text in [('unfinished', ''), ('ask', right), ('stop', STOP)]:
                x = a
                if text:
                    b = load(text)
                    x = np.r_[a[:extent(a)[1]], np.zeros(16 * 820, 'f4'), b[extent(b)[0]:]]
                end = extent(x)[1]
                x = np.pad(x * np.float32(10**(db / 20)),
                           (0, FRAME * (-(-len(x) // FRAME) + 90) - len(x)))
                if db < 0:
                    x += np.random.default_rng(9400 + i).normal(0, .00028, len(x)).astype('f4')
                row = dict(case='phrase', i=i, kind=kind, voice=voice, db=db, text=left + text)
                if timed:
                    row.update(end=end, gap=820 if text else 0)
                yield row, as_pcm(x)
                i += 1


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Use Python without -O')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare', action='store_true')
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    if args.prepare:
        prepare()
    if args.out:
        front = Frontend('cpu', ('smart',))
        rows = list(evaluate(front, list(stream()), True))
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open('x', encoding='utf8', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
            writer.writeheader()
            writer.writerows(rows)
        for group in ('unfinished', 'ask', 'stop'):
            part = [r['decisions'].split() for r in rows if r['kind'] == group]
            print(group, len(part), 'splits', sum(len(p) > 1 for p in part),
                  'requests', sum(p.count('target') for p in part))
    elif not args.prepare:
        parser.error('Use --prepare or --out FILE')
