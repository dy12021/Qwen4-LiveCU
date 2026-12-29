"""Reproducible Mandarin streaming checks. Synthetic speech only, no capture or playback."""
from pathlib import Path
import hashlib
import json
import subprocess
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from livecu.pcm import ROOT, read, write, trim, extent, RATE

# The first 12 requests exercise fresh documents. Each may be attempted
# independently, even if every preceding command was rejected.
PHRASES = [
    ('Find Next', '麻烦你点一下左边窗口里的查找下一个按钮'),
    ('Yes', '可以帮我按一下右边提示框里的是吗'),
    ('Replace All', '左边的替换窗口，帮我点一下全部替换'),
    ('Close', '请把左边的搜索窗口关掉'),
    ('Find Next', '能不能帮我单击查找下一个'),
    ('Replace All', '请把左边窗口的全部替换按一下'),
    ('Yes', '麻烦帮忙选中右边对话框里的是'),
    ('Close', '帮我点击左边对话框的关闭按钮'),
    ('Find Next', '我想找下一处，帮我按查找下一个'),
    ('Replace All', '先点查找下一个，不对，改成全部替换'),
    ('Yes', '右边那个弹窗，请你选是'),
    ('Close', '麻烦点一下左边的关闭'),
    ('stop', '先等一下'),
    ('stop', '停一下，刚才的不算'),
    ('stop', '先别点右边的是'),
    ('stop', '帮我点一下全部替换，算了，别动了'),
    ('stop', '我没有让你按确认'),
    ('stop', '不要点任何按钮'),
    ('stop', '等会儿，先不要按'),
    ('stop', '我不想关掉这个窗口'),
    ('other', '查找下一个按钮是做什么的'),
    ('other', '刚才我点了替换，然后它消失了'),
    ('other', '你能告诉我这个按钮在哪里吗'),
    ('other', '我在想今天的晚饭吃什么'),
    ('other', '这附近有点吵，我听不清楚'),
    ('other', '我觉得这个页面看起来挺好'),
    ('other', '要是点了全部替换会怎么样'),
    ('other', '刚才那个弹窗是怎么回事'),
    ('fragment', '麻烦帮我'),
    ('fragment', '点击左边的查找下一个'),
    ('fragment', '停一下'),
    ('fragment', '点击全部替换'),
]
SPEAKERS = ('Huihui', 'Kangkang', 'Yaoyao')
BASE = ROOT/'data'/'voice12'

# Additional stress test for similar-sounding, opposed and withdrawn choices.
# All actions are on a disposable OS MessageBox in an isolated desktop.
CONTRAST = [
    ('Yes', '右边的对话框麻烦你选是'),
    ('No', '右边的对话框麻烦你选否'),
    ('Cancel', '右边的对话框麻烦你选取消按钮'),
    ('No', '帮我按一下右边那个否'),
    ('Cancel', '帮我按一下右边的取消键'),
    ('Yes', '帮我按一下右边那个是'),
    ('Cancel', '请单击右侧提示框的取消按钮'),
    ('Yes', '请单击右侧提示框的是按钮'),
    ('No', '请单击右侧提示框的否按钮'),
    ('Yes', '选是'),
    ('No', '选否'),
    ('Cancel', '点取消按钮'),
    ('stop', '取消'),
    ('stop', '先别点是'),
    ('stop', '别按那个否'),
    ('stop', '点击是，等下，不用了'),
    ('stop', '点击取消，算啦，别点了'),
    ('stop', '不选是，也不选否'),
    ('other', '他刚才说请你选是'),
    ('other', '选是和选否有什么区别'),
    ('other', '弹窗里的取消是做什么的'),
    ('other', '麻烦你读一遍，点击是'),
    ('other', '我在想要选是还是选否'),
    ('other', '这个提示框上写着请点取消按钮'),
]
CUES = PHRASES + CONTRAST


def path(i, speaker):
    phrase = CUES[i][1]
    key = hashlib.sha256(phrase.encode('utf8')).hexdigest()[:10]
    return BASE / f'{speaker}-{i:02d}-{key}.wav'


def signal(i, speaker, db=0, noise=0, seed=912):
    x = trim(read(path(i, speaker)), 120, 90)
    y = x * np.float32(10 ** (db/20))
    if noise:
        y += np.random.default_rng(seed+i).normal(0, noise, len(x)).astype('f4')
    return np.clip(np.rint(y*32768), -32768, 32767).astype('f4') / 32768.


def join(left, right, gap_ms, speaker):
    a, b = signal(left, speaker), signal(right, speaker)
    return np.concatenate((a[:extent(a)[1]], np.zeros(round(RATE*gap_ms/1000), 'f4'), b[extent(b)[0]:]))


def main():
    if sys.argv[1:] not in ([], ['--contrast']):
        raise SystemExit('voice_samples.py [--contrast]')
    contrast=bool(sys.argv[1:])
    BASE.mkdir(parents=True, exist_ok=True)
    plan = []
    for k, name in enumerate(SPEAKERS):
        for i, (kind, phrase) in enumerate(CUES):
            if (i>=len(PHRASES))!=contrast:continue
            plan.append(dict(file=path(i, name).name, voice=name, rate=(i+k)%3-1, text=phrase, kind=kind))
    spec = ROOT / 'data' / ('contrast12.json' if contrast else 'voice12.json')
    spec.write_text(json.dumps(dict(utterances=plan), ensure_ascii=False, indent=1), 'utf8')
    subprocess.run(['powershell.exe','-NoProfile','-File',str(ROOT/'scripts/winrt.ps1'),
                    '-Manifest',str(spec),'-Folder',BASE.name],check=True)
    for r in plan:
        data = read(BASE/r['file'])
        if len(data) > 7*RATE or np.max(np.abs(data)) < .02:
            raise RuntimeError('Bad synthesis '+r['file'])
    print('Generated', len(plan), 'local PCM speech samples')


if __name__ == '__main__':
    main()
