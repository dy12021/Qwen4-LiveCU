"""All 76 Audio-CMN command clips on real private Win32 buttons.

Audio-CMN (2015), Yue Tan, Nicolas Vion, Hugo Pierre Lopez, CC BY-SA 4.0.
Local files only. No capture of the user's microphone, screen or pointer.
A single spoken word refers to a literal button label. Direction terms may
be ambiguous. Keep those failures. Never treat an abstention as a hit.
"""
from isolated import require_private
desk_name=require_private()
from pathlib import Path
import argparse,contextlib,hashlib,json,os,queue,random,re,sys
import numpy as np
import cv2,psutil

import voice_new_controls as controls
from editor import ROOT,dpi,gui,con,pid,Window,PrivateApp,until,textof
from desktop_fixture import PrivateDesktop
from desktop_session import one
from livecu.engine import engines
from livecu.speech import Frontend
from livecu.pcm import trim,extent
from voice_audit import resample,as_pcm
from voice_scene import PacedController,QuietInput,LostTurn,observe


def entries(root):
    folder=root/'data/mandarin'
    data=json.loads((folder/'index.json').read_text('utf8'))
    assert data['source'].rstrip('/')=='https://github.com/hugolpz/audio-cmn'
    records=[r for r in data['rows'] if r['group']=='command']
    assert len(records)==len({r['text'] for r in records})==76
    random.Random(34471).shuffle(records)
    for r in records:
        assert re.fullmatch(r'hsk-\d{3}\.mp3',r['file'])
        path=folder/r['file']
        assert path.is_file() and not path.is_symlink()
        content=path.read_bytes()
        assert hashlib.sha1(b'blob '+str(len(content)).encode()+b'\0'+content).hexdigest()==r['git']
    return records


def page_rows(records,page):
    assert 0<=page<7
    return [records[(12*page+i)%len(records)] for i in range(12)]


def configure(records,page):
    selected=page_rows(records,page)
    controls.CASES=[(r['text'],r['text']) for r in selected]
    controls.ORDER=list(range(12))
    random.Random(2810+page).shuffle(controls.ORDER)
    assert len(set(controls.CASES))==12


@contextlib.contextmanager
def window(records,page,root,folder):
    require_private()
    configure(records,page)
    folder.mkdir(exist_ok=False)
    title='LiveCU QA '+folder.parent.name+' '+str(page)
    proc=PrivateApp([str(Path(sys.executable).with_name('pythonw.exe')),'-B','-X','utf8',
                     str(Path(__file__).resolve()),'--fixture',title,str(root),str(page)],ROOT/'bench',desk_name)
    h=None
    try:
        h=until(lambda:gui.FindWindow('LiveCUWordFixture',title))
        assert pid(h)==proc.pid or psutil.Process(pid(h)).ppid()==proc.pid
        w=Window(h,pid(h))
        until(lambda:gui.IsWindowVisible(h))
        path=folder/'surface.json'
        path.write_text(json.dumps(dict(monitors=[[0,0,1920,1080]],apps=[[h,w.owner]],desktop=desk_name)),'utf8')
        os.environ['LIVE_TEST_LAYOUT']=str(path.resolve())
        desk=PrivateDesktop(exclude=())
        desk.settle_clients=True
        btn=controls.Buttons(w)
        for label,_ in controls.CASES:
            btn.score_setup(label)
            assert textof(btn.goal)==label
        assert cv2.imwrite(str(folder/'buttons.png'),w.capture().bgr)
        yield desk,btn
    finally:
        if h and gui.IsWindow(h):gui.PostMessage(h,con.WM_CLOSE,0,0)
        proc.wait(5)
        os.environ.pop('LIVE_TEST_LAYOUT',None)


def trial(q,v,front,desk,buttons,index,record,mode,data,out,page):
    x=trim(resample(data/'data/mandarin'/record['file']),120,90)
    before=len(desk.sent)
    assert controls.CASES[index][0]==record['text']
    entry=dict(i=index,corpus_key='index'+str(record['id']),source='human',mode=mode,
               speaker='CMN',goal=record['text'],text=record['text'],page=page,
               pressed=False,pcm_sha256=hashlib.sha256(as_pcm(x).tobytes()).hexdigest())
    events=queue.Queue()
    with PacedController(q,v,front,desk,mode=mode,notify=events.put) as ctrl:
        ctrl.video.latest(timeout=10)
        ctrl.real_end=extent(x)[1]
        ctrl.noise=0
        ctrl.seed=324+index
        try:
            entry['outcome']=one(ctrl,events,None,buttons,None,{'human':x},entry)
        except QuietInput:entry['outcome']='no speech'
        except LostTurn as exc:entry['outcome']=str(exc)
        except (queue.Empty,TimeoutError):entry['outcome']='timeout'
        observe(entry,ctrl)
        assert len(desk.sent)-before==int(entry['pressed'])==ctrl.policy.done
        if entry['pressed']:
            assert entry['child_match'] and entry['hit']
            entry['status']=buttons.effect
            entry['previous_count']=buttons.before
        ctrl.stop('private test over')
    with (out/'trials.jsonl').open('a',encoding='utf8') as f:
        print(json.dumps(entry,ensure_ascii=False),file=f)
    print(page,index,mode,entry['text'],entry['outcome'],entry.get('e2e_ms'),flush=True)


def main():
    dpi()
    if sys.argv[1]=='--fixture':
        configure(entries(Path(sys.argv[3])),int(sys.argv[4]))
        controls.fixture(sys.argv[2])
        return
    p=argparse.ArgumentParser()
    p.add_argument('tag')
    p.add_argument('--data-root',type=Path,default=ROOT)
    p.add_argument('--layout',action='store_true')
    p.add_argument('--page',type=int,choices=range(7))
    args=p.parse_args()
    out=ROOT/'results'/args.tag
    out.mkdir(exist_ok=False)
    data=args.data_root.resolve()
    records=entries(data)
    pages=[args.page] if args.page is not None else list(range(7))
    if args.layout:
        for page in pages:
            with window(records,page,data,out/f'panel-{page}') as (desk,btn):
                assert not desk.sent
        print('Layouts verified without executing any actions',pages,flush=True)
        return
    with engines('human-'+args.tag) as (q,v):
        front=Frontend('cuda:0',('smart',))
        for page in pages:
            with window(records,page,data,out/f'panel-{page}') as (desk,buttons):
                for i,record in enumerate(records[page*12:page*12+12]):
                    modes=('smart','direct') if i%2 else ('direct','smart')
                    for mode in modes:
                        trial(q,v,front,desk,buttons,i,record,mode,data,out,page)


if __name__=='__main__':main()
