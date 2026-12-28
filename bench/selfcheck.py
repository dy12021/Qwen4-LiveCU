"""Fast offline contract checks. No microphone, model, window acquisition or OS actions."""
import unittest,json,sys,hashlib,threading,struct,dataclasses
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from livecu.pcm import *
from livecu.speech import Segmenter,PCMInput,Signal
from livecu.engine import Part,audio_part
from livecu.policy import Permit,Policy,ViewChanged,Candidate,parse_xy
from livecu.window import Frame
from livecu.video import Observation,changes,unchanged
class Owner:
    ctx=8192
    def __init__(self):self.stops=[]
    def interrupt(self,old):
        self.stops.append(old)
        return True
    def prompt(self,*a):return [Part((1,))]*3
    def user(self,items):return [Part((99,)*34)]
    def infer(self,parts,*args,**kwargs):return dict(output='500,400',finish='stop')
    def history_reply(self,*args):return Part((2,3))
class Test(unittest.TestCase):
    def test_mode_selection(self):
        from tempfile import TemporaryDirectory
        from livecu.installed import CONFIG, SENSE, installed_modes
        with TemporaryDirectory() as directory:
            root=Path(directory)
            self.assertEqual(installed_modes(root),())
            (root/'qwen3-aut.safetensors').touch()
            for mode in ('direct','word','varied'):
                for key in ('projector','targets','gate'):
                    name=CONFIG['modes'][mode][key]
                    if name:
                        with (root/name).open('wb') as f:
                            f.truncate(CONFIG['files'][name]['bytes'])
                self.assertIn(mode,installed_modes(root))
            (root/'bridge-varied.safetensors').write_bytes(b'broken')
            self.assertEqual(set(installed_modes(root)),{'direct','word'})
            (root/'domain-balanced.safetensors').unlink()
            self.assertEqual(installed_modes(root),('word',))
            for name in SENSE:(root/name).touch()
            self.assertEqual(set(installed_modes(root)),{'word','free'})
    def test_coordinates(self):
        for x in ['409,237','409，237','x,y: 409,237','x,y\n409,237','x 409, y 237','[409,237]','(409, 237)','x:409,y:237','x=409, y=237']:
            self.assertEqual(parse_xy(dict(finish='stop',output=x)),(409,237))
        for x in ['409','NONE','0,0','-1,2','1000,1','12,14 extra','[12,14)','12,14\n34,20','1.5,2','1,2,3','x4y2','2,3 <click>','999,1#foo','1,000,2','０,1']:
            self.assertIsNone(parse_xy(dict(finish='stop',output=x)),x)
        for value in ('cancel','length','error'):
            self.assertIsNone(parse_xy(dict(finish=value,output='10,20')))
    def test_audio_packet(self):
        x=np.zeros((3,2048),'f4')
        p=audio_part(x)
        self.assertEqual((p.ids,p.kind,p.n),((248076,)*3,'audio',3))
        self.assertEqual(struct.unpack('<5i',p.payload[:20]),(0x31415543,3,3,1,2048))
        x[0,1]=.00003
        self.assertNotEqual(p.key,audio_part(x).key)
        for y in [np.full_like(x,np.nan),np.zeros((0,2048),'f4'),np.zeros((257,2048),'f4')]:
            with self.assertRaises(ValueError):audio_part(y)
    def test_driver_conversion(self):
        for hz in (16000,44100,48000,96000):
            for ch in (1,2):
                # Arbitrary packet sizes, not already 20 ms frames.
                driver=PCMInput(hz,ch)
                raw=np.repeat(np.rint(15000*np.sin(np.arange(hz)*(2*np.pi*400/hz))).astype('<i2'),ch)
                frames=[]
                for off in range(0,len(raw),511*ch):
                    frames.extend(driver.blocks(raw[off:off+511*ch].tobytes()))
                self.assertIn(len(frames),(49,50))
                self.assertTrue(all(a.shape==(FRAME,) and np.isfinite(a).all() for a in frames))
                value=np.concatenate(frames)
                peak=np.argmax(abs(np.fft.rfft(value)))*RATE/len(value)
                self.assertLess(abs(400-peak),2.)
    def test_vad_and_retraction(self):
        signal=[];tags=[];activity=[]
        seg=Segmenter(lambda t:tags.append(t) or len(tags),signal.append,on_activity=activity.append)
        x=np.ones(FRAME,'f4')
        seg.push(x*.003)
        self.assertTrue(activity and not tags)
        for _ in range(25):seg.push(.1*x)
        for _ in range(9):seg.push(0*x)
        self.assertTrue(any(p.stable for p in signal))
        self.assertTrue(all(not p.final for p in signal))
        for _ in range(20):seg.push(.1*x)
        for _ in range(seg.tail):seg.push(0*x)
        self.assertEqual([p.tag for p in signal if p.final],[1])
        self.assertEqual(signal[-1].reason,'')
        seg.push(.05*x);seg.finish()
        self.assertEqual(signal[-1].reason,'too short')
        for _ in range(400):seg.push(.05*x)
        seg.finish()
        self.assertEqual(signal[-1].reason,'too long')
        with self.assertRaises(ValueError):seg.push(x*np.inf)
    def test_long_midphrase_pause(self):
        events=[];starts=[]
        def onset(t):
            starts.append(t)
            return len(starts)
        seg=Segmenter(onset,events.append,on_resume=onset)
        a=np.ones(FRAME,'f4')
        for level,count in ((.07,20),(0.,31),(.05,19),(0.,34)):
            for _ in range(count):seg.push(a*level)
        self.assertEqual([x.tag for x in events if x.final],[2])
        self.assertEqual([x.tag for x in events if x.stable],[1,2])
        self.assertGreater(events[-1].ms,1350)
    def test_single_use(self):
        g=Permit(Owner());first=g.new();second=g.new()
        self.assertFalse(g.take(first))
        got=[]
        workers=[threading.Thread(target=lambda:got.append(g.take(second))) for _ in range(18)]
        for w in workers:w.start()
        for w in workers:w.join()
        self.assertEqual(sum(got),1)
        self.assertFalse(g.valid(g.cancel()))
    def test_snapshot_and_revalidation(self):
        a=np.zeros((90,100,3),np.uint8);a[:,:30]=255
        f=Frame(a,0.,.03,(0,0,100,90),7,20)
        moved=dataclasses.replace(f,rect=(2,2,100,90))
        g=dataclasses.replace(f,bgr=a.copy());g.bgr[29:42,43:57]=255
        self.assertTrue(unchanged(f,f,(50,36)))
        self.assertFalse(unchanged(f,moved,(50,36)))
        self.assertFalse(unchanged(f,g,(50,36)))
        self.assertGreater(changes(f,g),.001)
        q=Owner();p=Policy(q,max_tokens=155)
        o=Observation(f,Part((8,)),1.,time.perf_counter())
        sig=Signal(None,'text','Find Next','target')
        class Sink:
            hwnd=7;owner=20;frame=f;called=0
            def capture(self,*a):return self.frame
            def click(self,latest,point,gate):
                if not gate():raise InterruptedError()
                self.called+=1
                return {}
        w=Sink()
        for _ in range(21):
            tag=p.gate.new()
            partial=p.predict(tag,o,sig,partial=True)
            with self.assertRaises(ValueError):p.execute(partial,w)
            cand=p.predict(tag,o,sig)
            p.execute(cand,w)
            with self.assertRaises(InterruptedError):p.execute(cand,w)
        self.assertEqual((w.called,p.done),(21,21))
        self.assertGreater(p.rollovers,0)
        self.assertLessEqual(len(p.history),4)
        for wrong in (moved,g):
            w.frame=wrong;cand=p.predict(p.gate.new(),o,sig)
            with self.assertRaises(ViewChanged):p.execute(cand,w)
        self.assertEqual(w.called,21)
        w.frame=f
        cand=p.predict(p.gate.new(),o,sig);cand.ready-=13
        with self.assertRaises(RuntimeError):p.execute(cand,w)
        p.clear()
        self.assertEqual((p.history,p.done),([],0))
    def test_no_discrete_fallback(self):
        p=Policy(Owner())
        x=audio_part(np.ones((1,2048),'f4'))
        o=Observation(None,Part((8,),b'a','image',1),1.,0.)
        for mode in ('direct','word','free'):
            s=Signal(x,mode,'WRONG_LABEL_DO_NOT_EMBED','target')
            items=p.items(o,s)
            self.assertIn(x,items)
            self.assertNotIn(s.preview,''.join(z for z in items if isinstance(z,str)))
    @unittest.skipUnless((ROOT/'samples/samples.json').is_file(), 'run scripts/make_samples.py to exercise synthesized commands')
    def test_bundled_examples(self):
        samples=json.loads((ROOT/'samples/samples.json').read_text('utf8'))
        for target,r in samples.items():
            finals=[]
            s=Segmenter(lambda t:123,lambda p:finals.append(p) if p.final and not p.reason else None)
            for block in chunks(read(ROOT/'samples'/r['wav'])):s.push(block)
            s.finish()
            self.assertEqual(len(finals),1,target)
if __name__=='__main__':unittest.main(verbosity=2)
