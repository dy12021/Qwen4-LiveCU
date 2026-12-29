"""Isolated test driver. An in-memory stereo device replaces the pyaudio module.

The actual application sees a callback-only 48 kHz driver. It can never open a
system microphone, a speaker, or the physical desktop in this test.
"""
from isolated import require_private
require_private()
import os
from pathlib import Path
import sys
import threading
import time
import types

import numpy as np
from scipy.signal import resample_poly

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from livecu.pcm import ROOT, read

out=Path(os.environ['LIVE_VOICE_FIXTURE']).resolve()
assert out.parent==(ROOT/'results').resolve() and out.is_dir()
assert 'pyaudio' not in sys.modules


class Stream:
    def __init__(self,cb):
        self.cb=cb
        self.done=threading.Event()
        self.thread=threading.Thread(target=self.run,daemon=True)
    def start_stream(self):
        self.thread.start()
    def is_active(self):
        return self.thread.is_alive()
    def stop_stream(self):
        self.done.set()
        self.thread.join(1)
    def close(self):
        self.stop_stream()
    def run(self):
        require_private()
        sounds={}
        for key,name,attenuation in [('quiet','longfind',-32),('stop','wait',-40),('find','find',-24)]:
            x=read(ROOT/'samples'/(name+'.wav')) * np.float32(10**(attenuation/20))
            samples=resample_poly(x,3,1)
            sounds[key]=np.rint(samples*32768).clip(-32767,32767).astype('<i2')
        rng=np.random.default_rng(83)
        buf=np.empty(0,'<i2')
        issued=set()
        zero=np.zeros(960,'<i2')
        tick=time.perf_counter()
        while not self.done.is_set():
            status=0
            if not len(buf):
                for k in ['noise','quiet','stop','find','lost','more','unplug']:
                    if k in issued or not (out/('play-'+k)).is_file():continue
                    issued.add(k)
                    (out/('started-'+k)).write_text(str(time.time()),'ascii')
                    if k=='unplug':return
                    if k=='lost':
                        status=2
                        # Deliberately inject a *tail* after the dropped packet.
                        # The user must pause before any new instruction is valid.
                        buf=sounds['find']
                    elif k=='noise':
                        buf=np.rint(rng.normal(0,60,48000)).astype('<i2')
                        buf[100:140]+=12000
                    else:
                        buf=sounds['find' if k=='more' else k]
                    break
            mono=zero
            if len(buf):
                mono=buf[:960];buf=buf[960:]
                if len(mono)<960:mono=np.pad(mono,(0,960-len(mono)))
            packet=np.stack((mono,-mono),axis=1).astype('<i2').tobytes()
            if self.cb(packet,960,None,status)[1]:return
            tick+=.020
            self.done.wait(max(0.,tick-time.perf_counter()))


class Driver:
    def get_device_count(self):return 2
    def get_host_api_info_by_index(self,i):return dict(name='测试')
    def get_device_info_by_index(self,i):
        return dict(index=i,hostApi=0,defaultSampleRate=48000,maxInputChannels=2,
                    name=['仿真线路一','仿真立体声 48 kHz'][i])
    def get_default_input_device_info(self):return self.get_device_info_by_index(0)
    def open(self,**kw):
        require_private()
        assert kw['input'] and kw['input_device_index']==1 and not kw['start']
        if kw['channels']!=2:raise OSError('stereo only')
        assert kw['rate']==48000
        (out/'opened-test-device').touch()
        return Stream(kw['stream_callback'])
    def terminate(self):pass


sys.modules['pyaudio']=types.SimpleNamespace(PyAudio=Driver,paInt16=8,paContinue=0,paComplete=1)
import app,capsule_host


def forbidden(*args,**kwargs):
    raise AssertionError('No desktop access in microphone fixture')


app.Desktop=forbidden
if __name__=='__main__':capsule_host.main()
