"""16 kHz, mono, float32 on entry. WAV test sources and explicit microphone share the same frame interface."""
import numpy as np
import wave,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
RATE=16000
FRAME=320
def read(path):
    with wave.open(str(path),'rb') as f:
        if (f.getframerate(),f.getnchannels(),f.getsampwidth())!=(RATE,1,2):raise ValueError('expected 16k mono PCM s16le')
        return np.frombuffer(f.readframes(f.getnframes()),dtype='<i2').astype('f4')/32768.
def write(path,x):
    with wave.open(str(path),'wb') as f:
        f.setparams((1,2,RATE,0,'NONE','not compressed'))
        f.writeframes(np.clip(np.rint(x*32768),-32768,32767).astype('<i2').tobytes())
def extent(x):
    a=np.flatnonzero(np.abs(x)>max(.008,np.max(np.abs(x))*.025))
    return (int(a[0]),int(a[-1])+1) if len(a) else (0,0)
def trim(x,pre=100,post=120):
    lo,hi=extent(x)
    if hi==0:return np.zeros(RATE//4,dtype='f4')
    return x[max(0,lo-pre*16):hi+post*16].copy()
def chunks(x):
    for i in range(0,len(x),FRAME):
        a=x[i:i+FRAME]
        if len(a)<FRAME:a=np.pad(a,(0,FRAME-len(a)))
        yield a
def pace(x):
    t=time.perf_counter()
    for j,a in enumerate(chunks(x)):
        deadline=t+(j+1)*.020
        rem=deadline-time.perf_counter()
        if rem>0:time.sleep(rem)
        yield time.perf_counter(),a
