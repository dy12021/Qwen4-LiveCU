"""Local, CPU-only speech check. No desktop session, actions or audio files written."""
import math
import queue
import threading
import time
import tkinter as tk
from tkinter import ttk

import numpy as np

from livecu.intent import acoustic_intent
from livecu.listening import input_hint, ready
from livecu.pcm import FRAME, RATE, ROOT, extent, pace, read, trim
from livecu.sense import Sense
from livecu.speech import AsyncSpeech, InputPump, Microphone, Signal, input_choices

BG='#eff3f5'
PAPER='#ffffff'
INK='#152c3d'
MUTED='#54697a'
TEAL='#006b5f'
WARN='#9d3824'
HINT='#e4f4ee'
SAMPLES=('轻声指令','停顿后续说','中途喊停')
VERDICTS={'target':'听到操作请求','stop':'已听到停止或撤回','other':'没有明确的操作请求',
          'incomplete':'请补全要点的对象','too short':'声音太短','too long':'请分句说',
          'uncertain':'没听清，请再说一次'}


def sample(index):
    def load(key):
        return trim(read(ROOT/'samples'/(key+'.wav')),120,90)
    if index==0:
        x=load('find')
        rng=np.random.default_rng(209)
        return x*np.float32(10**(-32/20))+rng.normal(0,.00035,len(x)).astype('f4')
    if index==1:
        x=load('longfind')
        # A short, reproducible pause inside the request, without cutting speech.
        lo,hi=extent(x)
        def level(p):
            return np.mean(np.square(x[p-130:p+130]))
        pos=min(range(lo+(hi-lo)//4,lo+2*(hi-lo)//3,64),key=level)
        return np.concatenate((x[:pos],np.zeros(int(RATE*.38),'f4'),x[pos:]))
    a,b=load('all'),load('wait')
    return np.concatenate((a[:extent(a)[1]],np.zeros(int(RATE*.52),'f4'),b[extent(b)[0]:]))


class Captions:
    """Report only the acoustic transcript and the first-pass intent filter."""
    def __init__(self):
        if not ready():
            raise RuntimeError('缺少本地语音检测器')
        self.head=Sense(captions_only=True)

    def process(self,pcm,mode,partial=False):
        lattice=[]
        _,heard,scores,_=self.head.project(self.head.logits(pcm),lattice=lattice)
        intent,_=acoustic_intent(heard,lattice)
        if not partial and intent not in ('stop','target'):
            withdrawal=self.head.short_stop(pcm,lattice)
            if withdrawal:
                return Signal(None,mode,withdrawal,'stop',dict(first_reading=heard))
        if intent=='target' and (not scores or np.mean(scores)<.58):
            intent='uncertain'
        return Signal(None,mode,heard,intent)

    def prefix(self,pcm,mode):
        return self.process(pcm,mode,partial=True)


class Check:
    def __init__(self,root):
        self.root=root
        self.alive=True
        self.messages=queue.SimpleQueue()
        self.rev=self.turn=0
        self.source=self.audio=self.front=None
        self.devices=[]
        self.demo=-1
        self.finals=0
        self.last=''
        self.level=0
        root.title('LiveCU  ·  本地试音')
        root.geometry('674x546')
        root.minsize(620,530)
        root.configure(bg=BG)
        root.protocol('WM_DELETE_WINDOW',self.close)
        root.bind('<Escape>',lambda _:self.stop())
        root.option_add('*TCombobox*Listbox.font',('Microsoft YaHei UI',-14))
        def label(parent,s,n=14,fg=INK,bold=False,**kw):
            return tk.Label(parent,text=s,fg=fg,bg=parent['bg'],anchor='w',justify='left',
                            font=('Microsoft YaHei UI',-n,'bold' if bold else 'normal'),**kw)
        def panel(parent,bg):
            return tk.Frame(parent,bg=bg)
        def button(parent,s,command,primary=False):
            return tk.Button(parent,text=s,command=command,relief='flat',bd=0,cursor='hand2',
                             font=('Microsoft YaHei UI',-14,'bold'),padx=14,pady=8,
                             fg='white' if primary else TEAL,bg=TEAL if primary else HINT,
                             disabledforeground='#829894',activeforeground='white',
                             activebackground='#00574e',highlightthickness=0)
        header=panel(root,INK)
        header.pack(fill='x')
        label(header,'LiveCU   /   本地试音',20,'white',True).pack(side='left',padx=24,pady=17)
        label(header,'仅使用 CPU    ·    不读屏    ·    不点击',13,'#b9ddd7').pack(side='right',padx=24)
        canvas=panel(root,BG)
        canvas.pack(fill='both',expand=True,padx=24,pady=15)
        inputs=panel(canvas,BG)
        inputs.pack(fill='x')
        self.devices_box=ttk.Combobox(inputs,values=['系统默认麦克风'],state='readonly',
                                      font=('Microsoft YaHei UI',-14))
        self.devices_box.current(0)
        self.devices_box.pack(side='left',fill='x',expand=True,ipady=5)
        self.list_button=button(inputs,'查看设备',self.refresh)
        self.list_button.pack(side='left',padx=8)
        self.toggle=button(inputs,'开启试音',self.toggle_mic,True)
        self.toggle.pack(side='right')
        self.toggle.config(state='disabled')
        card=panel(canvas,PAPER)
        card.pack(fill='both',expand=True,pady=(14,10))
        inner=panel(card,PAPER)
        inner.pack(fill='both',expand=True,padx=20,pady=14)
        status=panel(inner,PAPER)
        status.pack(fill='x')
        self.hint=label(status,'正在准备本地语音识别…',14,TEAL,True)
        self.hint.pack(side='left')
        self.db=label(status,'—  dBFS',13,MUTED)
        self.db.pack(side='right')
        self.meter=tk.Canvas(inner,height=11,bg=PAPER,highlightthickness=0)
        self.meter.pack(fill='x',pady=(12,14))
        self.kind=label(inner,'实时字幕',13,MUTED)
        self.kind.pack(fill='x')
        self.heard=label(inner,'试着说“麻烦帮我点一下查找下一个”',21,INK,True,wraplength=530,height=3)
        self.heard.pack(fill='x')
        self.heard.bind('<Configure>',lambda e:self.heard.config(wraplength=max(450,e.width-8)))
        self.result=label(inner,'识别结果只在本窗口显示，不会发送给操作模型。',14,MUTED)
        self.result.pack(fill='x',pady=(0,7))
        panel(inner,'#e3ebed').pack(fill='x',ipady=1,pady=(4,8))
        self.times=label(inner,'首个字幕   —                  说完至定稿   —',13,MUTED)
        self.times.pack(fill='x')
        tests=panel(canvas,BG)
        tests.pack(fill='x')
        label(tests,'内置样例',14,INK,True).pack(side='left',padx=(0,7))
        self.tests=[]
        for i,title in enumerate(SAMPLES):
            b=button(tests,title,lambda index=i:self.run(index))
            b.config(state='disabled')
            b.pack(side='left',padx=(0,7))
            self.tests.append(b)
        button(tests,'清空',self.clear).pack(side='right')
        self.footer=label(canvas,'样例以原速输入，不发声。试音需要手动开启，按 Esc 停止。声音和字幕不保存。',13,MUTED,
                          wraplength=570,height=2)
        self.footer.pack(fill='x',pady=(5,0))
        self.root.after(40,self.tick)
        threading.Thread(target=self.load,daemon=True,name='Local-captions').start()

    def load(self):
        try:self.messages.put(('loaded',0,Captions()))
        except Exception as exc:self.messages.put(('missing',0,str(exc)))

    def refresh(self):
        if self.audio:return
        try:
            devices=input_choices()
            self.devices_box.configure(values=['系统默认麦克风']+[d.label for d in devices])
            self.devices_box.current(0)
            self.devices=devices
            self.list_button.config(text='刷新设备')
            self.hint.config(text='请选择输入设备，再开启试音' if devices else '没有找到可用的输入设备',fg=TEAL if devices else WARN)
        except Exception as exc:self.problem(exc)

    def problem(self,exc):
        self.stop()
        self.hint.config(text='试音已停止',fg=WARN)
        self.heard.config(text=str(exc).splitlines()[0][:68],fg=WARN)
        self.result.config(text='请检查设备连接和 Windows 麦克风权限。',fg=WARN)

    def clear(self):
        self.heard.config(text='等待新的一句话…' if self.audio else '试着说“麻烦帮我点一下查找下一个”',fg=INK)
        self.kind.config(text='实时字幕')
        self.times.config(text='首个字幕   —                  说完至定稿   —')
        self.result.config(text='这里只检查字幕与断句，不会生成点击。',fg=MUTED)
        self.last=''

    def toggle_mic(self):
        if self.audio:self.stop()
        else:self.run(-1)

    def run(self,index):
        if self.front is None:return
        self.stop()
        self.clear()
        self.demo=index
        rev=self.rev
        send=lambda name,value:self.messages.put((name,rev,value))
        def onset(t):
            self.turn+=1
            send('onset',self.turn)
            return self.turn
        def received(p,s,t):
            send('spoken',(p.tag,p.onset,p.latest,p.final,t,s.preview,s.decision))
        self.began=self.first=None
        self.finals=0
        try:
            self.audio=AsyncSpeech(self.front,'smart',onset,received,lambda e:send('fault',e),on_resume=onset)
            seg=self.audio.segmenter
            if index<0:
                choice=self.devices_box.current()
                if choice<0:raise ValueError('请重新选择输入设备')
                dev=self.devices[choice-1] if choice else None
                self.source=Microphone(seg,lambda e:send('fault',e),device=dev,on_gap=lambda:send('gap',None))
                self.hint.config(text='试音中，正在等待说话',fg=TEAL)
            else:
                src=InputPump(seg,RATE,1,lambda e:send('fault',e),watchdog=6.)
                self.source=src
                src.start()
                self.hint.config(text='样例  /  '+SAMPLES[index]+'    ·    麦克风关闭',fg=TEAL)
                def simulate():
                    try:
                        x=np.pad(sample(index),(0,2*RATE))
                        for _,a in pace(x):
                            if rev!=self.rev or not src.submit(np.clip(np.rint(a*32768),-32768,32767).astype('<i2').tobytes(),FRAME):return
                        send('demo_end',None)
                    except Exception as exc:send('fault',exc)
                threading.Thread(target=simulate,daemon=True,name='Sample-replay').start()
            self.devices_box.config(state='disabled')
            self.list_button.config(state='disabled')
            for b in self.tests:b.config(state='disabled')
            self.toggle.config(text='停止试音',bg=WARN)
        except Exception as exc:self.problem(exc)

    def stop(self):
        self.rev+=1
        if self.source:self.source.close()
        if self.audio:self.audio.close()
        self.source=self.audio=None
        self.demo=-1
        self.level=0
        self.began=self.first=None
        self.devices_box.config(state='readonly')
        self.list_button.config(state='normal')
        for b in self.tests:b.config(state='normal' if self.front else 'disabled')
        self.toggle.config(text='开启试音',bg=TEAL)
        if self.front:self.hint.config(text='麦克风已关闭',fg=TEAL)
        self.db.config(text='—  dBFS')
        if self.kind['text']=='正在听，字幕可能变化':
            self.kind.config(text='未说完，已停止')

    def tick(self):
        while not self.messages.empty():
            name,rev,value=self.messages.get()
            if name=='loaded':
                self.front=value
                self.toggle.config(state='normal')
                self.stop()
                continue
            if name=='missing':
                self.hint.config(text='本地语音组件未就绪',fg=WARN)
                self.heard.config(text='请按 VOICE.md 安装语音检测和识别组件。')
                self.result.config(text=value.splitlines()[0][:50],fg=WARN)
                continue
            if rev!=self.rev:continue
            if name=='onset':
                if self.began is None:self.clear()
                self.kind.config(text='正在听，字幕可能变化')
            if name=='spoken':
                tag,onset,last,final,when,caption,decision=value
                if tag!=self.turn:continue
                if self.began is None:self.began=onset
                if self.first is None and caption:self.first=round(1000*(when-self.began))
                if caption or final:
                    self.last=caption
                    self.heard.config(text=caption[:58]+('…' if len(caption)>58 else '') if caption else '没有识别出文字',fg=INK)
                delay=f'{round(1000*(when-last))} ms' if final else '—'
                first=f'{self.first} ms' if self.first is not None else '—'
                self.times.config(text=f'检测到人声至首字   {first}          末次人声至定稿   {delay}')
                if final:
                    self.began=self.first=None
                    self.finals+=1
                    self.kind.config(text='已定稿')
                    self.result.config(text=VERDICTS.get(decision,'未识别')+'    ·    仅试音',fg=TEAL)
            if name=='demo_end':
                self.stop()
                self.hint.config(text='样例结束    ·    麦克风关闭',fg=TEAL)
            if name=='gap':
                self.began=self.first=None
                self.clear()
                self.result.config(text='输入曾中断，请稍停后重新说。',fg=WARN)
            if name=='fault':self.problem(value)
        if self.audio:
            seg=self.audio.segmenter
            db=20*math.log10(max(seg.level,1e-6))
            self.level=seg.meter
            self.db.config(text=('低于 −90' if db< -90 else f'{db:.0f}')+' dBFS')
            if self.demo<0:
                self.hint.config(text=input_hint(seg) or '试音中，正在等待说话',
                                 fg=WARN if seg.status in ('clip','silent','noisy','masked') else TEAL)
        w=self.meter.winfo_width()/42
        self.meter.delete('all')
        for k in range(42):
            color=('#d38c39' if k>36 else TEAL) if k<42*self.level else '#e6ecef'
            self.meter.create_rectangle(k*w,1,(k+1)*w-2,10,fill=color,outline='')
        if self.alive:self.root.after(50,self.tick)

    def close(self):
        self.alive=False
        self.stop()
        self.root.destroy()


def main():
    try:
        import ctypes
        ctypes.windll.user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
    except (AttributeError,OSError):pass
    root=tk.Tk()
    Check(root)
    root.mainloop()


if __name__=='__main__':main()
