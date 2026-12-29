"""Qwen4 LiveCU · Windows client. The input device is closed until explicitly enabled."""
import os,sys,threading,queue,contextlib,traceback,time,json
from pathlib import Path
BASE=Path(__file__).resolve().parent
os.chdir(BASE)
from livecu.window import dpi,gui,visible,pid,Window
from livecu.desktop import Desktop,protect,same_pixels
dpi()
import tkinter as tk
from tkinter import ttk,messagebox,filedialog
from PIL import Image,ImageTk,ImageDraw
from livecu.engine import engines
from livecu.controller import Controller
from livecu.speech import Frontend,Microphone,input_choices
from livecu.listening import input_hint,smart_ready
from livecu.installed import installed_modes
from livecu.practice import Practice
from livecu.pcm import read
import numpy as np
BG='#edf1f4';PAPER='#ffffff';INK='#122137';DIM='#627287';LINE='#dbe3ea'
TEAL='#006859';LIGHT='#e2f5ee';DEEP='#112536';SEA='#55d4b6';MUTED='#a7b9cd'
RED='#a03229';BLUSH='#fcebe9';BLUE='#1958a1'
def face(n,b=False):return ('Microsoft YaHei UI',-n,'bold' if b else 'normal')
def box(parent,color=PAPER,**kw):return tk.Frame(parent,bg=color,**kw)
def txt(parent,s,n=14,color=INK,b=False,bg=None,**kw):
    return tk.Label(parent,text=s,bg=bg or parent.cget('bg'),fg=color,font=face(n,b),anchor='w',justify='left',**kw)
def btn(parent,s,command,kind='muted',n=14,**kw):
    back,fore,over={'action':(TEAL,'white','#095a51'),'white':(PAPER,TEAL,LIGHT),'stop':(BLUSH,RED,'#f8d4cf'),'muted':('#e9eef3',INK,'#dde6ed'),'dark':('#233d53','#f6fafc','#31526c')}[kind]
    return tk.Button(parent,text=s,command=command,relief='flat',borderwidth=0,cursor='hand2',
                     font=face(n,True),bg=back,fg=fore,activebackground=over,activeforeground=fore,
                     disabledforeground='#8898a9',highlightthickness=0,pady=7,padx=12,**kw)
def sep(parent):box(parent,LINE,height=1).pack(fill='x',pady=14)
MODES={'原生中文 · 组合指令':'direct','原生中文 · 自然说法':'varied','原生短词 · 中英口令':'word','自由语音 · 识别辅助':'free'}
TEXT={'stop':'已停止，不会执行上一个动作','other':'识别为非操作语句','out of scope':'未识别为支持的操作，请换个说法。','uncertain':'声音不够明确，请重新说','no target':'未得到可执行的目标','too short':'声音太短，已忽略','too long':'语音过长，请拆成短指令','length':'音频长度不支持'}
TEXT['different repeat']='未能确认还是上一次的按钮，请说出按钮名称。'
INSTALLED=installed_modes()
MODES={k:v for k,v in MODES.items() if v in INSTALLED} or {'缺少语音权重':'direct'}
if {'free','direct'}.issubset(MODES.values()) and smart_ready():
    MODES={'智能中文 · 本地识别辅助':'smart',**MODES}
TEXT['incomplete']='还没听清目标。请说出操作和按钮名。'
SMART_HELP='可以说“能帮我点一下左边的查找下一个吗”。自动调节收音，停顿可续说，每次点击前须确认。'

def heard_label(value,features):
    name=features.get('homophone')
    if name:return f'“{value}” · 可能是“{name}”，请核对'
    return value

class App:
    def __init__(self,root):
        self.r=root;self.r.title('Qwen4 LiveCU   ·   本地实验室')
        self.r.configure(bg=BG)
        sw,sh=root.winfo_screenwidth(),root.winfo_screenheight()
        self.small=sh<850
        ww=min(1176,sw-64);hh=min(826,sh-78)
        self.r.geometry(f'{ww}x{hh}+{max(10,(sw-ww)//2)}+{max(8,(sh-hh)//2-10)}')
        self.r.minsize(min(1000,ww),min(700,hh))
        self.r.protocol('WM_DELETE_WINDOW',self.quit)
        self.r.bind('<Escape>',lambda _:self.stop())
        self.r.bind('<Control-Return>',lambda _:self.approve())
        self.s=self.mic=self.practice=self.hw=self.q=self.vision=self.front=None
        self.preview=None;self.inbox=queue.Queue();self.serial=0;self.loading=False;self.running=False;self.exiting=False
        self.tentative=None
        self.stack=contextlib.ExitStack()
        self.playing=None;self.busy=False;self.want=None;self.recent=[];self.shutdown=threading.Event()
        self.listing=[];self.lastdraw=None;self.state='idle';self.muting=False
        sample_file=BASE/'samples/samples.json'
        self.sample_info=json.loads(sample_file.read_text('utf8')) if sample_file.exists() else {}
        self.mode=tk.StringVar(value=next(iter(MODES)))
        self.devices=[]
        self.device=None
        self.heard=''
        self.heard_final=False
        self.speech_hint=''
        self.input_name=tk.StringVar(value='系统默认麦克风')
        self.auto=tk.BooleanVar(value=False)
        self.hw=0
        self.listing=[(0,'整个桌面')]
        self.expected=tk.StringVar(value='整个桌面')
        self.desktop_protected=False
        style=ttk.Style()
        style.theme_use('clam')
        style.configure('TCombobox',fieldbackground='white',background='#eff4f7',bordercolor=LINE,darkcolor=LINE,lightcolor=LINE,arrowcolor=TEAL,padding=6)
        style.map('TCombobox',fieldbackground=[('readonly','white')],selectbackground=[('readonly','white')],selectforeground=[('readonly',INK)])
        self.r.option_add('*TCombobox*Listbox.font',face(13))
        self.build()
        self.r.after(55,self.pump)
        self.r.after(90,self.redraw)
    def build(self):
        top=box(self.r,DEEP,height=64);top.pack(fill='x');top.pack_propagate(False)
        icon=tk.Canvas(top,width=37,height=35,highlightthickness=0,bg=DEEP);icon.pack(side='left',padx=(25,10))
        for j,h in enumerate([9,19,29,16,23,10]):icon.create_line(5+5*j,17-h/2,5+5*j,17+h/2,fill=SEA,width=3,capstyle='round')
        txt(top,'Qwen4  LiveCU',22,'white',True).pack(side='left')
        txt(top,'本地音视频控制台',13,MUTED).pack(side='left',padx=16)
        self.loaded=txt(top,'●   模型未加载',13,MUTED);self.loaded.pack(side='right',padx=24)
        self.stop_btn=btn(top,'停止   Esc',self.stop,'stop',14);self.stop_btn.pack(side='right',padx=5)
        row=box(self.r,BG);row.pack(fill='both',expand=True,padx=18,pady=16)
        row.columnconfigure(1,weight=1);row.rowconfigure(0,weight=1)
        left=box(row,PAPER,width=328);left.grid(row=0,column=0,sticky='nswe',padx=(0,15))
        left.grid_propagate(False);left.pack_propagate(False)
        p=box(left);p.pack(fill='both',expand=True,padx=19,pady=15 if self.small else 20)
        line=box(p);line.pack(fill='x')
        txt(line,'操作范围',17,INK,True).pack(side='left')
        self.refreshbtn=btn(line,'刷新列表',self.refresh,'white',13)
        self.refreshbtn.pack(side='right')
        self.pick=ttk.Combobox(p,textvariable=self.expected,state='readonly',font=face(13),values=['整个桌面'])
        self.pick.pack(fill='x',pady=(5,10));self.pick.bind('<<ComboboxSelected>>',self.choose)
        line=box(p);line.pack(fill='x')
        self.demo=btn(line,'打开练习文档',self.open_practice,'muted',13)
        self.demo.pack(side='left',fill='x',expand=True)
        self.attach_button=btn(line,'连接整个桌面',self.connect_selected,'action',13)
        self.attach_button.pack(side='left',fill='x',expand=True,padx=(9,0))
        self.hint=txt(p,'默认操作整个桌面。刷新列表可以改选单个窗口。',12,DIM,wraplength=282);self.hint.pack(fill='x',pady=(9,0))
        self.gap1=box(p,LINE,height=1);self.gap1.pack(fill='x',pady=14)
        txt(p,'语音输入',17,INK,True).pack(fill='x')
        self.modepick=ttk.Combobox(p,state='readonly',font=face(13),values=list(MODES),textvariable=self.mode)
        self.modepick.pack(fill='x',pady=(10,8));self.modepick.bind('<<ComboboxSelected>>',self.change_mode)
        micline=box(p);micline.pack(fill='x')
        self.mbutton=btn(micline,'开启麦克风',self.microphone)
        self.mbutton.pack(side='right',padx=(6,0))
        self.inputs=ttk.Combobox(micline,state='readonly',font=face(12),textvariable=self.input_name,
            values=['系统默认麦克风'],postcommand=self.refresh_inputs,width=13)
        self.inputs.pack(side='left',fill='x',expand=True)
        self.inputs.bind('<<ComboboxSelected>>',lambda e:self.select_input(self.inputs.current()))
        self.meter=tk.Canvas(p,height=10,highlightthickness=0,bg=PAPER)
        self.meter.pack(fill='x',pady=8)
        line=box(p);line.pack(fill='x')
        txt(line,'回放样例',13,DIM).pack(side='left')
        btn(line,'导入 WAV',self.load_audio,'white',12).pack(side='right')
        grid=box(p);grid.pack(fill='x')
        for j in range(3):grid.columnconfigure(j,weight=1,uniform='x')
        for j,key in enumerate(['查找下一个','再点一次','全部替换','计数','替换','重置']):
            b=btn(grid,key,lambda k=key:self.sample(k),'muted',12)
            b.config(padx=1,pady=6)
            b.grid(row=j//3,column=j%3,sticky='ew',padx=(0 if j%3==0 else 4,0),pady=2)
        self.help=txt(p,'直接读取声学向量。支持查找、替换、方位和纠正等已训练的指令。样例回放不出声。',12,DIM,wraplength=284)
        self.help.pack(fill='x',pady=(9,0))
        if MODES[self.mode.get()]=='smart':self.help.config(text=SMART_HELP)
        self.gap2=box(p,LINE,height=1);self.gap2.pack(fill='x',pady=14)
        txt(p,'执行方式',17,INK,True).pack(fill='x')
        self.checkbtn=tk.Checkbutton(p,text='练习窗口自动点击',variable=self.auto,bg=PAPER,fg=INK,
                font=face(14),activebackground=PAPER,selectcolor=PAPER,anchor='w',command=self.change_auto)
        self.checkbtn.pack(fill='x',pady=(6,3))
        if MODES[self.mode.get()] in ('varied','free','smart'):self.checkbtn.config(state='disabled')
        self.guardhint=txt(p,'其他窗口需要逐次确认。按 Esc 撤销待执行动作并关闭录音。',12,DIM,wraplength=282)
        self.guardhint.pack(fill='x')
        tools=box(p);tools.pack(side='bottom',fill='x',pady=(6,0))
        def reflow(e):
            if e.height<=2:return
            short=e.height<715
            for gap in (self.gap1,self.gap2):gap.pack_configure(pady=5 if short else 14)
            p.pack_configure(pady=10 if short else 20)
            if short:
                self.help.pack_forget();self.hint.pack_forget()
                self.guardhint.config(text='其他窗口须逐次确认。Esc 停止。')
            else:
                if not self.hint.winfo_manager():self.hint.pack(before=self.gap1,fill='x',pady=(9,0))
                if not self.help.winfo_manager():self.help.pack(before=self.gap2,fill='x',pady=(9,0))
                self.guardhint.config(text='其他窗口需要逐次确认。按 Esc 撤销待执行动作并关闭录音。')
        left.bind('<Configure>',reflow)
        btn(tools,'清空上下文',self.clear,'muted',12).pack(side='left',fill='x',expand=True)
        btn(tools,'断开连接',self.disconnect,'muted',12).pack(side='left',fill='x',expand=True,padx=(8,0))
        right=box(row,BG);right.grid(row=0,column=1,sticky='nswe')
        right.columnconfigure(0,weight=1);right.rowconfigure(0,weight=1)
        pane=box(right);pane.grid(row=0,column=0,sticky='nsew')
        title=box(pane);title.pack(fill='x',padx=20,pady=(15,11))
        self.source=txt(title,'实时画面',16,INK,True);self.source.pack(side='left')
        self.stats=txt(title,'尚未连接',12,DIM);self.stats.pack(side='right')
        self.canvas=tk.Canvas(pane,highlightthickness=0,bg='#f1f5f7',width=500,height=120)
        self.canvas.pack(fill='both',expand=True,padx=18,pady=(0,12))
        self.canvas.bind('<Configure>',lambda _:setattr(self,'lastdraw',None))
        banner=box(pane);banner.pack(fill='x',padx=20,pady=(0,15))
        self.live_status=txt(banner,'默认连接整个桌面，点击前请核对位置。',14,TEAL,True,wraplength=440)
        self.live_status.pack(side='left',fill='both',expand=True)
        self.execute=btn(banner,'确认点击   Ctrl + Enter',self.approve,'action',13)
        self.execute.pack(side='right');self.execute.config(state='disabled',bg='#eaf0f4')
        lower=box(right);lower.grid(row=1,column=0,sticky='we',pady=(14,0))
        cmd=box(lower);cmd.pack(fill='x',padx=19,pady=(14,10))
        txt(cmd,'文字指令',14,INK,True).pack(side='left')
        self.sendbtn=btn(cmd,'定位',self.text,'action',13);self.sendbtn.config(padx=24);self.sendbtn.pack(side='right')
        entry=box(cmd,'#f2f5f7');entry.pack(side='left',fill='x',expand=True,padx=12)
        self.entry=tk.Entry(entry,relief='flat',bd=0,fg=INK,insertbackground=TEAL,bg='#f2f5f7',font=face(14))
        self.entry.pack(fill='x',pady=9,padx=10);self.entry.bind('<Return>',self.text)
        self.entry.bind('<Control-Return>',self.keyboard_approve)
        self.entry.insert(0,'点击查找下一个')
        summary=box(lower);summary.pack(fill='x',padx=20,pady=(2,10))
        self.debug=txt(summary,'最近动作',13,DIM,True);self.debug.pack(side='left')
        self.tokens=txt(summary,'音频、画面与点击均在本机处理',12,DIM);self.tokens.pack(side='right')
        self.history=box(lower);self.history.pack(fill='x',padx=19,pady=(0,11))
        self.rows=[]
        for j in range(2 if self.small else 3):
            l=box(self.history);l.pack(fill='x',pady=2)
            tm=txt(l,'',12,DIM,width=9);tm.pack(side='left')
            rightlbl=txt(l,'',12,DIM);rightlbl.pack(side='right')
            words=txt(l,'',13,INK);words.pack(side='left',fill='x',expand=True)
            self.rows.append((tm,words,rightlbl))
        self.record('就绪。未开启麦克风，也没有读取桌面。')
    def record(self,msg,right=''):
        self.recent.insert(0,(time.strftime('%H:%M:%S'),msg,right))
        self.recent=self.recent[:len(self.rows)]
        for j,fields in enumerate(self.rows):
            for label,value in zip(fields,self.recent[j] if j<len(self.recent) else ('','','')):label.config(text=value)
    def say(self,s,color=TEAL):self.live_status.config(text=s,fg=color)
    def refresh(self):
        keep=self.hw
        self.listing=[(h,t) for h,p,t in visible() if p!=os.getpid() and t.strip()]
        if self.practice and self.practice.alive():self.listing.insert(0,(self.practice.hwnd,'练习文档'))
        self.listing.insert(0,(0,'整个桌面'))
        self.pick.config(values=[t[:54] for h,t in self.listing])
        idx=next((j for j,(h,t) in enumerate(self.listing) if keep==h),-1)
        if idx>=0:self.pick.current(idx)
        else:
            if self.hw is not None and (self.s or self.want):self.disconnect()
            self.hw=0;self.pick.current(0)
        self.attach_button.config(text='连接整个桌面' if self.hw==0 else '连接所选窗口')
        self.record(f'可以选整个桌面或 {len(self.listing)-1} 个单独窗口。')
    def choose(self,*a):
        j=self.pick.current()
        if j<0:return
        self.hw=self.listing[j][0]
        self.attach_button.config(text='连接整个桌面' if not self.hw else '连接所选窗口')
        if self.s and self.s.w.hwnd==self.hw:
            self.say('当前窗口已连接。');return
        if self.want and self.want.hwnd==self.hw and self.loading:return
        if self.s or self.want:self.disconnect(clear=False)
        self.auto.set(False)
        self.say('已选择整个桌面。' if self.hw==0 else '已选择窗口。点击“连接所选窗口”开始。')
    def open_practice(self):
        if self.loading:self.say('模型正在加载。加载完成后可连接练习文档。');return
        try:
            if not self.practice or not self.practice.alive():self.practice=Practice()
            self.hw=self.practice.hwnd
            self.listing=[(0,'整个桌面'),(self.hw,'练习文档')]
            self.pick.config(values=['整个桌面','练习文档']);self.pick.current(1)
            self.connect_selected()
        except Exception as e:self.problem(e)
    def connect_desktop(self):
        if self.exiting:return
        self.hw=0
        self.listing=[(0,'整个桌面')]
        self.pick.config(values=['整个桌面']);self.pick.current(0)
        self.connect_selected()
    def protect_console(self,enabled):
        if self.desktop_protected==enabled:return
        self.desktop_protected=enabled
        try:protect(gui.GetAncestor(self.r.winfo_id(),2),enabled)
        except Exception:pass  # The frame reader masks controls when exclusion is unavailable.
    def connect_selected(self):
        if self.hw is None:self.hw=0
        self.disconnect(clear=False)
        desktop=self.hw==0
        self.attach_button.config(text='连接整个桌面' if desktop else '连接所选窗口')
        try:
            self.want=Desktop([getattr(self,'host_pid',0)]) if desktop else Window(self.hw)
            if self.loading:
                self.say('加载完成后将连接整个桌面。' if desktop else '加载完成后将连接所选窗口。');return
            if self.q is None:self.load()
            else:self.attach()
        except Exception as e:self.problem(e)
    def load(self):
        if not INSTALLED:
            self.problem('请运行 python scripts/fetch.py --mode direct --tower 后重启。')
            return
        self.loading=True;self.loaded.config(text='●   正在加载模型',fg='#f9c96e')
        self.say('正在把模型分到两张显卡。首次加载需要一些时间。')
        self.record('准备本地 Qwen4-35B-A3B 与音频编码器…')
        def work():
            stack=contextlib.ExitStack()
            try:
                q,v=stack.enter_context(engines('desktop'))
                front=Frontend('cuda:0',tuple(MODES.values()))
                if self.shutdown.is_set():stack.close();return
                self.inbox.put(('ready',None,(stack,q,v,front)))
            except Exception as e:
                stack.close()
                self.inbox.put(('fail',None,str(e)))
        self.loader=threading.Thread(target=work,daemon=True,name='load-models')
        self.loader.start()
    def isdemo(self):
        return bool(self.practice and self.practice.alive() and self.s and self.practice.hwnd==self.s.w.hwnd)
    def gate(self,w,f,point,signal):
        return bool(self.auto.get() if threading.current_thread() is threading.main_thread() else self.auto_enabled) and self.isdemo() and w.owner==os.getpid() and w.hwnd==self.practice.hwnd
    def attach(self):
        if self.want is None:return
        try:
            self.want.check()
            self.protect_console(bool(getattr(self.want,'desktop',False)))
            self.serial+=1;sid=self.serial
            self.auto_enabled=False
            s=Controller(self.q,self.vision,self.front,self.want,mode=MODES[self.mode.get()],notify=lambda e:self.inbox.put(('event',sid,e)))
            self.s=s;self.auto.set(False)
            if s.desktop:
                self.source.config(text=s.w.caption+'  ·  实时')
                self.say('已连接整个桌面。每次点击前会显示落点。')
                self.record('桌面可跨窗口操作，麦克风默认关闭。')
                self.lastdraw=None;self.hint.config(text='断开连接可停止读取屏幕。刷新列表可改为单窗口。')
                return
            self.source.config(text='练习文档' if self.isdemo() else (gui.GetWindowText(s.w.hwnd) or '已连接窗口')[:26])
            self.say('可以回放指令、输入文字或开启麦克风。')
            self.record('已连接练习文档。默认只预览。' if self.isdemo() else '已连接目标窗口。每次点击都需要确认。')
            self.lastdraw=None;self.hint.config(text='只读取当前窗口。关闭程序会释放模型占用的显存。')
        except Exception as e:self.problem(e)
    def change_mode(self,*a):
        self.stop(quiet=True)
        self.clear_heard()
        mode=MODES[self.mode.get()]
        self.help.config(text={'direct':'直接读取声学向量。支持查找、替换、方位和纠正等已训练的指令。样例回放不出声。',
            'varied':'适合更口语化的表达。闲聊可能触发提议，全部操作需确认。仍使用原生声学向量。',
            'word':'适合中文短口令和 yes、no、stop 等英文短词。样例可选“计数”或“替换”。',
            'smart':SMART_HELP,
            'free':'使用 SenseVoiceSmall 识别头辅助理解中文长句，同音词可能混淆。每次点击建议核对。'}[mode])
        if self.s:
            self.s.audio.select(mode)
            self.s.autocheck=None
        self.auto_enabled=False;self.auto.set(False)
        self.checkbtn.config(state='disabled' if mode in ('varied','free','smart') else 'normal')
        self.say('已切换语音模式。')
    def change_auto(self):
        self.stop(quiet=True)
        if not self.isdemo() or MODES[self.mode.get()] in ('varied','free','smart') or self.mic:
            self.auto.set(False);self.say('此窗口或输入模式需要逐次确认。');return
        self.auto_enabled=self.auto.get()
        self.s.autocheck=self.gate if self.auto_enabled else None
        self.say('练习文档已开启自动点击。' if self.auto_enabled else '每次点击前会显示落点。')
    def need(self):
        if not self.s or self.s.video.error:
            self.say('等待模型就绪，或先连接一个可读取的窗口。',RED);return False
        return True
    def stop_input(self):
        if self.playing is not None:self.playing.set()
        if self.mic:
            try:self.mic.close()
            except Exception:pass
            self.mic=None;self.mbutton.config(text='开启麦克风',bg='#e9eef3',fg=INK)
            self.inputs.config(state='readonly')
    def clear_heard(self):
        self.heard='';self.heard_final=False;self.speech_hint=''
    def no_preview(self):
        self.preview=self.tentative=None
        self.execute.config(state='disabled',bg='#eaf0f4')
    def stop(self,quiet=False):
        cancel_connect=not quiet and self.loading and self.want is not None
        if cancel_connect:self.want=None
        if self.s:self.s.stop()
        self.stop_input();self.no_preview()
        if self.s and not self.s.policy.gate.used:self.s.stop('input released')
        if not quiet:
            self.say('已取消连接，模型加载后保持断开。' if cancel_connect else '已停止，麦克风已关闭。')
            self.record('已撤销所有待执行动作。')
    def clear(self):
        self.stop(quiet=True)
        self.clear_heard()
        if self.s:self.s.policy.clear()
        self.recent=[];self.record('已清空当前模型会话。')
        self.tokens.config(text='等待下一条指令');self.say('已清空对话上下文。')
    def disconnect(self,clear=True):
        self.serial+=1
        self.stop(quiet=True)
        self.clear_heard()
        if self.s:
            self.s.close();self.s=None
        self.want=None;self.auto.set(False);self.auto_enabled=False
        self.protect_console(False)
        self.photo=None;self.canvas.delete('all')
        self.lastdraw=None;self.source.config(text='实时画面');self.tokens.config(text='音频、画面与点击均在本机处理')
        self.stats.config(text='尚未连接')
        if clear:
            self.hw=0;self.expected.set('整个桌面');self.attach_button.config(text='连接整个桌面')
            if not self.listing or self.listing[0][0]!=0:self.listing=[(0,'整个桌面')];self.pick.config(values=['整个桌面'])
            self.hint.config(text='默认操作整个桌面。刷新列表可以改选单个窗口。')
            self.say('已断开，模型保持就绪。' if self.q else '已断开。')
    def refresh_inputs(self):
        if self.mic or self.playing is not None:return
        try:
            self.devices=input_choices()
            self.inputs.config(values=['系统默认麦克风']+[d.label for d in self.devices])
            if self.device and self.device not in self.devices:
                self.input_name.set('请重新选择麦克风')
            else:self.inputs.current(0 if self.device is None else self.devices.index(self.device)+1)
        except Exception as e:self.problem(e)
    def select_input(self,index):
        if self.mic or self.playing is not None:return
        if type(index) is not int or not 0<=index<=len(self.devices):return
        self.device=self.devices[index-1] if index else None
        self.inputs.current(index)
        self.say('已选择输入设备。麦克风仍然关闭。')
    def microphone(self):
        if not self.need():return
        if self.mic:self.stop();return
        if self.playing is not None:self.say('请等当前语音回放完成。');return
        self.stop(quiet=True)
        try:
            sid=self.serial
            s=self.s
            self.clear_heard()
            self.auto_enabled=False;self.auto.set(False);s.autocheck=None
            def broken(e):
                if not s.closed:
                    s.stop('microphone disconnected')
                    self.inbox.put(('micerror',sid,str(e)))
            def gap():
                if not s.closed:
                    s.stop('input gap')
                    self.inbox.put(('gap',sid,None))
            seg=s.audio.select(MODES[self.mode.get()],microphone=True)
            self.mic=Microphone(seg,broken,device=self.device,on_gap=gap)
            self.inputs.config(state='disabled')
            self.mbutton.config(text='关闭麦克风',bg=LIGHT,fg=TEAL)
            self.say('正在听。新的声音会撤销上一个待执行动作。')
        except Exception as e:self.problem(e)
    def text(self,*a):
        if not self.need():return
        try:
            if self.playing is not None:self.say('回放结束后再发文字指令。');return
            if self.mic and self.s.audio.segmenter.tag is not None:
                self.say('正在收音。等这句话结束后再发文字指令。');return
            self.clear_heard()
            self.s.text(self.entry.get().strip())
        except Exception as e:self.problem(e)
    def sample(self,k):
        if not self.need():return
        if k not in self.sample_info or not (BASE/'samples'/self.sample_info[k]['wav']).is_file():
            self.say('先运行 python scripts/make_samples.py 生成样例，或导入 WAV。');return
        self.audiofile(BASE/'samples'/self.sample_info[k]['wav'])
    def load_audio(self):
        if not self.need():return
        path=filedialog.askopenfilename(title='16 kHz 单声道 16 位 PCM',filetypes=[('WAV','*.wav')])
        if path:self.audiofile(Path(path))
    def audiofile(self,path):
        if not self.need():return
        if self.playing is not None:self.say('语音回放中，按 Esc 可随时停止。');return
        self.stop(quiet=True)
        try:
            if path.stat().st_size>16*1024*1024:raise ValueError('请使用 7 秒以内的短 WAV')
            x=read(path)
            if not 320<=len(x)<=112000:raise ValueError('请使用 20 毫秒到 7 秒之间的短 WAV')
            self.clear_heard()
            self.s.audio.select(MODES[self.mode.get()])
            self.playing=kill=threading.Event()
            self.say('正在按原速读取语音…')
            sid=self.serial;s=self.s
            def replay():
                try:s.replay(x,kill)
                except Exception as e:self.inbox.put(('micerror',sid,str(e)))
                finally:self.inbox.put(('played',sid,kill))
            threading.Thread(target=replay,daemon=True).start()
        except Exception as e:self.problem(e)
    def keyboard_approve(self,event=None):
        self.approve()
        return 'break'
    def approve(self):
        if self.mic and self.mic.interrupted:
            self.stop();self.say('收音中断，已撤销本次操作。',RED);return
        if self.s and self.preview is not None:
            try:self.s.approve(self.preview);self.no_preview()
            except Exception as e:self.problem(e)
    def problem(self,e):
        self.say('操作已暂停。'+str(e).replace('\n',' ')[:68],RED)
        self.record('未执行   '+str(e).replace('\n',' ')[:35])
    def event(self,a):
        k=a['event']
        if k=='onset':
            if not a.get('resumed'):self.clear_heard()
            self.no_preview();self.say('正在接收指令…')
        elif k=='speech':
            self.heard=a['diagnostic'][:100]
            self.heard_final=a['final']
            self.speech_hint=heard_label(self.heard,a['features'])
            if self.heard:self.say(('已听到   ' if a['final'] else '正在听   ')+self.speech_hint[:50])
        elif k=='prediction':
            tr=a['trace']
            self.tokens.config(text=f"音频 {tr['audio_tokens']}   ·   视觉 {tr['vision_tokens']}   ·   复用 {tr['reused']} / {tr['n']} token")
            self.last_ms=tr['ms']
        elif k=='declined':
            self.no_preview()
            self.say(TEXT.get(a['reason'],'未执行点击，请重新发出指令。'))
            self.record('不执行   '+TEXT.get(a['reason'],'未匹配目标'))
        elif k=='tentative' and self.s and self.s.policy.gate.valid(a['tag']):
            self.tentative=a['tag']
            self.say('暂定位置   '+a['diagnostic'][:22]+'   ·   等待说完', '#946112')
        elif k=='preview' and self.s and self.s.policy.gate.valid(a['tag']):
            self.tentative=None
            self.preview=a['tag'];self.execute.config(state='normal',bg=TEAL)
            x,y=a.get('screen') or a['point']
            self.say(f"待确认    {(self.speech_hint or a['diagnostic'])[:36]}     ({x}, {y})")
            self.record('生成落点   '+a['diagnostic'][:27],f"推理 {self.last_ms:.0f} ms")
        elif k=='clicked':
            self.no_preview()
            x,y=a.get('mouse',{}).get('screen') or a['point']
            self.say(f"已发送第 {a['turn']} 次点击    ({x}, {y})")
            self.record(f'已发送鼠标点击   ({x}, {y})', '人工确认' if a['manual'] else '自动练习')
        elif k=='fault':
            if self.s and self.s.video.error:
                if self.s.desktop:
                    self.disconnect();self.say('桌面已切换、锁定或不可读取。请重新连接。',RED)
                else:self.stop_input();self.no_preview();self.say('窗口已关闭或无法读取。请重新连接。',RED)
            else:self.problem(a.get('message','读取失败'))
        elif k=='veto':self.no_preview();self.say('检测到新的声音，已撤销待执行动作。')
        elif k=='blocked':
            self.no_preview();self.say('画面或操作条件已变化，未点击。请重新发出指令。',RED);self.record('已拦截过期动作')
    def pump(self):
        for i in range(80):
            try:k,sid,item=self.inbox.get_nowait()
            except queue.Empty:break
            if k=='played':
                if self.playing is item:self.playing=None
                continue
            if sid is not None and sid!=self.serial:continue
            if k=='ready':
                self.stack,self.q,self.vision,self.front=item;self.loading=False
                self.loaded.config(text='●   Qwen4 35B-A3B   /   双卡就绪',fg=SEA)
                self.attach()
            elif k=='fail':
                self.loading=False;self.loaded.config(text='●   加载失败',fg='#ffb5a8')
                self.problem(item)
            elif k=='micerror':self.stop();self.problem(item)
            elif k=='gap':
                self.no_preview();self.clear_heard();self.say('收音中断，已撤销动作。稍停一下再说。')
            elif k=='event':self.event(item)
        if self.s and self.preview is not None:
            candidate=self.s.proposed
            if not self.s.policy.gate.valid(self.preview) or candidate is None:self.no_preview()
            elif time.perf_counter()-candidate.ready>12:
                self.s.stop('expired');self.no_preview();self.say('落点已过期。请重新发出指令。')
            elif self.s.desktop:
                frame=self.s.video.frame
                if (frame is None or not same_pixels(candidate.observation.frame,frame,candidate.point)
                        or not self.s.w.valid_target(frame,candidate.point,candidate.target)):
                    self.s.stop('changed');self.no_preview()
                    self.say('落点被遮挡或画面已变化，本次没有点击。请重新发指令。',RED)
        if not self.exiting:self.r.after(45,self.pump)
    def redraw(self):
        if self.exiting:return
        cv=self.canvas;w=cv.winfo_width();h=cv.winfo_height()
        f=self.s.video.frame if self.s and not self.s.video.error else None
        self.meter.delete('all')
        seg=self.s.audio.segmenter if self.s else None
        power=getattr(seg,'meter',min(1.,seg.level*9.)) if seg else 0.
        if self.mic and not self.preview:
            hint=input_hint(seg)
            if hint and not self.heard and not self.mic.interrupted:self.say(hint)
        for j in range(36):
            self.meter.create_rectangle(j*8,2,j*8+6,8,fill=TEAL if j<36*power else '#dce6ed',width=0)
        if self.s:
            s=self.s.video.stats
            self.stats.config(text=f'采集 {s.captures} 帧     编码 {s.encoded}     联合 {s.joint}     执行 {self.s.policy.done}')
        pending=self.s.proposed if self.s and self.preview is not None else None
        provisional=self.s.last_partial if self.s and self.tentative is not None else None
        if provisional:
            if (not self.s.policy.gate.valid(self.tentative) or provisional.tag!=self.tentative
                    or self.s.video.serial!=provisional.observation.serial or provisional.point is None):provisional=None
        key=(id(f),w,h,self.preview,self.tentative,bool(provisional),self.loading)
        if w>40 and h>40 and key!=self.lastdraw:
            self.lastdraw=key;cv.delete('all')
            if f is None:
                self.photo=None
                for y in range(18,h,22):
                    for x in range(18,w,22):cv.create_rectangle(x,y,x+1,y+1,fill='#d8e1e7',width=0)
                mid=w//2;center=h//2
                cv.create_rectangle(mid-41,center-70,mid+41,center-12,fill='#ffffff',outline='#8fa9b8',width=2)
                for j,z in enumerate([8,23,34,18,26,12]):
                    cv.create_line(mid-20+j*8,center-40-z/2,mid-20+j*8,center-40+z/2,fill=TEAL,width=4,capstyle='round')
                cv.create_text(mid,center+21,text='正在加载本地模型' if self.loading else '连接整个桌面',fill=INK,font=face(20,True))
                cv.create_text(mid,center+55,text='GPU 0 + GPU 1     /     本地运行' if self.loading else '可以跨窗口操作，也可以刷新列表改选单个窗口',fill=DIM,font=face(13))
            else:
                scale=min((w-24)/f.rect[2],(h-24)/f.rect[3],1.3)
                ww=max(1,int(f.rect[2]*scale));hh=max(1,int(f.rect[3]*scale))
                offx=(w-ww)//2;offy=(h-hh)//2
                if f.scene is not None:
                    import cv2
                    thumb=cv2.resize(f.bgr,(ww,hh),interpolation=cv2.INTER_AREA)
                    img=Image.fromarray(cv2.cvtColor(thumb,cv2.COLOR_BGR2RGB))
                else:img=Image.fromarray(f.bgr[:,:,::-1]).resize((ww,hh),Image.Resampling.LANCZOS)
                self.photo=ImageTk.PhotoImage(img)
                cv.create_rectangle(offx-1,offy-1,offx+ww,offy+hh,outline=LINE)
                cv.create_image(offx,offy,anchor='nw',image=self.photo)
                if provisional and not pending and provisional.observation.frame.rect==f.rect:
                    x=offx+provisional.point[0]*scale;y=offy+provisional.point[1]*scale
                    for radius,color,border in [(14,'white',4),(14,'#a66a10',3)]:
                        cv.create_oval(x-radius,y-radius,x+radius,y+radius,outline=color,width=border,dash=(6,4))
                if pending and pending.observation.frame.rect==f.rect:
                    x=offx+pending.point[0]*scale;y=offy+pending.point[1]*scale
                    for radius,color,border in [(15,'white',4),(14,TEAL,3),(3,TEAL,4)]:cv.create_oval(x-radius,y-radius,x+radius,y+radius,outline=color,width=border)
        self.r.after(90,self.redraw)
    def quit(self):
        if self.exiting:return
        self.exiting=True;self.shutdown.set()
        self.r.withdraw()
        self.disconnect()
        if self.practice:self.practice.close()
        self.stack.close()
        self.r.destroy()
def main():
    r=tk.Tk();app=App(r)
    if '--choose' not in sys.argv:r.after(150,app.connect_desktop)
    try:r.mainloop()
    finally:
        if not app.exiting:app.quit()
if __name__=='__main__':main()
