"""Uncut 1x replay with synchronous PCM and wall-clocked events. The left images are window DCs."""
from pathlib import Path
import os
import numpy as np, bisect, wave, json, math, subprocess, sys, functools
from PIL import Image, ImageDraw, ImageFont
P=Path(__file__).resolve().parents[1]/'film'
if len(sys.argv)<2:raise SystemExit('Use python scripts/render_demos.py TAG [context stop tabs correction retract]')
TAG=sys.argv.pop(1)
if not TAG.replace('_','').isalnum():raise ValueError('Invalid run tag')
OUT=P/'demos'/TAG;OUT.mkdir(exist_ok=True,parents=True)
W,H,FPS=1920,1080,30
WHITE='#f5f8f5';ACC='#bcfc83';AQUA='#7fe9dd';INK='#0a191c';MUT='#a6bcbc';SOFT='#718a8d';DIV='#32464a';AMBER='#ffc678';CORAL='#ffa18b'
CASES={
 'context':('01','记住上一步','连续执行六条指令','练习文档','先确认一次，随后打开练习自动点击。'),
 'stop':('02','中途叫停','说完前，落点可以撤销','练习文档','保持自动点击，测试追加的停止口令。'),
 'tabs':('03','说话时切页','跟上变化的窗口','Notepad++','测试程序切换标签，模型决定点哪里。'),
 'correction':('04','说到一半改口','同一句里换一个目标','Notepad++','查找和计数都可选，只允许一次点击。'),
 'retract':('05','替换前叫停','点击之前说停','Notepad++','测试程序允许自动点击，检查正文有无变化。')}
@functools.lru_cache(128)
def font(size,style='r'):
    name={'r':'HarmonyOS_Sans_SC_Regular.ttf','b':'HarmonyOS_Sans_SC_Bold.ttf','m':'CascadiaMono.ttf','e':'bahnschrift.ttf','eb':'bahnschrift.ttf'}[style]
    folder=Path(os.environ['WINDIR'])/'Fonts'
    if not (folder/name).exists():name={'r':'msyh.ttc','b':'msyhbd.ttc','m':'consola.ttf'}.get(style,'bahnschrift.ttf')
    f=ImageFont.truetype(str(folder/name),size)
    if style=='eb':f.set_variation_by_name('Bold')
    return f
def typeat(d,x,y,t,size,fill=WHITE,style='r',anchor='lm',fit=None):
    f=font(size,style)
    if fit and f.getlength(t)>fit:
        size=max(12,int(size*fit/f.getlength(t)));f=font(size,style)
    d.text((x,y),t,font=f,fill=fill,anchor=anchor)
def wordmark(d,x,y,size=36,color=WHITE):
    for i,z in enumerate((.31,.79,1.20,.55,.86,.32)):
        xc=x+round(i*size*.208);hh=round(z*size*.5);r=max(2,round(size*.064))
        d.rounded_rectangle((xc-r,y-hh,xc+r,y+hh),radius=r,fill=ACC)
    typeat(d,x+size*1.62,y+1,'Qwen4 LiveCU',size,color,'eb')
def line(d,x,y,x2,y2,color=DIV,w=1):d.line((x,y,x2,y2),fill=color,width=w)
@functools.lru_cache(24)
def read_image(file):
    with Image.open(file) as a:return a.convert('RGB')
@functools.lru_cache(28)
def scaled(file,width):
    a=read_image(file)
    return a.resize((width,round(width*a.height/a.width)),Image.Resampling.LANCZOS)
def ring(canvas,x,y,age,live=False):
    if age<0 or (not live and age>.75):return
    col='#db8100' if live else '#00735e'
    a=Image.new('RGBA',(450,450));d=ImageDraw.Draw(a)
    z=3;mid=225
    r=int((24 if live else 17+26*(1-(1-age/.75)**3))*z)
    if live:
        for start in range(0,360,36):
            d.arc((mid-r,mid-r,mid+r,mid+r),start,start+23,fill=col,width=3*z)
    else:
        d.ellipse((mid-r,mid-r,mid+r,mid+r),outline=(0,116,97,int(235*(1-age/.75))),width=4*z)
        if age<.40:d.ellipse((mid-15,mid-15,mid+15,mid+15),fill=col,outline='white',width=3)
    canvas.paste((b:=a.resize((150,150),Image.Resampling.LANCZOS)),(round(x)-75,round(y)-75),b)
def audio_read(p):
    with wave.open(str(p)) as z:
        assert z.getframerate()==16000 and z.getnchannels()==1
        return np.frombuffer(z.readframes(z.getnframes()),'<i2').astype('f4')/32768
class Demo:
    def __init__(self,key):
        self.k=key;self.num,self.title,self.lead,self.where,self.note=CASES[key]
        self.native=self.where=='Notepad++'
        self.root=P/'takes'/TAG/key
        self.meta=m=json.loads((self.root/'manifest.json').read_text('utf8'))
        self.ts=[i[0] for i in m['frames']]
        self.dur=m['duration'];self.N=math.ceil(self.dur*FPS)
        self.pcm=audio_read(self.root/'input.wav')
        self.events=[i for i in m['events'] if i['event'] in ('onset','tentative','preview','clicked','declined','interrupted','veto')]
        c=m['checks'];assert (c.get('correct') if self.native else c.get('restored') or (c.get('unchanged') and c.get('declined')))
        assert not any(q['event']=='fault' for q in m['events'])
        if key=='context':assert c['actions']==[1,1,2,4,3,5] and c['selections'][:2]==[[3,5],[21,23]]
        if key in ('stop','retract'):assert c['clicks']==0 and c.get('held',c.get('tentative'))
        if key=='tabs':assert c['has_joint'] and c['clicks']==1
        if key=='correction':assert c['clicks']==1
        self.plate=self.static()
    def static(self):
        a=Image.new('RGB',(W,H),INK);d=ImageDraw.Draw(a)
        wordmark(d,72,67,39)
        typeat(d,450,68,'原速实录',25,MUT,'b')
        typeat(d,587,68,'/',24,SOFT,'m')
        typeat(d,626,68,self.where,26,WHITE,'b')
        typeat(d,1848,68,'Qwen4-35B-A3B   /   Windows',24,MUT,'m','rm')
        line(d,70,120,1850,120)
        line(d,1288,156,1288,952)
        typeat(d,1342,184,'TAKE   '+self.num+'   /   05',23,ACC,'m')
        typeat(d,1340,268,self.title,62,WHITE,'b')
        typeat(d,1342,342,self.lead,31,MUT)
        if self.native:
            typeat(d,72,175,'01    /    操作窗口',25,MUT,'b')
            typeat(d,1240,175,'窗口原图   ·   圆圈来自模型事件',22,MUT,'r','rm')
            typeat(d,72,678,'02    /    临时文档',25,MUT,'b')
            typeat(d,1240,678,'notes.txt',22,MUT,'m','rm')
        line(d,1342,391,1848,391)
        typeat(d,1342,442,'输入语音',23,MUT)
        typeat(d,1848,442,'16 kHz    /    20 ms',21,MUT,'m','rm')
        line(d,1342,675,1848,675)
        typeat(d,1342,724,'模型与窗口事件',23,MUT)
        line(d,70,986,1850,986)
        typeat(d,72,1030,'WinRT 合成语音回放' + ('  ·  两段拼接' if self.k in ('stop','retract') else '')+'      /      隔离桌面'+('自动测试' if self.native else ''),23,MUT)
        typeat(d,1848,1030,self.note,24,WHITE,'r','rm')
        return a
    def status(self,t):
        rows=[e for e in self.events if e['at']<=t]
        n=sum(r['event']=='clicked' for r in rows)
        head='等待语音';sub='尚未发送点击';color=MUT
        if rows:
            e=rows[-1];key=e['event']
            if key=='onset' or key in ('interrupted','veto'):
                head='正在听';sub='等待语音结束';color=AQUA
                if self.k=='tabs' and t>=self.meta['checks']['tab_switch']:
                    head='界面切到替换';sub='继续读取当前画面'
                if self.k=='correction' and sum(x['event']=='onset' for x in rows)>1:
                    head='听到续说';sub='继续接收语音'
                if self.k in ('stop','retract') and any(d['event']=='tentative' for d in rows):
                    head='暂定位置已失效';sub='听到续说，暂停执行';color=AMBER
            elif key in ('tentative','preview'):
                head='暂定位置' if key=='tentative' else '等待确认'
                sub='坐标  (%d, %d)'%tuple(e['point']);color=AMBER if key=='tentative' else ACC
            elif key=='declined':
                head='已停止';sub='文档未改变' if self.k in ('retract','stop') else '没有发送点击';color=ACC
            elif key=='clicked':
                col=['选中第一处','选中第二处','替换一处','还剩两处','替换剩余两处','恢复原文']
                head=col[min(n-1,5)] if self.k=='context' else ('四处已替换' if self.k=='tabs' else '找到四处匹配')
                sub=('确认后执行' if e['manual'] else '点击坐标  (%d, %d)'%tuple(e['point']));color=ACC
        return rows,n,head,sub,color
    def frame(self,t):
        a=self.plate.copy();d=ImageDraw.Draw(a)
        i=max(0,bisect.bisect_right(self.ts,t)-1)
        files=[self.root/k for k in self.meta['frames'][i][1]]
        rows,n,head,sub,col=self.status(t)
        if self.native:
            im=read_image(files[0]);g=scaled(files[0],1168)
            if g.height>439:g=scaled(files[0],round(im.width*439/im.height))
            x=72+(1168-g.width)//2;y=206+(439-g.height)//2
            a.paste(g,(x,y))
            doc=read_image(files[1]).crop((0,0,800,156))
            a.paste(doc.resize((1168,228),Image.Resampling.LANCZOS),(72,715))
            if rows and rows[-1]['event'] in ('clicked','tentative'):
                e=rows[-1];xx,yy=e['point']
                ring(a,x+xx*g.width/im.width,y+yy*g.height/im.height,t-e['at'],e['event']=='tentative')
        else:
            im=read_image(files[0]);a.paste(im,((1312-im.width)//2,(1100-im.height)//2))
        past=[v for v in self.meta['audio'] if t>=v['start']-.03]
        if past:
            q=past[-1];s=q['note'];t0=t-q['start']
            if ' … ' in s:
                s=s.replace(' … ','，')
            if self.k=='correction':
                s=q['note']
            if len(s)>10:
                pos=6 if s.startswith('你帮我点一下') else next((s.find(p)+1 for p in ['，','…'] if 4<=s.find(p)<=10),8)
                typeat(d,1340,504,s[:pos],43,WHITE,'b',fit=510)
                typeat(d,1340,560,s[pos:],43,WHITE,'b',fit=510)
            else:typeat(d,1340,524,s,45,WHITE,'b',fit=510)
        else:typeat(d,1342,525,'…',42,SOFT,'b')
        for j in range(72):
            end=round((t-(71-j)*.022)*16000)
            seg=self.pcm[max(0,end-352):max(0,end)]
            h=max(1,round(36*(min(1,np.abs(seg).max()*1.65)**.72))) if len(seg) else 1
            x=1342+j*7;d.rectangle((x,623-h,x+3,623+h),fill=AQUA if h>2 else SOFT)
        typeat(d,1848,724,f'{t:05.2f} s',23,MUT,'m','rm')
        typeat(d,1340,797,head,48,col,'b',fit=505)
        typeat(d,1342,862,sub,29,WHITE)
        typeat(d,1342,929,f'已发送 {n} 次点击',24,MUT)
        line(d,1342,965,1848,965,DIV,4)
        line(d,1342,965,1342+round(506*min(1,t/self.dur)),965,ACC,4)
        return a
    def render(self):
        path=OUT/f'{self.num}-{self.k}.mp4'
        cmd=['ffmpeg','-nostdin','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1920x1080','-framerate','30','-i','-','-i',str(self.root/'input.wav'),
             '-af','volume=1.17,aresample=48000,apad','-vf','scale=in_range=full:out_range=limited:out_color_matrix=bt709,format=yuv420p',
             '-c:v','libx264','-threads','5','-preset','veryfast','-crf','14','-colorspace','bt709','-color_trc','bt709','-color_primaries','bt709',
             '-c:a','aac','-b:a','160k','-ar','48000','-movflags','+faststart','-t',str(self.N/30),str(path)]
        proc=subprocess.Popen(cmd,stdin=subprocess.PIPE)
        for j in range(self.N):
            a=self.frame(j/FPS)
            proc.stdin.write(a.tobytes())
        proc.stdin.close()
        if proc.wait():raise RuntimeError('encoder')
        print(path.name,self.N,flush=True)
if __name__=='__main__':
    if not __debug__:raise RuntimeError("Run with assertions enabled")
    if '--preview' in sys.argv:
        for key,t in zip(CASES,[7.82,3.71,4.25,3.5,5.5]):
            Demo(key).frame(t).resize((1152,648),Image.Resampling.LANCZOS).save(P/(key+'.png'))
    else:
        for key in (sys.argv[1:] or CASES):Demo(key).render()