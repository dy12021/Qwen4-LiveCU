"""A local native scratch document. No disk writes, clipboard, network or system pointer."""
import threading,uuid,os
from .window import gui,con,user,pid,send
import win32api
class Practice:
    def __init__(self):
        self.ready=threading.Event();self.hwnd=None
        self.fault=None;self.total=0;self.actions=[]
        self.thread=threading.Thread(target=self._run,daemon=True,name='practice-window')
        self.thread.start()
        if not self.ready.wait(5):raise RuntimeError('练习窗口未响应')
        if self.fault:raise self.fault
    def _run(self):
        try:self.run()
        except Exception as e:self.fault=e
        finally:self.ready.set()
    def run(self):
        inst=win32api.GetModuleHandle(None)
        name='Q4Practice'+uuid.uuid4().hex[:10]
        wc=gui.WNDCLASS()
        wc.hInstance=inst;wc.lpszClassName=name
        wc.hCursor=gui.LoadCursor(0,con.IDC_ARROW)
        wc.hbrBackground=con.COLOR_WINDOW+1
        wc.lpfnWndProc=self.handle
        self.fonts=[];self.controls={};self.created=False
        gui.RegisterClass(wc)
        style=con.WS_OVERLAPPED|con.WS_CAPTION|con.WS_SYSMENU|con.WS_MINIMIZEBOX|con.WS_CLIPCHILDREN
        width,height=664,407
        try:
            self.hwnd=gui.CreateWindowEx(0,name,'Qwen4 LiveCU    ·    练习文档',style,80,100,width,height,0,0,inst,None)
            h=self.hwnd
            _,_,w,h2=gui.GetClientRect(h)
            gui.SetWindowPos(h,0,0,0,width+648-w,height+368-h2,con.SWP_NOMOVE|con.SWP_NOZORDER)
            def font(px,bold=False):
                f=gui.LOGFONT();f.lfHeight=-px;f.lfWeight=600 if bold else 400;f.lfFaceName='Microsoft YaHei UI';f.lfQuality=5
                x=gui.CreateFontIndirect(f);self.fonts.append(x)
                return x
            title=font(22,True);normal=font(15);body=font(17);small=font(13)
            def child(i,kind,text,x,y,w,hg,face=normal,flags=0,ext=0):
                u=gui.CreateWindowEx(ext,kind,text,con.WS_CHILD|con.WS_VISIBLE|flags,x,y,w,hg,h,i,inst,None)
                self.controls[i]=u
                gui.SendMessage(u,con.WM_SETFONT,face,1)
                return u
            child(10,'Static','查找与替换',26,18,240,36,title)
            child(11,'Static','临时文档  /  输出只在本窗口生效',355,26,266,25,small,con.SS_RIGHT)
            child(12,'Static','查找',27,77,50,25)
            child(13,'Static','替换为',27,120,62,25)
            self.field=child(14,'Edit','森林',92,71,331,31,body,con.ES_AUTOHSCROLL,con.WS_EX_CLIENTEDGE)
            self.other=child(15,'Edit','山谷',92,115,331,31,body,con.ES_AUTOHSCROLL,con.WS_EX_CLIENTEDGE)
            self.original='清晨，森林里起了一层雾。\r\n山脚的溪水穿过森林，流到很远的地方。\r\n这是我们第一次在这片森林里露营。'
            self.doc=child(16,'Edit',self.original,27,171,396,117,normal,
                           con.ES_MULTILINE|con.ES_AUTOVSCROLL|con.ES_NOHIDESEL,con.WS_EX_CLIENTEDGE)
            self.status=child(17,'Static','3 处匹配    ·    说“查找下一个”试试',27,314,402,34,normal)
            self.choices={1:'查找下一个',2:'替换',3:'全部替换',4:'计数',5:'重置',6:'关闭'}
            for i,t in self.choices.items():
                child(i,'Button',t,455,68+46*(i-1),166,35,normal,con.BS_PUSHBUTTON|con.WS_TABSTOP)
            self.created=True;self.selected=None
            gui.ShowWindow(h,con.SW_SHOWNOACTIVATE);gui.UpdateWindow(h)
            self.ready.set()
            gui.PumpMessages()
        finally:
            for handle in self.fonts:gui.DeleteObject(handle)
            gui.UnregisterClass(name,inst)
    def handle(self,h,msg,w,l):
        if msg==con.WM_CTLCOLORSTATIC:
            gui.SetBkColor(w,0xffffff)
            gui.SetTextColor(w,0x372112)
            return gui.GetStockObject(con.WHITE_BRUSH)
        if msg==con.WM_DESTROY:
            self.created=False;gui.PostQuitMessage(0);return 0
        if self.created and msg==con.WM_COMMAND and (w>>16)==0 and (w&0xffff) in self.choices:
            key=w&0xffff
            self.total+=1;self.actions.append(key)
            if key==6:gui.DestroyWindow(h);return 0
            old=gui.GetWindowText(self.doc);q=gui.GetWindowText(self.field);v=gui.GetWindowText(self.other)
            out=old;info=''
            if key==5:
                out=self.original;self.selected=None;gui.SetWindowText(self.field,'森林');gui.SetWindowText(self.other,'山谷')
                info='已恢复到原始内容'
            elif not q:info='请填写查找内容'
            elif key==4:info=f'文中有 {old.count(q)} 处匹配'
            elif key==3:
                out=old.replace(q,v);info=f'替换了 {old.count(q)} 处';self.selected=None
            elif key in (1,2):
                pos=0 if self.selected is None else self.selected[1]
                if key==2 and self.selected and old[slice(*self.selected)]==q:
                    a,b=self.selected;out=old[:a]+v+old[b:];pos=a+len(v);info='已替换一处    '
                idx=out.find(q,pos)
                if idx==-1:idx=out.find(q)
                self.selected=None if idx<0 else (idx,idx+len(q))
                info+=('没有匹配' if idx<0 else f'第 {out[:idx].count(q)+1} / {out.count(q)} 处')
            if out!=old:gui.SetWindowText(self.doc,out)
            if self.selected:
                a,b=self.selected
                # The Win32 Edit API counts UTF-16 code units.
                gui.SendMessage(self.doc,con.EM_SETSEL,len(out[:a].encode('utf-16-le'))//2,len(out[:b].encode('utf-16-le'))//2)
            gui.SetWindowText(self.status,f'{self.total:02d}     {self.choices[key]}    ·    {info}')
            return 0
        return gui.DefWindowProc(h,msg,w,l)
    def alive(self):
        return bool(self.hwnd and gui.IsWindow(self.hwnd) and pid(self.hwnd)==os.getpid() and self.created)
    def close(self):
        if self.alive():gui.PostMessage(self.hwnd,con.WM_CLOSE,0,0)
        self.thread.join(1.5)
