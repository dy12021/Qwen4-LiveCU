"""Window-only pixel acquisition and targeted mouse events. No global cursor, keyboard, files or accessibility input."""
import ctypes as ct
from ctypes import wintypes as w
import time,threading
from dataclasses import dataclass
import win32gui as gui,win32con as con,win32process
gdi=ct.WinDLL('gdi32',use_last_error=True)
gdi.CreateDIBSection.argtypes=[w.HDC,ct.c_void_p,w.UINT,ct.POINTER(ct.c_void_p),w.HANDLE,w.DWORD]
gdi.CreateDIBSection.restype=w.HBITMAP
import numpy as np,cv2
user=ct.WinDLL('user32',use_last_error=True)
user.PrintWindow.argtypes=[w.HWND,w.HDC,w.UINT];user.PrintWindow.restype=w.BOOL
user.SendMessageTimeoutW.argtypes=[w.HWND,w.UINT,w.WPARAM,w.LPARAM,w.UINT,w.UINT,ct.POINTER(ct.c_size_t)]
user.SendMessageTimeoutW.restype=ct.c_ssize_t
user.ChildWindowFromPointEx.argtypes=[w.HWND,w.POINT,w.UINT];user.ChildWindowFromPointEx.restype=w.HWND
user.RealChildWindowFromPoint.argtypes=[w.HWND,w.POINT];user.RealChildWindowFromPoint.restype=w.HWND
user.GetAncestor.argtypes=[w.HWND,w.UINT];user.GetAncestor.restype=w.HWND
user.IsHungAppWindow.argtypes=[w.HWND];user.IsHungAppWindow.restype=w.BOOL
def dpi():
    try:user.SetProcessDpiAwarenessContext(ct.c_void_p(-4))
    except OSError:pass
clock=time.perf_counter
def pid(hwnd):return win32process.GetWindowThreadProcessId(hwnd)[1]
def root(hwnd):return user.GetAncestor(hwnd,2)
def bounds(hwnd):
    x,y=gui.ClientToScreen(hwnd,(0,0))
    _,_,width,height=gui.GetClientRect(hwnd)
    return (x,y,width,height)
def visible():
    handles=[]
    def check(h,ctx):
        if gui.IsWindowVisible(h) and not gui.IsIconic(h) and gui.GetWindowTextLength(h) and root(h)==h:
            handles.append((h,pid(h),gui.GetWindowText(h)))
    gui.EnumWindows(check,None)
    return handles
@dataclass
class Frame:
    bgr:np.ndarray
    start:float
    end:float
    rect:tuple
    hwnd:int
    pid:int
    scene:object=None
    @property
    def ms(self):return (self.end-self.start)*1000
    def xy(self,pair):
        u,v=pair
        if not (0<=u<1000 and 0<=v<1000):raise ValueError('Outside the client area')
        return (round(u*self.rect[2]/1000),round(v*self.rect[3]/1000))
    def display(self,point):
        """Review window points in client coordinates, desktop points in physical screen pixels."""
        if self.scene is None:return tuple(point)
        return self.rect[0]+point[0],self.rect[1]+point[1]
def send(h,msg,wp,lp,timeout=500):
    result=ct.c_size_t()
    if not user.SendMessageTimeoutW(h,msg,wp,lp,0x2|0x20,timeout,ct.byref(result)):
        raise RuntimeError(f'Window refused mouse event {msg} ({ct.get_last_error()})')
    return result.value
class Window:
    def __init__(self,hwnd,owner=None):
        self.hwnd=hwnd
        self.capture_lock=threading.Lock()
        self.owner=owner if owner is not None else pid(hwnd)
        self.check()
    def check(self):
        h=self.hwnd
        if not gui.IsWindow(h) or pid(h)!=self.owner or not gui.IsWindowVisible(h) or gui.IsIconic(h):
            raise RuntimeError('Target closed, minimized, or changed')
        if user.IsHungAppWindow(h):raise RuntimeError('Target not responding')
        rect=bounds(h)
        if min(rect[2:])<10 or rect[2]*rect[3]>18000000:raise RuntimeError('Invalid client size')
        return rect
    def capture(self,method="print"):
        with self.capture_lock:return self._capture(method)
    def _capture(self,method):
        t=clock();rect=self.check();width,height=rect[2:];h=self.hwnd
        dc=gui.GetDC(h);mem=gui.CreateCompatibleDC(dc)
        bitmap=prev=None
        try:
            import struct
            header=ct.create_string_buffer(struct.pack('<IiiHH6I',40,width,-height,1,32,0,0,0,0,0,0))
            addr=ct.c_void_p()
            bitmap=gdi.CreateDIBSection(dc,header,0,ct.byref(addr),None,0)
            if not bitmap:raise ct.WinError(ct.get_last_error())
            prev=gui.SelectObject(mem,bitmap)
            if method=='wm':
                x,y=gui.GetWindowRect(h)[:2]
                gdi.SetViewportOrgEx(w.HDC(int(mem)),x-rect[0],y-rect[1],None)
                send(h,0x0317,int(mem),0x1C,300)
            elif method=='client':send(h,0x0318,int(mem),0x1C,300)
            elif method=='blt':
                gui.BitBlt(mem,0,0,width,height,dc,0,0,con.SRCCOPY)
            elif method in ('print','full'):
                if not user.PrintWindow(h,mem,3 if method=='full' else 1):raise RuntimeError('Window rendering failed')
            else:raise ValueError('Unknown capture backend')
            gdi.GdiFlush()
            pixels=np.ctypeslib.as_array((ct.c_uint8*(4*height*width)).from_address(addr.value))
            image=cv2.cvtColor(pixels.reshape(height,width,4),cv2.COLOR_BGRA2BGR)
        finally:
            if prev:gui.SelectObject(mem,prev)
            if bitmap:gui.DeleteObject(bitmap)
            gui.DeleteDC(mem)
            gui.ReleaseDC(h,dc)
        if bounds(h)!=rect:raise RuntimeError('Target moved while reading')
        return Frame(image,t,clock(),rect,h,self.owner)
    def hit(self,frame,point):
        if frame.hwnd!=self.hwnd or frame.pid!=self.owner or frame.rect!=self.check():raise RuntimeError('Stale geometry')
        h=self.hwnd;x,y=map(int,point)
        if not (0<=x<frame.rect[2] and 0<=y<frame.rect[3]):raise ValueError('Outside the window')
        absolute=gui.ClientToScreen(h,(x,y))
        for _ in range(18):
            # RealChildWindowFromPoint handles transparent group-box interiors in native dialogs.
            child=user.RealChildWindowFromPoint(h,w.POINT(x,y))
            if not child or child==h:child=user.ChildWindowFromPointEx(h,w.POINT(x,y),1|2|4)
            if not child or h==child:break
            if pid(child)!=self.owner or not gui.IsChild(self.hwnd,child):raise RuntimeError('Target ownership changed')
            h=child;x,y=gui.ScreenToClient(h,absolute)
        if pid(h)!=self.owner or not gui.IsWindowEnabled(h) or not gui.IsWindowVisible(h):raise RuntimeError('Control unavailable')
        return h,(x,y)
    def click(self,frame,point,gate=None):
        h,(x,y)=self.hit(frame,point)
        lp=(x&65535)|((y&65535)<<16)
        t=clock()
        send(h,con.WM_MOUSEMOVE,0,lp)
        if gate is not None and not gate():raise RuntimeError('Operation interrupted before press')
        if pid(h)!=self.owner or self.check()!=frame.rect:raise RuntimeError('Stale target')
        # Only send to this client's own native child. Release even if the application opens a modal window.
        down=clock()
        try:send(h,con.WM_LBUTTONDOWN,con.MK_LBUTTON,lp)
        finally:
            if gui.IsWindow(h) and pid(h)==self.owner:
                up=clock();send(h,con.WM_LBUTTONUP,0,lp)
            else:raise RuntimeError('Target closed on press')
        return dict(start=t,press=down,release=up,returned=clock(),at=[int(point[0]),int(point[1])],client=[x,y],child=h)
