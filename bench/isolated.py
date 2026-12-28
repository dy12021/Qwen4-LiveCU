"""Run a named benchmark in a fresh, never-switched Windows desktop. Does not enumerate or click user windows."""
import ctypes as c,os,subprocess,sys,uuid,time
from ctypes import wintypes as w
from pathlib import Path
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
import win32process,win32event,win32api,win32con
u=c.WinDLL('user32',use_last_error=True)
u.CreateDesktopW.argtypes=[w.LPCWSTR,w.LPCWSTR,c.c_void_p,w.DWORD,w.DWORD,c.c_void_p];u.CreateDesktopW.restype=w.HANDLE
u.CloseDesktop.argtypes=[w.HANDLE]
u.GetThreadDesktop.argtypes=[w.DWORD];u.GetThreadDesktop.restype=w.HANDLE
u.GetUserObjectInformationW.argtypes=[w.HANDLE,c.c_int,c.c_void_p,w.DWORD,c.c_void_p]
def current_desktop():
    b=c.create_unicode_buffer(256)
    if not u.GetUserObjectInformationW(u.GetThreadDesktop(win32api.GetCurrentThreadId()),2,b,c.sizeof(b),None):raise c.WinError(c.get_last_error())
    return b.value
def require_private():
    name=current_desktop()
    if not name.startswith('Q4LiveTest_') or name!=os.environ.get('Q4_TEST_DESKTOP'):raise RuntimeError('Only available on a dedicated test desktop')
    return name
def main():
    tag=sys.argv[1]
    filename=sys.argv[2]
    if not tag.replace('_','').isalnum() or not filename.replace('_','').isalnum():raise ValueError()
    target=root/'bench'/f'{filename}.py'
    assert target.is_file() and filename!='isolated'
    desktop='Q4LiveTest_'+uuid.uuid4().hex
    handle=u.CreateDesktopW(desktop,None,None,0,0x000F01FF,None)
    if not handle:raise c.WinError(c.get_last_error())
    try:
        si=win32process.STARTUPINFO()
        si.lpDesktop='WinSta0\\'+desktop
        si.dwFlags=win32con.STARTF_USESHOWWINDOW
        si.wShowWindow=win32con.SW_HIDE
        cmd=[sys.executable,'-B','-X','utf8','-u',str(root/'bench/isolated.py'),'--child',tag,filename]+sys.argv[3:]
        env=dict(os.environ,Q4_TEST_DESKTOP=desktop)
        h,t,pid,_=win32process.CreateProcess(sys.executable,subprocess.list2cmdline(cmd),None,None,False,0x08000000,env,str(root),si)
        print('Private worker',pid,'separate desktop',desktop,'no desktop switch',flush=True)
        win32api.CloseHandle(t)
        try:
            while win32event.WaitForSingleObject(h,200)!=0:pass
            code=win32process.GetExitCodeProcess(h)
        finally:win32api.CloseHandle(h)
        print((root/'logs'/f'{tag}.txt').read_text('utf8',errors='replace')[-1650:])
        sys.exit(code)
    finally:u.CloseDesktop(handle)
if __name__=='__main__':
    if sys.argv[1]=='--child':
        import traceback,runpy
        tag,filename=sys.argv[2:4]
        sys.stdout=sys.stderr=(root/'logs'/f'{tag}.txt').open('w',encoding='utf8',buffering=1)
        try:
            print('isolated:',require_private())
            sys.path.insert(0,str(root/'bench'))
            path=str(root/'bench'/f'{filename}.py')
            sys.argv=[path,tag]+sys.argv[4:]
            runpy.run_path(path,run_name='__main__')
        except Exception:traceback.print_exc();sys.exit(1)
    else:main()
