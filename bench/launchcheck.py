from editor import *
import zipfile
desk=require_private()
dpi()
for a in [[],['-multiInst','-nosession','-noPlugin','-noUpdater'],['-multiInst','-nosession','-noPlugin','-noUpdater','-Lenglish']]:
    with tempfile.TemporaryDirectory(dir=ROOT/'runtime',ignore_cleanup_errors=True) as f:
        p=Path(f)
        with zipfile.ZipFile(ROOT/'runtime/npp.zip') as z:
            for k in z.namelist():
                if not k.startswith(('plugins','updater')) and p in (p/k).resolve().parents:z.extract(k,p)
        (p/'notes.txt').write_text('hello there')
        prog=PrivateApp([str(p/'notepad++.exe')]+(a or ['-multiInst'])+[str(p/'notes.txt')],p,desk)
        time.sleep(.85)
        print(a,prog.poll(),[(h,gui.GetClassName(h),s) for h,pid,s in visible() if pid==prog.pid])
        if prog.poll() is None:prog.terminate()
        prog.wait(2)
