"""Verify and extract exactly two upstream subtrees, then apply the reviewed LiveCU patches."""
import os, argparse, hashlib, json, shutil, subprocess, tempfile, zipfile
from pathlib import Path
root = Path(__file__).resolve().parents[1]
patches = root/'patches'
pin = json.loads((patches/'strata.json').read_text('utf8'))
runtime = root/'runtime'
def sha(b): return hashlib.sha256(b).hexdigest()
def require(ok, msg):
    if not ok: raise RuntimeError(msg)

def source(path):
    if path: return path.resolve(strict=True)
    dest = runtime/(pin['commit']+'.zip')
    if dest.exists(): return dest
    import requests
    url = 'https://codeload.github.com/Niko1221/Strata/zip/'+pin['commit']
    part = dest.with_suffix('.partial')
    with requests.get(url, stream=True, timeout=(30,180)) as r:
        r.raise_for_status()
        with part.open('wb') as f:
            for b in r.iter_content(1<<20): f.write(b)
    with zipfile.ZipFile(part) as z:
        require(z.comment.decode()==pin['commit'], 'Unexpected archive revision')
    part.replace(dest)
    return dest

def unpack(src, path):
    with zipfile.ZipFile(src) as z:
        require(z.comment.decode()==pin['commit'], 'Wrong Strata revision')
        base=z.namelist()[0].split('/')[0]+'/'
        for folder, expect in pin['trees'].items():
            names = sorted(i.filename[len(base):] for i in z.infolist()
                           if i.filename.startswith(base+folder) and not i.is_dir())
            require(len(names)==expect['files'], 'Wrong subtree size')
            lines=[]
            for n in names:
                p=path/n
                require('\\' not in n and ':' not in n and '..' not in n.split('/') and path in p.resolve().parents,
                        'Unsafe archive path')
                b=z.read(base+n)
                lines.append(sha(b)+'  '+n+'\n')
                p.parent.mkdir(exist_ok=True,parents=True)
                p.write_bytes(b)
            require(sha(''.join(lines).encode())==expect['sha256'], 'Upstream bytes changed: '+folder)
    for key, fp in pin['files'].items():
        target=path/key
        if fp['src']:
            require(sha(target.read_bytes().replace(b'\r\n',b'\n'))==fp['src'],key)
            target.write_bytes(target.read_bytes().replace(b'\r\n',b'\n'))
        subprocess.run(['git','-c','core.autocrlf=false','apply','--whitespace=nowarn',str(patches/fp['patch'])],cwd=path,check=True,env=dict(os.environ,GIT_CEILING_DIRECTORIES=str(path.parent)))
        require(sha(target.read_bytes().replace(b'\r\n',b'\n'))==fp['out'],'Patch mismatch: '+key)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive',type=Path,help='Offline GitHub ZIP of the pinned Strata commit')
    args=parser.parse_args()
    runtime.mkdir(exist_ok=True)
    dest=runtime/'strata'
    if dest.exists():
        for key,item in pin['files'].items():
            require(sha((dest/key).read_bytes().replace(b'\r\n',b'\n'))==item['out'],
                    'Existing source differs. Use a clean build directory.')
        print('Keeping existing sources. Five patched files verified.')
        return
    with tempfile.TemporaryDirectory(dir=runtime) as tmp:
        path=Path(tmp)/'source'
        path.mkdir()
        unpack(source(args.archive),path)
        path.rename(dest)
    print('Verified upstream trees and patches at',pin['commit'])
if __name__=='__main__': main()