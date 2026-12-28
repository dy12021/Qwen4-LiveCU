"""Verify and extract exactly two upstream subtrees, then apply the reviewed LiveCU patches."""
import argparse, hashlib, json, re, tempfile, zipfile
from pathlib import Path
root = Path(__file__).resolve().parents[1]
patches = root/'patches'
pin = json.loads((patches/'strata.json').read_text('utf8'))
runtime = root/'runtime'
def sha(b): return hashlib.sha256(b).hexdigest()
def require(ok, msg):
    if not ok: raise RuntimeError(msg)

def patched(original, diff):
    """Apply the fixed unified hunks exactly. No shell, global Git configuration or fuzzy offsets."""
    lines=original.splitlines(keepends=True)
    patch=diff.replace(b'\r\n',b'\n').splitlines(keepends=True)
    require(patch[0].startswith(b'--- ') and patch[1].startswith(b'+++ '),'Invalid diff header')
    out=[]
    start=0
    i=2
    while i<len(patch):
        h=re.fullmatch(rb'@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@[^\n]*\n',patch[i])
        require(h is not None,'Unexpected patch header')
        a,n,b,m=map(int,h.groups(b'1'))
        pos=max(0,a-1)
        require(start<=pos<=len(lines),'Overlapping hunks')
        out.extend(lines[start:pos])
        require(len(out)==max(0,b-1),'Unexpected target offset')
        i+=1
        before=[];after=[]
        while i<len(patch) and not patch[i].startswith(b'@@ '):
            marker,payload=patch[i][:1],patch[i][1:]
            require(marker in (b' ',b'+',b'-'),'Unsupported patch line')
            if marker!=b'+':before.append(payload)
            if marker!=b'-':after.append(payload)
            i+=1
        require(len(before)==n and len(after)==m and before==lines[pos:pos+n],'Patch context mismatch')
        out.extend(after);start=pos+n
    return b''.join(out+lines[start:])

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
        before=target.read_bytes().replace(b'\r\n',b'\n') if target.exists() else b''
        require((sha(before) if before else None)==fp['src'],key)
        result=patched(before,(patches/fp['patch']).read_bytes())
        require(sha(result)==fp['out'],'Patch mismatch: '+key)
        target.write_bytes(result)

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
