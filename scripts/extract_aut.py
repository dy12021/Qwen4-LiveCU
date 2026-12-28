"""Separate only the 525 tensors comprising the official Qwen3-Omni AuT tower. No pickle, no remote code."""
from pathlib import Path
import json,shutil,sys,hashlib,struct,os
root=Path(__file__).resolve().parents[1]/'models'
p=root/'shard01.partial'
ref=json.loads((root/'origin.json').read_text('utf8'))
expected=next(v for v in ref['siblings'] if v['rfilename']=='model-00001-of-00015.safetensors')
assert expected['lfs']['sha256']=='f95d142b727fbd0698f0ed9478e222d4f29467df855e21862e46bd1401049065'
dest=root/'qwen3-aut.safetensors'
with p.open('rb') as f:
    n=struct.unpack('<Q',f.read(8))[0]
    assert n==187528
    hdr=json.loads(f.read(n))
    a={k.removeprefix('thinker.audio_tower.'):v for k,v in hdr.items() if k.startswith('thinker.audio_tower.')}
    seq=[v['data_offsets'] for v in a.values()]
    assert seq[0][0]==0 and all(i[1]==j[0] for i,j in zip(seq,seq[1:])) and len(seq)==525
    size=seq[-1][1];assert size==1295854336 and p.stat().st_size>=n+8+size
    meta={'model':ref['id'],'revision':ref['sha'],'tensor_count':len(seq),'bytes':size,'source_size':expected['size'],'expected_sha256':expected['lfs']['sha256']}
    m=json.dumps(dict(__metadata__={'format':'pt','revision':ref['sha']},**a),separators=(',',':')).encode()
    m+=b' '*(-len(m)%8)
    temp=dest.with_suffix('.tmp')
    h=hashlib.sha256()
    with temp.open('wb') as out:
        out.write(struct.pack('<Q',len(m))+m)
        while size:
            chunk=f.read(min(8<<20,size))
            if not chunk:raise EOFError()
            size-=len(chunk);h.update(chunk);out.write(chunk)
    meta['payload_sha256']=h.hexdigest()
    if dest.exists():
        with dest.open('rb') as z,temp.open('rb') as w:
            assert hashlib.file_digest(z,'sha256').digest()==hashlib.file_digest(w,'sha256').digest()
        temp.unlink()
    else:temp.replace(dest)
if p.stat().st_size==expected['size']:
    with p.open('rb') as f:
        meta['source_sha256']=hashlib.file_digest(f,'sha256').hexdigest()
        assert meta['source_sha256']==expected['lfs']['sha256']
with dest.open('rb') as f:meta['file_sha256']=hashlib.file_digest(f,'sha256').hexdigest()
(root/'audio-provenance.json').write_text(json.dumps(meta,indent=2),'utf8')
print(meta)
