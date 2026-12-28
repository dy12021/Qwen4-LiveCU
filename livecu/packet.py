"""Audio tensor wire format. This module has no desktop dependencies."""
import hashlib,struct
import numpy as np
from dataclasses import dataclass
@dataclass(frozen=True)
class Part:
    ids:tuple
    payload:bytes=b''
    kind:str='text'
    n:int=0
    @property
    def key(self):return hashlib.sha256(self.payload).hexdigest()[:14] if self.payload else ''
def audio_part(x,wrap=False):
    mat=np.ascontiguousarray(np.asarray(x,'<f4').reshape(-1,2048))
    n=len(mat)
    if not np.isfinite(mat).all() or not 1<=n<=256:raise ValueError('Invalid audio block')
    payload=struct.pack('<5i',0x31415543,n,n,1,2048)+mat.tobytes()
    ids=(248076,)*n
    if wrap:ids=(248070,)+ids+(248071,)
    return Part(ids,payload,'audio',n)
