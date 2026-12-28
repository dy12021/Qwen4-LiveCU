"""Load each compressed dataset once into a preallocated GPU tensor. Avoid an extra torch.cat."""
from pathlib import Path
import numpy as np,torch
def packed(root,sources,device):
    spans=[]
    for name,aug in sources:
        path=root/f'data/{name}-feat-{aug}.npz'
        with np.load(path) as data:
            lens=data['lens']
            ids=data['ids']
            spans.append((name,aug,path,lens,ids))
    x=torch.empty((sum(int(row[3].sum()) for row in spans),2048),device=device,dtype=torch.float16)
    offset=0
    for name,aug,path,lens,ids in spans:
        with np.load(path) as data:
            values=data['x']
            assert values.dtype==np.float16 and values.shape==(int(lens.sum()),2048)
            x[offset:offset+len(values)].copy_(torch.from_numpy(values))
            offset+=len(values)
            del values
    assert offset==len(x)
    return x,spans
