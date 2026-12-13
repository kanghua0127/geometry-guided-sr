from pathlib import Path
import random
import csv
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

def pair_files(hr,lr):
    def index(root,low=False):
        out={}
        for p in sorted(Path(root).glob('*.png')):
            key=p.stem.removesuffix('x4') if low else p.stem
            if key in out:raise ValueError('duplicate pair '+key)
            out[key]=p
        return out
    a,b=index(hr),index(lr,True)
    if not a or a.keys()!=b.keys():raise ValueError(f'Missing/empty pairs HR-only={a.keys()-b.keys()}, LR-only={b.keys()-a.keys()}')
    return [(k,a[k],b[k]) for k in sorted(a)]

def tensor(p):return torch.from_numpy(np.array(Image.open(p).convert('RGB'),dtype=np.float32).transpose(2,0,1).copy())/255
class PairedSR(Dataset):
    def __init__(self,hr,lr,patch=None,augment=True):self.pairs=pair_files(hr,lr);self.patch=patch;self.augment=augment
    def __len__(self):return len(self.pairs)
    def __getitem__(self,i):
        key,h,l=self.pairs[i];h,l=tensor(h),tensor(l)
        if h.shape[1:]!=tuple(4*n for n in l.shape[1:]):raise ValueError('Require exact x4 sizes: '+key)
        if self.patch:
            p=self.patch;y=random.randrange(l.shape[1]-p+1);x=random.randrange(l.shape[2]-p+1)
            l=l[:,y:y+p,x:x+p];h=h[:,4*y:4*(y+p),4*x:4*(x+p)]
            if self.augment:
                for dim in (1,2):
                    if random.random()<.5:l=l.flip(dim);h=h.flip(dim)
                k=random.randrange(4);l=l.rot90(k,(1,2));h=h.rot90(k,(1,2))
        return {'id':key,'lr':l,'hr':h}
