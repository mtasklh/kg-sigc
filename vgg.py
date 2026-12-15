"""Frozen VGG16, one forward for fc7 and conv5_3. No extra visual model."""
from pathlib import Path
import os
import numpy as np
from PIL import Image
import torch
from torchvision import models
from torchvision.transforms import Compose, Resize, InterpolationMode, ToTensor, Normalize
from prepare import sha

def forward(model,b):
    local=model.features[:-1](b)    # after relu5_3, before pool5
    global_in=model.avgpool(model.features[-1](local)).flatten(1)
    glob=model.classifier[:5](global_in)  # fc7 + relu, before dropout
    return torch.cat([glob,local.mean((2,3)),local.amax((2,3))],1)

class FrozenVGG:
    def __init__(self,root,device,cache,weights=None,bs=16,flip=False):
        self.root=Path(root)
        self.device=device
        self.weights=weights
        self.bs=bs
        self.flip=flip
        self.wid=sha(weights) if weights else 'IMAGENET1K_V1-397923af'
        self.dir=Path(cache)/('fc7_conv53_full224_v1_'+self.wid+('_flip' if flip else ''))
        self.dir.mkdir(parents=True,exist_ok=True)
        self.net=None
        self.transforms=Compose([Resize((224,224),interpolation=InterpolationMode.BILINEAR),
            ToTensor(),Normalize([.485,.456,.406],[.229,.224,.225])])
    def setup(self):
        if self.weights:
            v=models.vgg16(weights=None)
            v.load_state_dict(torch.load(self.weights,map_location='cpu',weights_only=True))
        else:
            v=models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_V1)
        self.net=v.to(self.device).eval().requires_grad_(False)
    @torch.no_grad()
    def read(self,rows,stage):
        result=np.empty((len(rows),5120),dtype=np.float32)
        for lo in range(0,len(rows),self.bs):
            todo,images=[],[]
            for j,(file,_,_) in enumerate(rows[lo:lo+self.bs],lo):
                p=self.root/file
                cache=self.dir/(sha(p)+'.npy')
                if cache.exists():
                    result[j]=np.load(cache,allow_pickle=False)
                else:
                    with Image.open(p) as im: images.append(self.transforms(im.convert('RGB')))
                    todo.append((j,cache))
            if todo:
                if self.net is None: self.setup()
                b=torch.stack(images).to(self.device)
                f=forward(self.net,b)
                if self.flip: f=(f+forward(self.net,b.flip(-1)))*.5
                if not torch.isfinite(f).all(): raise ValueError('Nonfinite VGG16 feature')
                for (idx,path),v in zip(todo,f.cpu().numpy()):
                    result[idx]=v
                    tmp=path.with_suffix(f'.{os.getpid()}.tmp.npy')
                    np.save(tmp,v,allow_pickle=False)
                    tmp.replace(path)
            end=min(lo+self.bs,len(rows))
            if lo==0 or (lo//self.bs+1)%10==0 or end==len(rows):
                print(f'{stage} VGG16 {end}/{len(rows)}',flush=True)
        if not np.isfinite(result).all(): raise ValueError('Corrupted VGG16 feature cache')
        return torch.from_numpy(result)
    def release(self):
        self.net=None
        if str(self.device).startswith('cuda'): torch.cuda.empty_cache()

class CachedVGG:
    def __init__(self,path):
        self.path=path
        with np.load(path,allow_pickle=False) as d:
            self.idx={name:i for i,name in enumerate(d['ids'].tolist())}
        self.wid=sha(path)
    def read(self,rows,stage):
        with np.load(self.path,allow_pickle=False) as d:
            x=d['X'][[self.idx[r[0]] for r in rows]].astype('float32')
        if x.shape!=(len(rows),5120) or not np.isfinite(x).all(): raise ValueError('Expected fc7+conv5_3 features of shape N x 5120')
        return torch.from_numpy(x)
    def release(self): pass
