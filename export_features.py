"""Optional export of per-image, frozen VGG16 features. Has no dataset-fitted parameters."""
from pathlib import Path
import argparse
from prepare import BASE, DATASETS, get_split
from visual import inventory
from vgg import FrozenVGG
import torch
import numpy as np

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',choices=DATASETS,required=True)
    p.add_argument('--images',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--cache',type=Path,default=BASE/'cache')
    p.add_argument('--weights',type=Path)
    p.add_argument('--vgg-batch',type=int,default=16)
    p.add_argument('--flip',action='store_true')
    p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    a=p.parse_args()
    torch.set_num_threads(3)
    cfg=get_split(a.dataset,1)
    data=inventory(a.dataset,cfg['seen']+cfg['unseen'],a.images)
    rows=[(f,c,'frozen') for c in sorted(data) for f in sorted(data[c])]
    src=FrozenVGG(a.images,a.device,a.cache/a.dataset,a.weights,a.vgg_batch,a.flip)
    X=src.read(rows,'frozen')
    a.out.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(a.out,X=X.numpy(),ids=np.array([r[0] for r in rows]),
                        labels=np.array([r[1] for r in rows]),weights=src.wid,flip=a.flip)
    print(a.out,X.shape)
if __name__=='__main__': main()
