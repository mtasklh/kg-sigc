"""Inventory by class; index files only. Training images and final evaluation images are read separately."""
import argparse
import csv
import hashlib
import random
import re
from pathlib import Path
import numpy as np
import torch
from prepare import BASE, DATASETS, get_split, save_csv, sha

EXT={'.jpg','.jpeg','.tif','.tiff','.png','.bmp'}
def key(s):
    return re.sub(r'[-_ ]','',s.lower())

def inventory(ds,classes,images=None,features=None):
    # Reading names and labels does not use test pixels or feature values in fitting.
    names={key(s):s for s in classes}
    if len(names)!=len(classes): raise ValueError('Ambiguous names')
    items={s:[] for s in classes}
    if images is not None:
        paths=set()
        for sub in sorted(images.iterdir()):
            if not sub.is_dir() or sub.name.startswith('.'): continue
            files=[f for f in sorted(sub.rglob('*')) if f.suffix.lower() in EXT and f.is_file() and not f.name.startswith('.')]
            if not files: continue
            if key(sub.name) not in names: raise ValueError(f'Unrecognized class {sub.name}. Specify the direct parent of class folders.')
            for f in files:
                resolved=f.resolve()
                if resolved in paths: raise ValueError(f'Duplicate image path: {f}')
                paths.add(resolved)
                items[names[key(sub.name)]].append(f.relative_to(images).as_posix())
    else:
        with np.load(features,allow_pickle=False) as d:
            if not {'X','labels','ids'}<=set(d.files): raise ValueError('NPZ needs X, labels, ids')
            labels,ids=d['labels'],d['ids']
            if labels.dtype.kind!='U' or ids.dtype.kind!='U' or labels.ndim!=1 or ids.shape!=labels.shape:
                raise ValueError('ids and labels must be one-dimensional NumPy Unicode arrays')
            for s,f in zip(labels.tolist(),ids.tolist()):
                items[names[key(s)]].append(f)
    all_ids=[f for v in items.values() for f in v]
    if len(set(all_ids))!=len(all_ids) or not all(all_ids): raise ValueError('Need globally unique nonempty image IDs')
    if ds in ('UCM','NWPU'):
        per=100 if ds=='UCM' else 700
        correct=all(len(v)==per for v in items.values())
    else:
        correct=len(all_ids)==10000 and all(220<=len(v)<=420 for v in items.values())
    if not correct:
        raise ValueError('Check counts against Table 1: '+str({s:len(v) for s,v in items.items()}))
    return items

def partition(cfg,items,seed,manifest=None):
    # Stable per-class ordering; independent of the order of classes and training seed.
    seen=cfg['seen']
    classes=seen+cfg['unseen']
    if manifest:
        with manifest.open(encoding='utf-8-sig',newline='') as f:
            rows=[(r['id'],r['class'],r['subset']) for r in csv.DictReader(f)]
    else:
        rows=[]
        for s in classes:
            files=sorted(items[s])
            random.Random(f"{cfg['dataset']}|{s}|{seed}").shuffle(files)
            nt=len(files)*9//10
            for j,file in enumerate(files):
                subset='unseen_test' if s not in seen else ('train' if j<nt else 'seen_test')
                rows.append((file,s,subset))
    expected={(f,s) for s in classes for f in items[s]}
    if len(rows)!=len(expected) or {(f,s) for f,s,t in rows}!=expected: raise ValueError('Manifest mismatch or duplicate')
    for s in classes:
        subset=[t for _,name,t in rows if name==s]
        nt=len(items[s])*9//10
        if s in seen:
            ok=subset.count('train')==nt and subset.count('seen_test')==len(items[s])-nt
        else:
            ok=set(subset)=={'unseen_test'}
        if not ok: raise ValueError('Bad image split: '+s)
    return rows

def count_rows(rows):
    return {t:sum(x[2]==t for x in rows) for t in ['train','seen_test','unseen_test']}

def save_manifest(path,rows):
    save_csv(path,['id','class','subset'],rows)
    print(path,count_rows(rows),flush=True)

def extract(model,tensor):
    # Optional diagnostic choice. VGG16 last max pool -> 512 spatial means + 512 maxima.
    # KG-SIGC does not specify this reduction.
    a=model(tensor)
    return torch.cat((a.mean((2,3)),a.amax((2,3))),1)

class FeatureSource:
    def __init__(self,args,device):
        self.features=args.features
        self.images=args.images
        self.device=device
        self.bs=args.vgg_batch
        self.model=None
        self.cache=args.cache/args.dataset
        self.weight_file=args.weights
        if self.features:
            self.origin='provided-1024'
            self.model_id=sha(self.features)
        else:
            if args.visual!='vgg16-pool':
                raise ValueError('The paper omits the VGG16 reduction. For a diagnostic only, select --visual vgg16-pool.')
            self.origin='vgg16-pool: implementation assumption'
            self.model_id=sha(self.weight_file) if self.weight_file else 'IMAGENET1K_V1_397923af'
            self.cache=self.cache/('meanmax_v1_'+self.model_id)

    def setup(self):
        import torchvision.models as models
        weights=models.VGG16_Weights.IMAGENET1K_V1
        if self.weight_file:
            vgg=models.vgg16(weights=None)
            vgg.load_state_dict(torch.load(self.weight_file,map_location='cpu',weights_only=True))
        else:
            vgg=models.vgg16(weights=weights)
        self.model=vgg.features.eval().to(self.device)
        self.transform=weights.transforms()

    @torch.no_grad()
    def read(self,rows,stage):
        if self.features:
            with np.load(self.features,allow_pickle=False) as d:
                ids=d['ids'].tolist()
                idx={s:i for i,s in enumerate(ids)}
                source=d['X']
                if source.shape!=(len(ids),1024):
                    raise ValueError('Expected [N,1024]')
                X=np.asarray(source[[idx[s] for s,_,_ in rows]],dtype=np.float32)
        else:
            from PIL import Image
            self.cache.mkdir(parents=True,exist_ok=True)
            X=np.empty((len(rows),1024),dtype=np.float32)
            done=0
            for lo in range(0,len(rows),self.bs):
                todo,images=[],[]
                for i in range(lo,min(lo+self.bs,len(rows))):
                    path=self.images/rows[i][0]
                    # A frozen per-image function: never fit to other images or batch statistics.
                    cache=self.cache/(sha(path)+'.npy')
                    if cache.exists():
                        X[i]=np.load(cache,allow_pickle=False)
                    else:
                        if self.model is None: self.setup()
                        with Image.open(path) as im:
                            images.append(self.transform(im.convert('RGB')))
                        todo.append((i,cache))
                if todo:
                    z=extract(self.model,torch.stack(images).to(self.device)).cpu().numpy()
                    for (i,cache),feat in zip(todo,z):
                        X[i]=feat
                        np.save(cache,feat,allow_pickle=False)
                done=min(lo+self.bs,len(rows))
                if done%(10*self.bs)==0 or done==len(rows):
                    print(f'{stage} VGG16 {done}/{len(rows)}',flush=True)
        if not np.isfinite(X).all(): raise ValueError('Invalid feature values')
        return torch.from_numpy(X)

def add_input(p):
    g=p.add_mutually_exclusive_group(required=True)
    g.add_argument('--images',type=Path,help='direct parent of class folders')
    g.add_argument('--features',type=Path,help='NPZ: X[N,D], labels[N], ids[N]')
    p.add_argument('--dataset',choices=DATASETS,required=True)
    p.add_argument('--split',default='1',choices=['1','2','3','4','all'])
    p.add_argument('--image-seed',type=int,default=42)
    p.add_argument('--manifest',type=Path,help='one split only, columns id,class,subset')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    add_input(p)
    p.add_argument('--out',type=Path,default=BASE/'manifests')
    args=p.parse_args()
    if args.manifest and args.split=='all': p.error('One manifest applies to one split')
    for i in (range(1,5) if args.split=='all' else [int(args.split)]):
        cfg=get_split(args.dataset,i)
        items=inventory(args.dataset,cfg['seen']+cfg['unseen'],args.images,args.features)
        rows=partition(cfg,items,args.image_seed,args.manifest)
        print(cfg['source'])
        save_manifest(args.out/f'{args.dataset}_{i}_images.csv',rows)
