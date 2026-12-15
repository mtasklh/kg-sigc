"""检查三份原始 zip，保留每个文件的三元组多重性；不依赖 pandas。"""
import argparse
import csv
import hashlib
import io
import json
import random
import zipfile
from collections import Counter
from pathlib import Path

BASE = Path(__file__).resolve().parent
DATASETS = {"UCM": [16,13,10,7], "AID": [25,20,15,10], "NWPU": [35,30,25,20]}
TOTAL = {"UCM":21, "AID":30, "NWPU":45}
# KG-SIGC, p.30, Fig.6. Naming follows the supplied files.
UNSEEN = {
    "UCM": "freeway golfcourse intersection mediumresidential storagetanks".split(),
    "AID": "DenseResidential Forest Desert Pond Mountain".split(),
    "NWPU": ("airport basketball_court circular_farmland cloud dense_residential "
             "desert harbor intersection medium_residential sparse_residential").split()
}
OBJECTS = sorted(("plane ship storage-tank baseball-diamond tennis-court swimming-pool "
                  "ground-track-field harbor bridge large-vehicle mall-vehicle helicopter "
                  "roundabout soccer-ball-field basketball-court").split())
SPATIAL = {"around","nearby","far_wary","on","contain","alignment","adjacent","meet","cross"}

def write_json(path, value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n', encoding='utf-8')

def read_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(2**20),b''):
            h.update(chunk)
    return h.hexdigest()

def save_csv(path, fields, rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',newline='',encoding='utf-8-sig') as fp:
        w=csv.writer(fp)
        w.writerow(fields)
        w.writerows(rows)

def parse_class(buf, scene):
    from openpyxl import load_workbook
    book=load_workbook(io.BytesIO(buf),read_only=True,data_only=False)
    counts=Counter()
    try:
        for ws in book:
            for i,row in enumerate(ws.values,1):
                if all(x is None for x in row):
                    continue
                if (len(row)!=3 or not all(isinstance(x,str) and x.strip() for x in row)):
                    raise ValueError((scene,ws.title,i,row))
                h,t,r=(x.strip().lower() for x in row) # Excel is (head,tail,relation)
                if r=='incluede' and h==scene.lower() and t in OBJECTS:
                    fact=('scene:'+scene,r,'object:'+t)
                elif r=='beincluded' and t==scene.lower() and h in OBJECTS:
                    fact=('object:'+h,r,'scene:'+scene)
                elif r in SPATIAL and h in OBJECTS and t in OBJECTS:
                    fact=('object:'+h,r,'object:'+t)
                else:
                    raise ValueError(f'{scene} {ws.title} row {i}: {row}')
                counts[fact]+=1
    finally:
        book.close()
    direct={t for h,r,t in counts if r=='incluede'}
    inverse={h for h,r,t in counts if r=='beincluded'}
    local={x for h,r,t in counts if r in SPATIAL for x in (h,t)}
    if not direct or (inverse | local)-direct:
        raise ValueError(f'Check scene membership: {scene}')
    return counts

def prepare(ds, root, out=BASE, split_seed=42):
    path=root/(ds+'_triple_excel.zip')
    summary=[]
    all_counts=Counter()
    rows=[]
    with zipfile.ZipFile(path) as zf:
        files=sorted(n for n in zf.namelist() if n.lower().endswith('.xlsx') and not Path(n).name.startswith('~$'))
        scenes=[Path(n).stem for n in files]
        if len(scenes)!=TOTAL[ds] or len(set(scenes))!=len(scenes):
            raise ValueError(f'{ds}: {scenes}')
        if set(UNSEEN[ds])-set(scenes):
            raise ValueError('Unknown class in Fig.6')
        for ix,(scene,name) in enumerate(zip(scenes,files),1):
            counts=parse_class(zf.read(name),scene)
            all_counts.update(counts)
            rows.extend((scene,*k,v) for k,v in sorted(counts.items()))
            objs=sorted(t[7:] for _,r,t in counts if r=='incluede')
            summary.append((scene,sum(counts.values()),len(counts),len(objs),'|'.join(objs)))
            print(f'{ds} {ix:2}/{len(files)} {scene}  {summary[-1][1]:,} rows',flush=True)
    folder=out/'data'/ds
    save_csv(folder/'counts.csv',['workbook','head','relation','tail','count'],rows)
    save_csv(folder/'scenes.csv',['class','rows','local_unique','object_count','objects'],summary)
    write_json(folder/'audit.json',dict(dataset=ds,archive=path.name,sha256=sha(path),
        n_classes=len(scenes),n_valid_rows=sum(all_counts.values()),n_unique_typed=len(all_counts),
        n_per_workbook_unique=len(rows),relation_counts=dict(sorted(Counter({
        r:sum(c for (_,r0,_),c in all_counts.items() if r0==r) for r in {k[1] for k in all_counts}}).items())),
        counts_sha256=sha(folder/'counts.csv')))
    split=dict(dataset=ds,split=1,source='KG-SIGC Fig. 6, p. 30',
               seen=[s for s in scenes if s not in UNSEEN[ds]],unseen=UNSEEN[ds])
    write_json(out/'splits'/f'{ds}_1.json',split)
    make_splits(ds,out,split_seed)

def make_splits(ds,out=BASE,seed=42):
    # An explicit new, nested split design. Nothing is selected based on KG statistics/accuracy.
    base=read_json(out/'splits'/f'{ds}_1.json')
    pool=base['seen'].copy()
    random.Random(f'{ds}-{seed}').shuffle(pool)
    for i,k in enumerate(DATASETS[ds][1:],2):
        added=pool[:len(pool)-k]
        write_json(out/'splits'/f'{ds}_{i}.json',dict(dataset=ds,split=i,
            source='Generated, NOT original. Table 2 counts only. Nested extension of Fig. 6.',
            seed=seed,seen=[s for s in base['seen'] if s not in added],
            unseen=base['unseen']+added))

def get_counts(ds,root=BASE):
    folder=root/'data'/ds
    if sha(folder/'counts.csv')!=read_json(folder/'audit.json')['counts_sha256']:
        raise ValueError('counts.csv changed. Re-run prepare.py with the original zip file.')
    c=Counter()
    with (folder/'counts.csv').open(encoding='utf-8-sig') as f:
        for x in csv.DictReader(f):
            c[x['head'],x['relation'],x['tail']]+=int(x['count'])
    return c

def get_split(ds,index,root=BASE):
    if index not in range(1,5): raise ValueError(index)
    path=root/'splits'/f'{ds}_{index}.json'
    if not path.exists():
        raise FileNotFoundError(f'缺少划分文件 {path.name}，请先运行 prepare.py 或恢复 splits 中的对应文件。')
    cfg=read_json(path)
    seen,unseen=cfg['seen'],cfg['unseen']
    with (root/'data'/ds/'scenes.csv').open(encoding='utf-8-sig') as f:
        scenes={r['class'] for r in csv.DictReader(f)}
    if not (cfg['dataset']==ds and cfg['split']==index and
            len(seen)==DATASETS[ds][index-1] and len(seen)+len(unseen)==TOTAL[ds]
            and len(scenes)==TOTAL[ds] and set(seen+unseen)==scenes):
        raise ValueError('类别名单缺失、重复或比例不符')
    return cfg

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--zips',type=Path,default=BASE/'input')
    p.add_argument('--dataset',choices=[*DATASETS,'all'],default='all')
    p.add_argument('--split-seed',type=int,default=42)
    p.add_argument('--out',type=Path,default=BASE)
    a=p.parse_args()
    for ds in DATASETS if a.dataset=='all' else [a.dataset]:
        prepare(ds,a.zips,a.out,a.split_seed)
