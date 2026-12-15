"""Run tuned KG-SIGC. Only the support classes' training images are available to model selection."""
import argparse
from pathlib import Path
import hashlib
import json
import platform
import sys
import numpy as np
import torch
from prepare import BASE, DATASETS, read_json,write_json,save_csv,sha,get_split
from visual import add_input,inventory,partition,count_rows,save_manifest
from vgg import FrozenVGG,CachedVGG
from tuned import Net,train,predict,calibrated,graph_input,metrics
from search import configs,assess

PRESETS={'quick':(2,2,20,512),'standard':(6,4,45,1024),'full':(12,6,75,1024)}

def summarize(out):
    result=[]
    by={}
    for file in sorted(out.glob('*/split_*/seed_*/result.json')):
        d=read_json(file)
        key=(d['dataset'],d['split'],d['origin'],d['config'])
        vals=[d['test'][j] for j in 'SUH']
        result.append([*key,d['seed'],*vals])
        by.setdefault(key,[]).append(vals)
    if result:
        save_csv(out/'all_runs.csv',['dataset','split','source','config','seed','S','U','H'],result)
        rows=[]
        for key,arr in by.items():
            a=np.array(arr)
            mu=a.mean(0)
            sd=a.std(0,ddof=1) if len(a)>1 else [None]*3
            rows.append([*key,len(a),*mu,*sd])
        save_csv(out/'summary.csv',['dataset','split','source','config','n','S_mean','U_mean','H_mean','S_sd','U_sd','H_sd'],rows)
    return result

def save_test(net,state,x,y,rows,cls,k,best,where,report):
    z,e=predict(net,state,x)
    out,delta=calibrated(z,e,k,best['gate'])
    if not torch.isfinite(out).all(): raise FloatingPointError('Non-finite scores')
    pred=out.argmax(1)
    test,cm=metrics(y,pred,k,len(cls))
    raw,_=metrics(y,z.argmax(1),k,len(cls))
    np.savez_compressed(where/'scores.npz',truth=y.numpy(),pred=pred.numpy(),raw=z.numpy(),scores=out.numpy(),
                        evidence=e.numpy(),delta=delta.numpy(),classes=np.array(cls),ids=np.array([r[0] for r in rows]))
    save_csv(where/'confusion_counts.csv',['true / predicted',*cls],[(name,*row) for name,row in zip(cls,cm.tolist())])
    save_csv(where/'per_class.csv',['class','group','N','correct','recall_pct'],
        [(name,'seen' if i<k else 'unseen',int(cm[i].sum()),int(cm[i,i]),100*int(cm[i,i])/int(cm[i].sum())) for i,name in enumerate(cls)])
    save_csv(where/'predictions.csv',['id','truth','subset','predicted','before_gate','geo_norm','rec_norm','seen_penalty'],
             [(f,s,t,cls[j],cls[p],*ev,g) for (f,s,t),j,p,ev,g in
              zip(rows,pred.tolist(),z.argmax(1).tolist(),e.tolist(),delta.tolist())])
    report.update(test=test,uncalibrated=raw,seen_predictions=int((pred<k).sum()),
                  unseen_predictions=int((pred>=k).sum()))
    write_json(where/'result.json',report)
    print("FINAL TEST",report['dataset'],report['split'],"seed",report['seed'],
          ' '.join(f'{j}={test[j]:.2f}%' for j in 'SUH'),flush=True)

def one(a,i,src):
    ds=a.dataset
    cfg=get_split(ds,i)
    classes=cfg['seen']+cfg['unseen']
    k=len(cfg['seen'])
    origin='Fig.6' if i==1 else 'generated'
    dest=a.out/ds/f'split_{i}'
    dest.mkdir(parents=True,exist_ok=True)
    items=inventory(ds,classes,a.images,a.features)
    rows=partition(cfg,items,a.image_seed,a.manifest)
    train_rows=[r for r in rows if r[2]=='train']
    test_rows=[r for r in rows if r[2]!='train']
    if not set(r[1] for r in train_rows)==set(cfg['seen']): raise ValueError('Seen train mismatch')
    if set(r[0] for r in train_rows)&set(r[0] for r in test_rows): raise ValueError('ID overlap')
    print(f'\n{ds} {k}/{len(classes)-k} | {cfg["source"]} | {count_rows(rows)}',flush=True)
    if a.check_only:
        save_manifest(dest/'checked_manifest.csv',rows)
        return
    kg=graph_input(ds,i)
    options,grid=configs(a.grid,a.candidates)
    # Prevent mixed experiments when resuming. Allow additional final seeds.
    fingerprint=hashlib.sha256(json.dumps(rows,ensure_ascii=False).encode('utf-8')).hexdigest()
    provenance=dict(dataset=ds,split=i,origin=origin,manifest_id=fingerprint,
        model='VGG16-fc7-conv53',feature_id=src.wid,flip=a.flip,grid=sha(a.grid),
        semantic=sha(BASE/'outputs'/ds/f'split_{i}.npz'),counts_sha256=sha(BASE/'data'/ds/'counts.csv'),
        script_sha256={file:sha(BASE/file) for file in ['tuned.py','search.py','vgg.py','model.py']},
        settings={key:getattr(a,key) for key in ['steps','dim','folds','val_seed','image_seed','batch','candidates']})
    recipe=dest/'protocol.json'
    if recipe.exists() and read_json(recipe)!=provenance:
        raise RuntimeError(f'运行配置已改变，请换新的 --out 目录，避免混用实验。{dest}')
    write_json(recipe,provenance)
    save_manifest(dest/'manifest.csv',rows)
    write_json(dest/'classes.json',cfg)
    write_json(dest/'grid_snapshot.json',grid)
    labels={s:j for j,s in enumerate(classes)}
    def encode(data): return torch.tensor([labels[r[1]] for r in data],dtype=torch.long)
    wanted=[s for s in a.seeds if not (dest/f'seed_{s}'/'result.json').exists()]
    if not wanted and not a.validate_only:
        print('Completed; no seeds missing.')
        return
    x=src.read(train_rows,'seen training')
    src.release()
    y=encode(train_rows)
    fit_id=hashlib.sha256(x.numpy().tobytes()).hexdigest()
    fpath=dest/'train_sha256.txt'
    if fpath.exists() and fpath.read_text().strip()!=fit_id: raise ValueError('Training features changed; use a fresh --out.')
    fpath.write_text(fit_id+'\n')
    vp=dest/'validation'
    if (vp/'selected.json').exists():
        best=read_json(vp/'selected.json')
    else:
        best=assess(x,y,kg,k,len(classes)-k,options,grid,a.folds,a.val_seed,
                  a.dim,a.device,a.steps,a.batch,vp,[r[0] for r in train_rows])
    print('Chosen by seen-only validation:',best['config']['name'],best['gate'],flush=True)
    if a.validate_only: return
    # Commit every final seed before any final test access.
    for seed in wanted:
        where=dest/f'seed_{seed}'
        where.mkdir(exist_ok=True)
        print('Final fit',ds,i,'seed',seed,flush=True)
        net,state,hist=train(x,y,kg,best['config'],seed,a.dim,a.device,a.steps,a.batch,True)
        save_csv(where/'training.csv',['step','objective','cls','alignment','reconstruction','kl','W_grad_norm'],hist)
        np.savez_compressed(where/'prototypes.npz',**{n:t.numpy() for n,t in state.items()})
        torch.save({'weights':net.cpu().state_dict(),'state':state,'config':best['config'],'gate':best['gate'],
                    'classes':classes,'k':k,'dim':a.dim},where/'model.pt')
        del net
    del x
    xt=src.read(test_rows,'final test')
    src.release()
    yt=encode(test_rows)
    for seed in wanted:
        where=dest/f'seed_{seed}'
        pack=torch.load(where/'model.pt',map_location='cpu',weights_only=True)
        net=Net(kg,pack['config'],a.dim)
        net.load_state_dict(pack['weights'])
        net.to(a.device).eval()
        info=dict(dataset=ds,split=i,origin=origin,config=best['config']['name'],seed=seed,counts=count_rows(rows),
                  selected=best,device=a.device,versions=dict(torch=str(torch.__version__),numpy=np.__version__,
                  python=platform.python_version()),manifest_sha256=sha(dest/'manifest.csv'),
                  trained_W_change=float((net.W.detach().cpu()-torch.eye(300)).norm()))
        save_test(net,pack['state'],xt,yt,test_rows,classes,k,best,where,info)
        del net,pack
        summarize(a.out)

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    add_input(p)
    p.add_argument('--weights',type=Path,help='Optional local VGG16 ImageNet state_dict')
    p.add_argument('--cache',type=Path,default=BASE/'cache')
    p.add_argument('--out',type=Path,default=BASE/'results')
    p.add_argument('--grid',type=Path,default=BASE/'grid.json')
    p.add_argument('--preset',choices=PRESETS,default='standard')
    p.add_argument('--seeds',type=int,nargs='+',default=[42,123,3407])
    p.add_argument('--val-seed',type=int,default=42)
    p.add_argument('--vgg-batch',type=int,default=16)
    p.add_argument('--flip',action='store_true',help='Average VGG16 features over original and horizontal flip')
    p.add_argument('--batch',type=int,default=64)
    p.add_argument('--threads',type=int,default=3)
    for key in ('steps','folds','dim','candidates'): p.add_argument('--'+key,type=int)
    p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--check-only',action='store_true')
    p.add_argument('--validate-only',action='store_true')
    a=p.parse_args(argv)
    if a.manifest and a.split=='all': p.error('A manifest is specific to one split.')
    if a.features and (a.weights or a.flip): p.error('Do not mix features with --weights or --flip.')
    for key,v in zip(('candidates','folds','steps','dim'),PRESETS[a.preset]):
        if getattr(a,key) is None: setattr(a,key,v)
    if min(a.steps,a.dim,a.folds,a.threads,a.vgg_batch,a.candidates,a.batch)<1: p.error('Parameters must be positive')
    if len(set(a.seeds))!=len(a.seeds) or min(a.seeds+[a.val_seed])<0: p.error('Seeds must be unique and nonnegative')
    if a.device.startswith('cuda') and not torch.cuda.is_available(): p.error('CUDA unavailable. Use CPU or install matching PyTorch.')
    torch.set_num_threads(a.threads)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    src=None
    if not a.check_only:
        src=CachedVGG(a.features) if a.features else FrozenVGG(a.images,a.device,a.cache/a.dataset,a.weights,a.vgg_batch,a.flip)
    for i in (range(1,5) if a.split=='all' else [int(a.split)]):
        one(a,i,src)
    if not (a.check_only or a.validate_only):
        summarize(a.out)
        print('Summary:',a.out/'summary.csv')
if __name__=='__main__': main()
