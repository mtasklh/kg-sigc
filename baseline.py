"""Fit KG-SIGC on seen training samples, then evaluate once in the joint label space."""
import argparse
from pathlib import Path
import platform
import sys
import numpy as np
import torch
from prepare import BASE, get_split, write_json, read_json, sha, save_csv
from visual import add_input, inventory, partition, save_manifest, count_rows, FeatureSource
from model import KGSIGC, means, metrics

def train(X,y,kg,args,device):
    torch.manual_seed(args.seed)
    k=int(kg['K'])
    X,y=X.to(device),y.to(device)
    net=KGSIGC(kg,means(X,y,k),args.graph,args.edges).to(device)
    opt=torch.optim.Adam(net.parameters(),lr=1e-4)
    history=[]
    fields=['total','cls','align','vae','rec','kl']
    for ep in range(1,args.epochs+1):
        net.train()
        acc=torch.zeros(len(fields)+2,device=device,dtype=torch.float64)
        for ids in torch.randperm(len(y),device=device).split(64):
            opt.zero_grad(set_to_none=True)
            loss=net.objective(X[ids],y[ids],args.lambda1,args.lambda2)
            loss['total'].backward()
            vals=[loss[key].detach() for key in fields]+[net.W.grad.norm(),net.Wu.weight.grad.norm()]
            acc+=torch.stack(vals)*len(ids)
            opt.step()
        if not torch.isfinite(acc).all(): raise FloatingPointError(f'Invalid loss at epoch {ep}')
        row=[ep]+(acc/len(y)).tolist()
        history.append(row)
        if ep==1 or ep==args.epochs or ep%10==0:
            print(f'epoch {ep}/{args.epochs} total={row[1]:.5f} cls={row[2]:.5f} '
                  f'align={row[3]:.5f} vae={row[4]:.5f} grad_W={row[-2]:.3g}',flush=True)
    net.eval()
    cal=net.calibration(X,y)
    return net,cal,[['epoch',*fields,'mean_grad_W','mean_grad_Wu'],history]

def run_one(args,i,source,device):
    ds=args.dataset
    cfg=get_split(ds,i)
    cls=cfg['seen']+cfg['unseen']
    k=len(cfg['seen'])
    labels={s:j for j,s in enumerate(cls)}
    sem=BASE/'outputs'/ds/f'split_{i}.npz'
    with np.load(sem,allow_pickle=False) as f: kg=dict(f)
    if (kg['classes'].tolist()!=cls or int(kg['K'])!=k or str(kg['source'])!=cfg['source']
        or sha(BASE/'data'/ds/'counts.csv')!=read_json(sem.parent/'training.json')['input_sha256']):
        raise ValueError('Semantic file and source do not match. Run semantic.py again.')
    folder=args.out/ds/f'split_{i}'/f'{args.graph}_{args.edges}_{args.gate}_seed{args.seed}'
    folder.mkdir(parents=True,exist_ok=True)
    if (folder/'result.json').exists():
        raise FileExistsError(f'{folder} completed. Use a new --out to protect prior results.')
    print(ds,'split',i,cfg['source'],source.origin,args.graph,flush=True)
    items=inventory(ds,cls,args.images,args.features)
    rows=partition(cfg,items,args.image_seed,args.manifest)
    save_manifest(folder/'manifest.csv',rows)
    train_rows=[r for r in rows if r[2]=='train']
    test_rows=[r for r in rows if r[2]!='train']
    if {r[0] for r in train_rows}&{r[0] for r in test_rows}: raise ValueError('Overlap')
    def encode(rows): return torch.tensor([labels[r[1]] for r in rows],dtype=torch.long)
    y=encode(train_rows)
    # No extraction or normalization fitted on unseen or seen-test images.
    X=source.read(train_rows,'train')
    net,cal,history=train(X,y,kg,args,device)
    save_csv(folder/'loss.csv',*history)
    with torch.no_grad():
        P,q,aux=net.prototypes()
        if not torch.isfinite(P).all(): raise FloatingPointError('Prototype')
        close=[(cls[a],cls[b]) for a in range(k,len(cls)) for b in range(a+1,len(cls))
               if torch.allclose(P[a],P[b],atol=2e-6,rtol=1e-5)]
        np.savez_compressed(folder/'learned.npz',**{n:t.cpu().numpy() for n,t in
                         dict(P=P,qKG=q,W=net.W,**cal,**aux).items()})
        torch.save(net.state_dict(),folder/'model.pt')
    # Test data enter the computation only after training, calibration, and checkpointing.
    test_X=source.read(test_rows,'final-test')
    chunks=[net.infer(b.to(device),P,cal,args.gamma,args.gate) for b in test_X.split(512)]
    pred={n:torch.cat([x[n].cpu() for x in chunks]) for n in chunks[0]}
    if any(not torch.isfinite(t).all() for t in pred.values()): raise FloatingPointError('Prediction')
    truth=encode(test_rows)
    scores,cm=metrics(truth,pred['pred'],k,len(cls))
    np.savez_compressed(folder/'scores.npz',classes=np.array(cls),ids=np.array([r[0] for r in test_rows]),
                        truth=truth.numpy(),**{n:t.numpy() for n,t in pred.items()})
    save_csv(folder/'confusion_counts.csv',['true / predicted',*cls],[(s,*r) for s,r in zip(cls,cm.tolist())])
    save_csv(folder/'predictions.csv',['id','truth','pred','subset','u_rec','u_geo','S_ood'],
             [(f,s,cls[int(j)],stage,*ev,ood) for (f,s,stage),j,ev,ood in
              zip(test_rows,pred['pred'].tolist(),pred['u'].tolist(),pred['Sood'].tolist())])
    status='diagnostic only; not a verified reproduction of the original scores'
    result=dict(status=status,classes=cfg,graph=args.graph,visual=source.origin,visual_model_or_file=source.model_id,
        image_seed=None if args.manifest else args.image_seed,manifest_sha256=sha(folder/'manifest.csv'),
        semantic_sha256=sha(sem),counts=count_rows(rows),epochs=args.epochs,seed=args.seed,batch=64,lr=1e-4,
        optimizer='Adam',gamma=args.gamma,lambda1=args.lambda1,lambda2=args.lambda2,
        edges=args.edges,gate=args.gate,parameter_count=sum(p.numel() for p in net.parameters()),
        W_gradient_detected=any(r[-2]>0 for r in history[1]),nearly_identical_unseen=close,
        python=platform.python_version(),numpy=np.__version__,torch=str(torch.__version__),
        device=str(device),metrics_percent=scores)
    if 'torchvision' in sys.modules: result['torchvision']=str(sys.modules['torchvision'].__version__)
    write_json(folder/'result.json',result)
    print('FINAL TEST (%)',scores,'\n',status,flush=True)
    return [ds,i,cfg['source'],args.graph,args.seed,*scores.values(),result['W_gradient_detected'],status]

def main():
    p=argparse.ArgumentParser(description=__doc__)
    add_input(p)
    p.add_argument('--visual',choices=['vgg16-pool'],help='optional diagnostic image reduction')
    p.add_argument('--weights',type=Path,help='local torchvision VGG16 state_dict')
    p.add_argument('--vgg-batch',type=int,default=16)
    p.add_argument('--cache',type=Path,default=BASE/'feature_cache')
    p.add_argument('--graph',required=True,choices=['directed','mirrored'],
        help='directed = Fig.3 diagnostic, mirrored = experimental reverse SUCA edges')
    p.add_argument('--edges',choices=['both','suca','uucc','none'],default='both')
    p.add_argument('--gate',choices=['both','geo','vae','none'],default='both')
    p.add_argument('--gamma',type=float,default=0.5)
    p.add_argument('--lambda1',type=float,default=50.)
    p.add_argument('--lambda2',type=float,default=1.)
    p.add_argument('--epochs',type=int,default=50,help='implementation choice, not specified by KG-SIGC')
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--out',type=Path,default=BASE/'runs')
    p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    args=p.parse_args()
    if args.manifest and args.split=='all': p.error('One manifest applies to one split')
    if min(args.epochs,args.vgg_batch,args.threads)<1: p.error('epochs, threads, batch must be positive')
    if args.features and (args.visual or args.weights): p.error('Choose features or a VGG model')
    if args.graph=='directed': print('WARNING: directed SUCA and qKG=h2_seen disconnect W and Wu from Eq. (11).')
    else: print('WARNING: mirrored adds reverse SUCA edges as an experimental assumption.')
    torch.set_num_threads(args.threads)
    device=torch.device(args.device)
    source=FeatureSource(args,device)
    rows=[]
    for i in (range(1,5) if args.split=='all' else [int(args.split)]):
        rows.append(run_one(args,i,source,device))
        save_csv(args.out/args.dataset/f'summary_{args.split}_{args.graph}_{args.edges}_{args.gate}_seed{args.seed}.csv',
                 ['dataset','split','origin','graph','seed','S_percent','U_percent','H_percent','W_receives_grad','status'],rows)

if __name__=='__main__': main()
