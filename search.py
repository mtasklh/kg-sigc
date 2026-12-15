"""Class-held-out validation using only the seen-class TRAIN partition."""
from itertools import product
from pathlib import Path
import numpy as np
import torch
from prepare import BASE,write_json,save_csv,read_json
from tuned import train,predict

def folds(y,k,u,nfold,seed):
    # Repeated class holdout. The real unseen labels and test features are never arguments.
    rng=np.random.default_rng(seed)
    q=max(2,min(k-4,round(k*u/(k+u))))
    order=rng.permutation(k)
    for i in range(nfold):
        if i and (i*q)%k==0: order=rng.permutation(k)
        target=order[(np.arange(q)+i*q)%k].tolist()
        source=[j for j in range(k) if j not in target]
        assert len(source)>=4
        ids,labels=[],[]
        for j,cl in enumerate(source+target):
            rows=rng.permutation(np.flatnonzero(y.numpy()==cl))
            if j<len(source):
                nt=max(2,int(.8*len(rows)))
                ids.extend(rows[:nt].tolist())
                labels.extend([j]*nt)
        # Disjoint visual evaluation subset for each pseudo-seen and pseudo-unseen class.
        train_mask=np.zeros(len(y),dtype=bool)
        train_mask[ids]=True
        vs=np.flatnonzero(~train_mask)
        mapping={v:j for j,v in enumerate(source+target)}
        vy=np.array([mapping[int(y[a])] for a in vs])
        yield source,target,torch.tensor(ids),torch.tensor(labels),torch.tensor(vs),vy

def gate_grid(grid):
    return [dict(bias=float(b),gamma=float(g),geo=float(w)) for b,g,w in
            product(grid['bias'],grid['gamma'],grid['geo']) if g!=0 or w==grid['geo'][0]]

def gate_scores(z,ev,y,k,n,gates):
    # Compute all gates with the domain margin; each domain's internal argmax is unchanged.
    z=z.numpy()
    ev=ev.numpy()
    ps=z[:,:k].argmax(1)
    pu=z[:,k:].argmax(1)+k
    margin=z[:,:k].max(1)-z[:,k:].max(1)
    coeff=np.asarray([[v['bias'],v['gamma']*v['geo'],v['gamma']*(1-v['geo'])] for v in gates],dtype=np.float32)
    count=np.bincount(y,minlength=n)
    if (count==0).any(): raise ValueError('Absent validation class')
    seen_ok=(ps==y)/count[y]/k
    un_ok=(pu==y)/count[y]/(n-k)
    results=[]
    for st in range(0,len(gates),48):
        a=coeff[st:st+48]
        known=margin[None,:]>=a[:,0:1]+a[:,1:2]*ev[None,:,0]+a[:,2:3]*ev[None,:,1]
        s=(known*seen_ok).sum(1)
        u=((~known)*un_ok).sum(1)
        h=2*s*u/(s+u+1e-12)
        results.append(100*np.stack([s,u,h],axis=1))
    return np.concatenate(results)

def assess(x,y,kg,k,u,cfgs,grid,nfold,seed,dim,device,steps,batch,dest,ids):
    if int(y.max())>=k or len(set(y.tolist()))!=k: raise ValueError('Only seen train samples may enter search')
    dest.mkdir(parents=True,exist_ok=True)
    gate=gate_grid(grid)
    scheme=list(folds(y,k,u,nfold,seed))
    write_json(dest/'folds.json',[dict(source=a,held_out=b,fit_positions=t.tolist(),
            validation_positions=v.tolist()) for a,b,t,_,v,_ in scheme])
    save_csv(dest/'input.csv',['position','training_id','seen_label'],zip(range(len(ids)),ids,y.tolist()))
    best=None
    leader=[]
    for ic,c in enumerate(cfgs):
        scores=[]
        for j,(source,target,t,ty,v,vy) in enumerate(scheme):
            idx=source+target
            g={'E':kg['E'],'count':kg['count'][idx],'omega':kg['omega']}
            net,st,history=train(x[t],ty,g,c,seed+13*j,dim,device,steps,batch)
            z,ev=predict(net,st,x[v])
            scores.append(gate_scores(z,ev,vy,len(source),k,gate))
            del net
        a=np.stack(scores)
        m=a.mean(0)
        sd=a[:,:,2].std(0)
        # H on pooled macro recalls plus average per-fold H; small penalty for instability.
        h_pool=2*m[:,0]*m[:,1]/(m[:,0]+m[:,1]+1e-12)
        value=.6*m[:,2]+.4*h_pool-.1*sd
        for i,g in enumerate(gate):
            leader.append([c['name'],*g.values(),*m[i].tolist(),sd[i],h_pool[i],value[i]])
        ix=int(np.argmax(value))
        print(f"  {ic+1:02}/{len(cfgs)} {c['name']}: val S/U/H={m[ix,0]:.2f}/{m[ix,1]:.2f}/{m[ix,2]:.2f}, rank={value[ix]:.2f}",flush=True)
        if best is None or value[ix]>best['rank']:
            best=dict(config=c,gate=gate[ix],val_metric_order=['S','U','H'],val_mean=m[ix].tolist(),
                fold_scores=a[:,ix,:].tolist(),rank=float(value[ix]),steps=steps,dim=dim,batch=batch)
        save_csv(dest/'leaderboard.csv',['config','bias','gamma','geo','S','U','mean_H','sd_H','pooled_H','rank'],
                 sorted(leader,key=lambda r:-r[-1]))
    write_json(dest/'selected.json',best)
    return best

def configs(path,limit):
    grid=read_json(path)
    cs=[{**grid['base'],**extra} for extra in grid['candidates'][:limit]]
    if not cs or len({x['name'] for x in cs})!=len(cs): raise ValueError('Check config names')
    for c in cs:
        if not (0<=c['global_weight']<=1 and 0<=c['idf']<=1 and c['tf']>=0 and min(c['temperature'],c['tau'],c['power'])>0):
            raise ValueError(c)
    return cs,grid
