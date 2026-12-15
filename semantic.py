"""TransH and KG-SIGC Eq. (1),(2),(7),(8s). Inputs are class-level knowledge only."""
from collections import defaultdict
import argparse
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from prepare import BASE, OBJECTS, DATASETS, get_counts, get_split, read_json, save_csv, write_json, sha

class TransH(nn.Module):
    """Wang et al., AAAI 2014, reference [37] of the supplied paper."""
    def __init__(self,n_entity,n_relation,dim=300):
        super().__init__()
        def unit(n):
            return nn.Parameter(F.normalize(torch.randn(n,dim),dim=1))
        self.e=unit(n_entity)
        self.w=unit(n_relation)
        self.d=unit(n_relation)

    def score(self,batch):
        h,r,t=batch.T
        n=self.w[r]
        # P_r h + d_r - P_r t = P_r(h-t) + d_r
        delta=self.e[h]-self.e[t]
        return (delta-(delta*n).sum(1,keepdim=True)*n+self.d[r]).square().sum(1)

    def penalty(self,epsilon):
        scale=F.relu(self.e.square().sum(1)-1).sum()
        ratio=(self.w*self.d).sum(1).square()/self.d.square().sum(1).clamp_min(1e-12)
        return scale+F.relu(ratio-epsilon**2).sum()

def sampling_tables(triples,ne,nr):
    # Bernoulli corruption with rejection of positives, precomputed for these small graphs.
    prob=np.zeros(nr)
    valid=np.ones((ne,nr,ne),dtype=bool)
    valid[tuple(triples.T)]=False
    for r in range(nr):
        subset=triples[triples[:,1]==r]
        tph=len(subset)/len(np.unique(subset[:,0]))
        hpt=len(subset)/len(np.unique(subset[:,2]))
        prob[r]=tph/(tph+hpt)
    h,r,t=triples.T
    hm,tm=valid.transpose(1,2,0)[r,t],valid[h,r]
    if not (hm.any(1).all() and tm.any(1).all()):
        raise ValueError('An entity has no admissible corruptions')
    return prob[r],hm,tm

def sample(triples,tables,rng):
    p,hm,tm=tables
    n=len(p)
    heads=rng.random(n)<p
    mask=np.where(heads[:,None],hm,tm)
    j=(mask.cumsum(1)>(rng.random(n)*mask.sum(1))[:,None]).argmax(1)
    neg=triples.copy()
    neg[np.arange(n),np.where(heads,0,2)]=j
    return neg

def fit(facts,epochs,seed,margin=1.,C=0.25,epsilon=1e-4,lr=1e-4,batch=64):
    # Use graph facts as a set. counts.csv preserves each row multiplicity.
    entities=sorted({x for h,r,t in facts for x in (h,t)})
    relations=sorted({r for _,r,_ in facts})
    ei={x:i for i,x in enumerate(entities)}
    ri={x:i for i,x in enumerate(relations)}
    arr=np.array([(ei[h],ri[r],ei[t]) for h,r,t in sorted(facts)],dtype=np.int64)
    tables=sampling_tables(arr,len(ei),len(ri))
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    model=TransH(len(ei),len(ri))
    opt=torch.optim.Adam(model.parameters(),lr=lr)
    pos=torch.from_numpy(arr)
    history=[]
    for ep in range(1,epochs+1):
        neg=torch.from_numpy(sample(arr,tables,rng))
        total=0.
        for idx in torch.randperm(len(arr)).split(batch):
            opt.zero_grad(set_to_none=True)
            rank=F.relu(margin+model.score(pos[idx])-model.score(neg[idx])).sum()
            loss=rank+C*model.penalty(epsilon)
            if not torch.isfinite(loss):
                raise FloatingPointError('TransH loss')
            loss.backward()
            opt.step()
            with torch.no_grad():
                model.w.copy_(F.normalize(model.w,dim=1))
            total+=rank.detach().item()
        history.append((ep,total/len(arr)))
        if ep in (1,epochs) or ep%100==0:
            print('TransH',ep,'mean ranking loss',round(history[-1][1],6),flush=True)
    tensors=dict(entities=np.array(entities),relations=np.array(relations),
                 E=model.e.detach().numpy(),normal=model.w.detach().numpy(),translation=model.d.detach().numpy())
    return tensors,history

def initial(facts,scenes,objects,E):
    # All classes in one task, INCLUDING unseen semantic priors. Eq. (1),(2)
    B=np.array([[int(('scene:'+s,'incluede','object:'+o) in facts or
                     ('object:'+o,'beincluded','scene:'+s) in facts) for o in objects] for s in scenes],dtype=np.int64)
    df=B.sum(axis=0)
    if (df==0).any(): raise ValueError('Inactive object')
    weight=np.log((len(scenes)+1.)/(df+1.))
    w=B*weight
    if (w.sum(axis=1)<=0).any(): raise ValueError('Eq. (2) has zero denominator')
    w/=w.sum(1,keepdims=True)
    g=w@E
    norms=np.linalg.norm(g,axis=1,keepdims=True)
    if (norms<1e-12).any(): raise ValueError('Zero scene vector')
    return dict(B=B,df=df,omega=weight,mix=w,G=(g/norms).astype('float32'),Eo=E)

def vertical(B,k):
    Aso=B[:k].copy()
    m=B.shape[1]
    A=np.zeros((k+m,k+m),dtype=np.int64)
    A[:k,k:]=Aso
    A[k:,:k]=Aso.T
    loop=A+np.eye(len(A))
    d=loop.sum(1)**-0.5
    return dict(Aso=Aso,As=A,As_hat=(d[:,None]*loop*d[None,:]).astype('float32'))

def build(ds,epochs,seed,root=BASE):
    facts=get_counts(ds,root)
    out=root/'outputs'/ds
    out.mkdir(parents=True,exist_ok=True)
    print(ds,'unique facts',len(facts),flush=True)
    state,history=fit(facts,epochs,seed)
    np.savez_compressed(out/'transh.npz',**state)
    save_csv(out/'transh_curve.csv',['epoch','mean_hinge_on_sampled_negatives'],history)
    objs=OBJECTS
    names=state['entities'].tolist()
    eo=state['E'][[names.index('object:'+o) for o in objs]]
    for idx in range(1,5):
        split=get_split(ds,idx,root)
        scenes=split['seen']+split['unseen']
        k=len(split['seen'])
        arr=initial(facts,scenes,objs,eo)
        A=vertical(arr['B'],k)
        assert np.allclose(np.linalg.norm(arr['G'],axis=1),1,atol=1e-6)
        assert np.allclose(A['As_hat'],A['As_hat'].T)
        np.savez_compressed(out/f'split_{idx}.npz',**arr,**A,classes=np.array(scenes),
            objects=np.array(objs),K=k,source=split['source'],dataset=ds,split=idx)
        if idx==1:
            save_csv(out/'weights.csv',['object','df','omega'],zip(objs,arr['df'],arr['omega']))
            save_csv(out/'membership.csv',['scene',*objs],[(s,*b) for s,b in zip(scenes,arr['B'])])
            same=defaultdict(list)
            for s,b in zip(scenes,arr['mix']): same[tuple(b)].append(s)
            write_json(out/'training.json',dict(epochs=epochs,seed=seed,margin=1.,C=.25,epsilon=1e-4,
                optimizer='Adam',lr=.0001,batch_size=64,dimension=300,unique_facts=len(facts),
                input_sha256=sha(root/'data'/ds/'counts.csv'),torch_version=str(torch.__version__),
                duplicate_aggregations=[group for group in same.values() if len(group)>1],
                first_epoch_hinge=history[0][1],last_epoch_hinge=history[-1][1]))
        print(ds,idx,'G',arr['G'].shape,'As',A['As'].shape,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',choices=[*DATASETS,'all'],default='all')
    p.add_argument('--epochs',type=int,default=500)
    p.add_argument('--seed',type=int,default=42)
    args=p.parse_args()
    if args.epochs<1: p.error('epochs must be positive')
    torch.set_num_threads(1)
    for ds in DATASETS if args.dataset=='all' else [args.dataset]:
        build(ds,args.epochs,args.seed)
