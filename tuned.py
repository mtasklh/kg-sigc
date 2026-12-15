"""Tuned KG-SIGC. Reuses VGG16, TransH, SISS, the two GCN layers and the VAE."""
import math
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F
import numpy as np
from prepare import BASE,get_counts,get_split,read_json,sha
from model import VAE, norm_adj, metrics

def unit(x):
    return F.normalize(x,dim=-1,eps=1e-8)

def graph_input(ds,index):
    split=get_split(ds,index)
    folder=BASE/'outputs'/ds
    if read_json(folder/'training.json')['input_sha256']!=sha(BASE/'data'/ds/'counts.csv'):
        raise ValueError('Graph changed. Run semantic.py again.')
    with np.load(folder/f'split_{index}.npz',allow_pickle=False) as f:
        kg=dict(f)
    names=split['seen']+split['unseen']
    if kg['classes'].tolist()!=names or int(kg['K'])!=len(split['seen']):
        raise ValueError('Split/graph mismatch. Rebuild with semantic.py')
    counts=get_counts(ds)
    arr=np.array([[counts[('scene:'+c,'incluede','object:'+o)] for o in kg['objects']] for c in names],dtype=np.float32)
    if not np.array_equal(arr>0,kg['B']): raise ValueError('Membership mismatch')
    return dict(E=torch.tensor(kg['Eo'],dtype=torch.float32),count=torch.tensor(arr),
                omega=torch.tensor(kg['omega'],dtype=torch.float32))

def semantics(kg,tf,idf):
    # Eq. 1/2: tf=0, idf=1 reproduces the original set aggregation prior to centering.
    f=kg['count']
    df_weight=(1-idf)+idf*kg['omega']
    w=(f>0).float()*f.clamp_min(1).pow(tf)*df_weight
    w=w/w.sum(1,keepdim=True).clamp_min(1e-8)
    g=unit(w@kg['E'])
    return unit(g-g.mean(0)),w

def blocks(x,alpha,power):
    # One VGG16. Balance the scale of fc7, average and max before the original Wk.
    out=[]
    for branch,weight in zip(x.split([4096,512,512],1),[alpha,(1-alpha)*.5,(1-alpha)*.5]):
        out.append(math.sqrt(weight)*unit(branch.clamp_min(0).pow(power)))
    return torch.cat(out,dim=1)

def transform(x,c,center):
    return unit(blocks(x,c['global_weight'],c['power'])-center)

def class_means(x,y,k):
    if len(y)!=len(x) or y.min()<0 or y.max()>=k: raise ValueError('Non-support label')
    # No scatter reductions: stable on both CPU and GPU.
    result=torch.stack([x[y==i].mean(0) for i in range(k)])
    if not torch.isfinite(result).all(): raise ValueError('Missing support category')
    return result

class Net(nn.Module):
    def __init__(self,kg,c,dim):
        super().__init__()
        self.c=c
        g,w=semantics(kg,c['tf'],c['idf'])
        self.register_buffer('G',g)
        self.register_buffer('mix',w)
        self.register_buffer('objects',unit(kg['E']-kg['E'].mean(0)))
        self.W=nn.Parameter(torch.eye(g.shape[1]))
        self.Wk=nn.Linear(5120,dim,bias=False)
        self.Wu=nn.Linear(300,dim,bias=False)
        self.Wo=nn.Linear(300,dim,bias=False)
        self.Ws=nn.Linear(dim,dim,bias=False)
        self.Wt=nn.Linear(dim,dim,bias=False)
        self.W0=nn.Linear(dim,dim,bias=False)
        # Identity initialization protects the geometry of pretrained features.
        for layer in [self.Ws,self.Wt,self.W0]: nn.init.eye_(layer.weight)
        self.vae=VAE(dim,min(dim,256),64)

    def visual(self,x):
        return unit(self.Wk(x))

    def graph(self,pv,known,query):
        # pv contains ONLY the support prototypes. Query images never enter propagation.
        K,U=self.G[known],self.G[query]
        k=len(K)
        if len(U)<2: raise ValueError('UUCC requires at least two query classes')
        alpha=(K@self.W@U.T/self.c['tau']).softmax(0)
        eye=torch.eye(len(U),dtype=torch.bool,device=U.device)
        score=(U@self.W@U.T).T.masked_fill(eye,-torch.inf)
        beta=(score/self.c['tau']).softmax(0)  # incoming, no self-neighbors
        # Eq.7/8 with nonnegative weighted memberships.
        b=self.mix[known]
        m=b.shape[1]
        vs=torch.cat((F.pad(b,(k,0)),F.pad(b.T,(0,m))),dim=0)
        vertical=norm_adj(vs)
        o=self.Wo(self.objects)
        src=torch.cat((pv,unit(o)))
        kc=vertical[:k]@self.Ws(src)+self.W0(pv)
        k1=unit(F.leaky_relu(kc,negative_slope=.8))
        u0=unit(self.Wu(U))
        u1=unit(self.W0(u0))
        # Eq.10: retain K -> U. Control the contribution of the semantic residual
        # so that it cannot drown out cross-domain messages.
        t=float(self.c['uucc'])
        rs=float(self.c['residual'])
        horizontal=torch.cat((pv.new_zeros(k,k+len(U)),torch.cat((alpha.T,t*beta.T),1)))
        a=norm_adj(horizontal)[k:]
        hk=unit(a[:,:k]@self.Wt(k1))
        hu=a[:,k:]@self.Wt(u1)+self.W0(u0)
        pred=unit(F.leaky_relu(hk+rs*hu,negative_slope=.8))
        return pred,alpha,beta

    def losses(self,xb,yb,raw_means,support,query):
        c=self.c
        f=self.visual(xb)
        p=self.visual(raw_means)
        cls=F.cross_entropy(f@p.T/c['temperature'],yb)
        # A random subset of *training* classes plays unseen for the alignment loss.
        # Detach visual targets to stop alignment from pulling all of them together.
        q,_,_=self.graph(p[support].detach(),support,query)
        align=(1-(q*p[query].detach()).sum(1)).mean()
        # Train the original VAE on detached unit vectors. No gradients shrinking Wk.
        vf=f.detach()
        hat,mu,lv=self.vae(vf)
        rec=(hat-vf).square().sum(1).mean()
        kl=.5*(lv.exp()+mu.square()-1-lv).sum(1).mean()
        loss=cls+c['lambda1']*align+c['lambda2']*(rec+c['kl']*kl)
        return loss,torch.stack([cls,align,rec,kl]).detach()

    def evidence(self,f,p):
        hat=self.vae(f)[0]
        rec=(hat-f).square().sum(1)
        geo=(2-2*(f@p.T).amax(1)).clamp_min(0).sqrt()
        return torch.stack([geo,rec],1)

def train(x,y,kg,c,seed,dim,device,steps,batch=64,trace=False):
    if not torch.isfinite(x).all() or x.shape!=(len(y),5120): raise ValueError('Bad features')
    k=int(y.max())+1
    if k<3: raise ValueError('Need at least 3 training classes')
    torch.manual_seed(seed)
    device=torch.device(device)
    center=blocks(x,c['global_weight'],c['power']).mean(0,keepdim=True)
    x=transform(x,c,center)
    means=class_means(x,y,k).to(device)
    net=Net(kg,c,dim).to(device)
    opt=torch.optim.Adam([
        {'params':net.Wk.parameters(),'lr':c['visual_lr']},
        {'params':[net.W,*net.Wu.parameters(),*net.Wo.parameters(),*net.Ws.parameters(),
                   *net.Wt.parameters(),*net.W0.parameters()],'lr':c['graph_lr']},
        {'params':net.vae.parameters(),'lr':c['vae_lr']}])
    # Class-balanced batches; sample only seen support data.
    rng=np.random.default_rng(seed)
    members=[np.where(y.numpy()==i)[0] for i in range(k)]
    jobs=[]
    for m in members:
        jobs.append(rng.choice(m,size=(steps,batch),replace=True))
    idx=np.stack(jobs,0)
    cats=rng.integers(k,size=(steps,batch))
    draws=idx[cats,np.arange(steps)[:,None],np.arange(batch)[None,:]]
    net.train()
    history=[]
    qn=max(2,min(k-1,round(k*.3)))
    for step in range(steps):
        ids=torch.as_tensor(draws[step],dtype=torch.long)
        perm=torch.tensor(rng.permutation(k),dtype=torch.long,device=device)
        opt.zero_grad(set_to_none=True)
        value,parts=net.losses(x[ids].to(device),y[ids].to(device),means,perm[qn:],perm[:qn])
        value.backward()
        if step==0 or step+1==steps or (trace and (step+1)%10==0):
            grad=net.W.grad.norm().item()
            if step==0 and not grad>0: raise RuntimeError('W has no gradient. Check semantic diversity.')
            history.append([step+1,float(value.detach()),*parts.tolist(),grad])
        torch.nn.utils.clip_grad_norm_(net.parameters(),10.,error_if_nonfinite=True)
        opt.step()
    net.eval()
    with torch.no_grad():
        p=net.visual(means)
        q,alpha,beta=net.graph(p,torch.arange(k,device=device),torch.arange(k,len(kg['count']),device=device))
        # LOOCV estimate of the nearest centroid distance on training data.
        n=torch.bincount(y,minlength=k).to(device)
        if (n<2).any(): raise ValueError('Need at least two training examples per class')
        evidence=[]
        for offset in range(0,len(x),256):
            z=x[offset:offset+256].to(device)
            f=net.visual(z)
            labels=y[offset:offset+len(z)].to(device)
            ref=net.visual(means[labels]*n[labels,None]-z)
            scores=f@p.T
            scores.scatter_(1,labels[:,None],(f*ref).sum(1,keepdim=True))
            geo=(2-2*scores.amax(1)).clamp_min(0).sqrt()
            rec=(net.vae(f)[0]-f).square().sum(1)
            evidence.append(torch.stack((geo,rec),1))
        ev=torch.cat(evidence)
        med=torch.quantile(ev,.5,dim=0)
        spread=(torch.quantile(ev,.90,dim=0)-med).clamp_min(1e-5)
        state={'center':center,'p':p.cpu(),'q':q.cpu(),'alpha':alpha.cpu(),'beta':beta.cpu(),
               'med':med.cpu(),'spread':spread.cpu()}
    return net,state,history

@torch.no_grad()
def predict(net,state,x):
    device=net.W.device
    p=state['p'].to(device)
    prototypes=torch.cat([p,state['q'].to(device)])
    scores,ev=[],[]
    for batch in x.split(512):
        f=net.visual(transform(batch,net.c,state['center']).to(device))
        scores.append((f@prototypes.T).cpu())
        ev.append(net.evidence(f,p).cpu())
    norm=((torch.cat(ev)-state['med'])/state['spread']).clamp(-2.,3.)
    return torch.cat(scores),norm

def calibrated(logits,ev,k,gate):
    # gamma controls dynamic evidence. bias corrects the average domain offset.
    rho=gate['geo']
    d=gate['bias']+gate['gamma']*(rho*ev[:,0]+(1-rho)*ev[:,1])
    z=logits.clone()
    z[:,:k]-=d[:,None]
    return z,d
