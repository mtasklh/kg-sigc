"""KG-SIGC Eq. (3)–(25). Paper conventions and underdetermined choices are in README.md."""
import torch
from torch import nn
import torch.nn.functional as F

def norm_adj(A):
    # (8) receiver in rows, sender in columns, self-loops added before degree
    T=A+torch.eye(len(A),device=A.device,dtype=A.dtype)
    inv=T.sum(1).rsqrt()
    return inv[:,None]*T*inv[None,:]

def siss(G,k,W,graph,edges='both'):
    # (3),(4) e[k,u] = g_k^T W g_u. Column-wise softmax over seen k.
    K,U=G[:k],G[k:]
    alpha=(K@W@U.T).softmax(dim=0)
    # (5),(6) e[i,j] = g_j^T W g_i. Normalize across all ordered i != j.
    e=(U@W@U.T).T
    mask=torch.eye(len(U),device=G.device,dtype=torch.bool)
    beta=e.masked_fill(mask,-torch.inf).flatten().softmax(dim=0).reshape_as(e)
    if edges not in ('both','suca','uucc','none') or graph not in ('directed','mirrored'):
        raise ValueError((graph,edges))
    if edges not in ('both','suca'): alpha=alpha*0
    if edges not in ('both','uucc'): beta=beta*0
    # Fig.3 K -> U. Optional mirrored is an additional, EXPLICIT convention, not in Fig.3.
    top=torch.cat((G.new_zeros((k,k)),alpha if graph=='mirrored' else torch.zeros_like(alpha)),dim=1)
    bottom=torch.cat((alpha.T,beta.T),dim=1)
    A=torch.cat((top,bottom),dim=0)
    return alpha,beta,A,norm_adj(A)

def cosine(x,y):
    return F.normalize(x,dim=1)@F.normalize(y,dim=1).T

def means(x,y,k):
    if y.ndim!=1 or y.numel()!=len(x) or y.min()<0 or y.max()>=k:
        raise ValueError('Expected seen training labels only.')
    return torch.stack([x[y==j].mean(0) for j in range(k)])

class VAE(nn.Module):
    def __init__(self,d,h,z):
        super().__init__()
        self.enc=nn.Sequential(nn.Linear(d,h),nn.ReLU(),nn.Linear(h,z*2))
        self.dec=nn.Sequential(nn.Linear(z,h),nn.ReLU(),nn.Linear(h,d))

    def forward(self,x):
        mu,lv=self.enc(x).chunk(2,dim=1)
        z=mu+torch.randn_like(mu)*(0.5*lv).exp() if self.training else mu
        return self.dec(z),mu,lv

class KGSIGC(nn.Module):
    def __init__(self,kg,raw_means,graph,edges='both',dim=512,hidden=320,latent=160):
        super().__init__()
        self.graph,self.edges=graph,edges
        self.k=int(kg['K'])
        if tuple(raw_means.shape)!=(self.k,1024) or not torch.isfinite(raw_means).all():
            raise ValueError('Need K x 1024 seen-only means')
        for key in ['G','Eo','As_hat']:
            self.register_buffer(key,torch.as_tensor(kg[key],dtype=torch.float32))
        self.register_buffer('raw_means',raw_means.detach().float())
        self.W=nn.Parameter(torch.eye(300))
        self.Wk=nn.Linear(1024,dim,bias=False)
        self.Wu=nn.Linear(300,dim,bias=False)
        self.Wo=nn.Linear(300,dim,bias=False)
        self.Ws=nn.Linear(dim,dim,bias=False)
        self.Wt=nn.Linear(dim,dim,bias=False)
        self.W0=nn.Linear(dim,dim,bias=False)
        self.vae=VAE(dim,hidden,latent)

    def prototypes(self):
        k=self.k
        alpha,beta,At,At_hat=siss(self.G,k,self.W,self.graph,self.edges)
        # (9) three node types. Mean of seen training features only.
        pv=self.Wk(self.raw_means)
        u0=self.Wu(self.G[k:])
        o0=self.Wo(self.Eo)
        # (10) first layer on [K,O], unseen self-transformation only
        ko0=torch.cat((pv,o0))
        ko1=F.relu(self.As_hat@self.Ws(ko0)+self.W0(ko0))
        u1=F.relu(self.W0(u0))
        # Second layer on [K,U], residual uses h^(0) once, not h^(1).
        h0=torch.cat((pv,u0))
        h1=torch.cat((ko1[:k],u1))
        h2=F.relu(At_hat@self.Wt(h1)+self.W0(h0))
        # q_c^KG has no construction formula. Use the seen rows of the graph output.
        P=torch.cat((pv,h2[k:]))
        return P,h2[:k],dict(alpha=alpha,beta=beta,At=At,At_hat=At_hat)

    def objective(self,x,y,lambda1=50.,lambda2=1.):
        if y.min()<0 or y.max()>=self.k:
            raise ValueError('Unseen training sample rejected')
        P,q,_=self.prototypes()
        pv=P[:self.k]
        f=self.Wk(x)
        cls=F.cross_entropy(cosine(f,pv),y)                       # (12),(13)
        align=(1-F.cosine_similarity(pv,q,dim=1)).mean()          # (14)
        hat,mu,lv=self.vae(f)
        rec=(f-hat).square().sum(1).mean()                       # (16)
        kl=-0.5*(1+lv-mu.square()-lv.exp()).sum(1).mean()        # (17)
        vae=rec+kl                                                # (15)
        total=cls+lambda1*align+lambda2*vae                       # (11)
        return dict(total=total,cls=cls,align=align,rec=rec,kl=kl,vae=vae)

    def evidence(self,f,centers):
        hat=self.vae(f)[0]
        rec=(f-hat).square().sum(1)                             # (20)
        geo=torch.cdist(f,centers,compute_mode='donot_use_mm_for_euclid_dist').amin(1) # (21)
        return torch.stack((rec,geo),1)

    @torch.no_grad()
    def calibration(self,x,y):
        if self.training: raise ValueError('Call eval() first')
        f=self.Wk(x)
        centers=means(f,y,self.k)                                # (19)
        ev=torch.cat([self.evidence(b,centers) for b in f.split(512)])
        # The paper does not specify normalization. Fit min/max on seen-train only.
        return dict(centers=centers,low=ev.amin(0),high=ev.amax(0))

    @torch.no_grad()
    def infer(self,x,P,cal,gamma=.5,gate='both'):
        if self.training: raise ValueError('Call eval() first')
        f=self.Wk(x)                                             # (18)
        ini=cosine(f,P)
        ev=self.evidence(f,cal['centers'])
        span=cal['high']-cal['low']
        uv=((ev-cal['low'])/span.clamp_min(1e-12)).clamp(0,1)
        uv=torch.where(span>1e-12,uv,torch.zeros_like(uv))
        ood={'both':uv.sum(1),'geo':uv[:,1],'vae':uv[:,0],'none':uv[:,0]*0}[gate] # (22)
        z=ini.clone()
        z[:,:self.k]-=gamma*ood[:,None]                          # (23)
        return dict(scores=z,initial=ini,pred=z.argmax(1),u=ev,normalized=uv,Sood=ood)

def metrics(y,pred,k,n):
    y,pred=y.long().cpu(),pred.long().cpu()
    if y.ndim!=1 or y.shape!=pred.shape or not (0<k<n) or not len(y):
        raise ValueError('Invalid shape')
    if y.min()<0 or pred.min()<0 or y.max()>=n or pred.max()>=n:
        raise ValueError('Invalid labels')
    cm=torch.bincount(y*n+pred,minlength=n*n).view(n,n)
    if (cm.sum(1)==0).any(): raise ValueError('Missing evaluation class')
    recall=cm.diag().double()/cm.sum(1)
    s=recall[:k].mean().item()
    u=recall[k:].mean().item()                                    # (24)
    h=2*s*u/(s+u) if s+u else 0.                                 # (25)
    return dict(S=100*s,U=100*u,H=100*h),cm
