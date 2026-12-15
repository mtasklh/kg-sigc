"""Numerical tests using real semantic data and synthetic seen features only. No accuracy claims."""
from itertools import combinations
from pathlib import Path
import argparse
import numpy as np
import torch
from model import KGSIGC,means,metrics,norm_adj
from prepare import DATASETS,BASE,get_split,get_counts,save_csv,read_json,sha

def check(ds,index):
    cfg=get_split(ds,index)
    cls=cfg['seen']+cfg['unseen']
    k=len(cfg['seen'])
    folder=BASE/'outputs'/ds
    with np.load(folder/f'split_{index}.npz',allow_pickle=False) as f:
        a=dict(f)
    assert a['classes'].tolist()==cls and a['K']==k and a['source'].item()==cfg['source']
    c=get_counts(ds)
    assert sum(c.values())==read_json(BASE/'data'/ds/'audit.json')['n_valid_rows']
    assert sha(BASE/'data'/ds/'counts.csv')==read_json(folder/'training.json')['input_sha256']
    B=np.array([[('scene:'+s,'incluede','object:'+o) in c for o in a['objects']] for s in cls])
    np.testing.assert_array_equal(B,a['B'])
    w=np.log((1+len(cls))/(1+B.sum(0)))
    np.testing.assert_allclose(w,a['omega'])
    g=(B*w)@a['Eo']
    g/=np.linalg.norm(g,axis=1,keepdims=True)
    np.testing.assert_allclose(g,a['G'],atol=1e-6)
    np.testing.assert_array_equal(a['Aso'],B[:k])
    np.testing.assert_array_equal(a['As'][:k,k:],B[:k])
    np.testing.assert_array_equal(a['As'],a['As'].T)
    assert a['As'].sum()==2*B[:k].sum()
    np.testing.assert_allclose(norm_adj(torch.tensor(a['As']).double()),a['As_hat'],atol=1e-6)
    identical=[(i,j) for i,j in combinations(range(k,len(cls)),2) if np.array_equal(g[i],g[j])]
    records=[]
    for mode in ['directed','mirrored']:
        torch.manual_seed(31)
        y=torch.arange(k).repeat(3)
        x=torch.randn(len(y),1024)*.1
        net=KGSIGC(a,means(x,y,k),mode)
        with torch.no_grad():
            net.W.normal_(std=.05) # asymmetry to test Eq. (5)
        parts=net.objective(x,y)
        parts['total'].backward()
        dw=net.W.grad.norm().item()
        du=net.Wu.weight.grad.norm().item()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
        assert ((dw==0 and du==0) if mode=='directed' else (dw>0 and du>0)),(mode,dw,du)
        net.eval()
        with torch.no_grad():
            P,q,aux=net.prototypes()
            alpha,beta=aux['alpha'],aux['beta']
            assert torch.allclose(alpha.sum(0),torch.ones(len(cls)-k))
            assert torch.allclose(beta.sum(),torch.tensor(1.)) and not beta.diag().any()
            assert torch.allclose(aux['At'][k:,:k],alpha.T)
            assert torch.allclose(aux['At'][k:,k:],beta.T)
            s1=net.G[k+1]@net.W@net.G[k]
            s2=net.G[k]@net.W@net.G[k+1]
            assert torch.allclose(beta[0,1]/beta[1,0],torch.exp(s1-s2),rtol=1e-5)
            for i,j in identical:
                assert torch.allclose(P[i],P[j],atol=2e-6)
            cal=net.calibration(x,y)
            test=torch.randn(11,1024)*.1
            pred=net.infer(test,P,cal)
            assert torch.allclose(pred['scores'][:,k:],pred['initial'][:,k:])
            assert torch.allclose(pred['scores'][:,:k],pred['initial'][:,:k]-.5*pred['Sood'][:,None])
            assert torch.allclose(pred['scores'][:3],net.infer(test[:3],P,cal)['scores'],atol=1e-5)
        records.append((ds,index,'Fig.6' if index==1 else 'generated',mode,k,len(cls)-k,
            sum(p.numel() for p in net.parameters()),dw,du,
            '|'.join(cls[i]+'='+cls[j] for i,j in identical) or '-', 'PASS'))
    return records

def run(out):
    torch.set_num_threads(1)
    # Unequal class sizes must not induce a sample-average metric.
    r,_=metrics(torch.tensor([0,0,0,1,2,2,3]),torch.tensor([0,0,0,0,2,0,3]),2,4)
    assert r==dict(S=50.,U=75.,H=60.)
    rows=[]
    for ds in DATASETS:
        for i in range(1,5):
            rows.extend(check(ds,i))
            print(ds,i,rows[-1][-2:],flush=True)
    save_csv(out,['dataset','split','source','graph','K','U','parameters','dW_norm_synthetic',
        'dWu_norm_synthetic','indistinguishable_unseen_pairs','checks'],rows)
    print('PASS. Real KG + synthetic visual inputs. No classification accuracy measured.')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=BASE/'outputs'/'checks.csv')
    run(p.parse_args().out)
