"""Numerical and protocol checks, with synthetic features. These tests produce no experimental accuracy."""
import unittest
import numpy as np
import torch
from prepare import BASE,get_split,DATASETS
from search import folds,configs,gate_scores,gate_grid
from tuned import train,predict,graph_input,metrics,calibrated,semantics,Net,unit

class TestTuned(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(12)
        self.cfg,self.grid=configs(BASE/'grid.json',6)
    def test_all_graphs_and_class_holdout(self):
        for ds in DATASETS:
            for idx in range(1,5):
                meta=get_split(ds,idx)
                k=len(meta['seen'])
                u=len(meta['unseen'])
                y=torch.arange(k).repeat_interleave(10)
                kg=graph_input(ds,idx)
                for s,t,ii,sy,v,vy in folds(y,k,u,4,42):
                    self.assertGreaterEqual(len(s),4)
                    self.assertFalse(set(y[ii].tolist())&set(t))
                    self.assertFalse(set(ii.tolist())&set(v.tolist()))
                    self.assertEqual(len(v)+len(ii),len(y))
                    self.assertEqual(set(vy),set(range(k)))
                g=dict(kg,count=kg['count'][s+t])
                for c in self.cfg:
                    _,_,h=train(torch.rand(len(sy),5120),sy,g,c,42,64,'cpu',1,16)
                    self.assertGreater(h[0][-1],0)
    def test_no_gradient_from_vae_or_alignment_into_Wk(self):
        kg=graph_input('UCM',1)
        x=unit(torch.rand(16,5120)-.5)
        m=Net(kg,self.cfg[0],64)
        p=m.visual(x)
        q,a,b=m.graph(p[:10].detach(),torch.arange(10),torch.arange(10,16))
        self.assertTrue(torch.allclose(a.sum(0),torch.ones(6)))
        self.assertTrue(torch.allclose(b.sum(0),torch.ones(6)))
        self.assertFalse(b.diag().any())
        (1-(q*p[10:].detach()).sum(1)).mean().backward()
        self.assertIsNone(m.Wk.weight.grad)
        self.assertGreater(m.W.grad.norm().item(),0)
        m.zero_grad(set_to_none=True)
        loss,_=m.losses(x,torch.arange(16),x,torch.arange(10),torch.arange(10,16))
        loss.backward()
        ref=m.Wk.weight.grad.clone()
        m.zero_grad(set_to_none=True)
        torch.nn.functional.cross_entropy(m.visual(x)@m.visual(x).T/self.cfg[0]['temperature'],torch.arange(16)).backward()
        torch.testing.assert_close(ref,m.Wk.weight.grad)
    def test_gating_matches_brute_force(self):
        y=torch.tensor([0,0,0,1,2,2,3,3,3,4,4])
        z=torch.randn(len(y),5)
        ev=torch.randn(len(y),2)
        gates=gate_grid(self.grid)[::15]
        res=gate_scores(z,ev,y.numpy(),3,5,gates)
        for i,g in enumerate(gates):
            out,_=calibrated(z,ev,3,g)
            torch.testing.assert_close(out[:,3:],z[:,3:])
            r,_=metrics(y,out.argmax(1),3,5)
            np.testing.assert_allclose([r['S'],r['U'],r['H']],res[i],atol=1e-8)
    def test_evaluation_independent_of_other_images(self):
        kg=graph_input('UCM',1)
        y=torch.arange(16).repeat_interleave(4)
        net,st,_=train(torch.rand(len(y),5120),y,kg,self.cfg[0],42,64,'cpu',2)
        x=torch.rand(12,5120)
        a,b=predict(net,st,x)
        a0,b0=predict(net,st,x[:1])
        torch.testing.assert_close(a[:1],a0,atol=2e-5,rtol=1e-5)
        torch.testing.assert_close(b[:1],b0,atol=2e-4,rtol=1e-4)
    def test_frequency_disambiguation(self):
        kg=graph_input('NWPU',1)
        labels=get_split('NWPU',1)
        cls=labels['seen']+labels['unseen']
        i,j=cls.index('basketball_court'),cls.index('intersection')
        _,b=semantics(kg,0,1)
        _,w=semantics(kg,.5,.35)
        torch.testing.assert_close(b[i],b[j])
        self.assertGreater((w[i]-w[j]).norm().item(),.01)
if __name__=='__main__': unittest.main()
