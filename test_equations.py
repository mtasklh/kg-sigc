"""Independent numerical checks. Run with python -m unittest -v."""
import unittest
import torch
import numpy as np
from torch.nn import functional as F
from prepare import get_counts,get_split,BASE
from semantic import TransH,fit,sampling_tables,sample
from model import means,metrics,KGSIGC,siss,norm_adj
from visual import partition,count_rows

class EquationTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(8)
        with np.load(BASE/'outputs'/'UCM'/'split_1.npz') as d:
            self.kg=dict(d)
        self.y=torch.arange(16).repeat(3)
        self.x=torch.randn(48,1024)*.02

    def test_transh(self):
        m=TransH(7,2)
        h,t=m.e[1],m.e[6]
        n=m.w[1]
        expected=((h-h.dot(n)*n)+m.d[1]-(t-t.dot(n)*n)).square().sum()
        self.assertAlmostEqual(m.score(torch.tensor([[1,1,6]])).item(),expected.item(),places=5)
        a=np.array([[0,0,1],[0,0,2],[1,1,0],[2,1,0]])
        tables=sampling_tables(a,4,2)
        np.testing.assert_allclose(tables[0],[2/3,2/3,1/3,1/3])
        rng=np.random.default_rng(3)
        for _ in range(25):
            b=sample(a,tables,rng)
            self.assertFalse(set(map(tuple,b)).intersection(map(tuple,a)))
            self.assertTrue(((a!=b).sum(1)==1).all())

    def test_role_separation_and_inverse_frequency(self):
        c=get_counts('UCM')
        self.assertIn(('scene:harbor','incluede','object:harbor'),c)
        j=self.kg['objects'].tolist().index('plane')
        self.assertEqual(self.kg['df'][j],17)
        self.assertAlmostEqual(self.kg['omega'][j],np.log(22/18))
        i=self.kg['classes'].tolist().index('runway')
        np.testing.assert_allclose(self.kg['G'][i],F.normalize(torch.tensor(self.kg['Eo'][j]),dim=0),atol=1e-6)

    def test_siss_orientation_and_normalization(self):
        G=torch.randn(7,5,dtype=torch.double)
        W=torch.randn(5,5,dtype=torch.double)
        k=4
        a,b,A,hat=siss(G,k,W,'directed')
        for j in range(3):
            v=torch.stack([G[i]@W@G[k+j] for i in range(k)]).softmax(0)
            torch.testing.assert_close(v,a[:,j])
        e=torch.tensor([[G[k+j]@W@G[k+i] if i!=j else -torch.inf for j in range(3)] for i in range(3)])
        torch.testing.assert_close(e.flatten().softmax(0).reshape(3,3),b)
        self.assertEqual(A[:k].abs().sum(),0.)
        D=torch.diag((A.sum(1)+1)**(-.5))
        torch.testing.assert_close(hat,D@(A+torch.eye(7))@D)
        for mode in ('none','uucc','suca','both'):
            aa,bb,_,_=siss(G,k,W,'directed',mode)
            self.assertEqual(bool(aa.any()),mode in ('suca','both'))
            self.assertEqual(bool(bb.any()),mode in ('uucc','both'))

    def test_loss_and_calibration(self):
        x,y=self.x,self.y
        m=KGSIGC(self.kg,means(x,y,16),'mirrored').eval()
        parts=m.objective(x,y)
        f=m.Wk(x)
        P,q,_=m.prototypes()
        logits=F.normalize(f)@F.normalize(P[:16]).T
        c=(logits.exp().sum(1).log()-logits[torch.arange(len(y)),y]).mean()
        a=1-(F.normalize(P[:16])*F.normalize(q)).sum(1).mean()
        xhat,mu,lv=m.vae(f)
        rec=(xhat-f).square().sum()/48
        kl=(lv.exp()+mu**2-1-lv).sum()/(2*48)
        torch.testing.assert_close(parts['total'],c+50*a+rec+kl)
        cal=m.calibration(x,y)
        torch.testing.assert_close(cal['centers'],P[:16],atol=1e-6,rtol=1e-5)
        out=m.infer(x,P,cal)
        torch.testing.assert_close(out['u'][:,0],(f-xhat).square().sum(1))
        torch.testing.assert_close(out['u'][:,1],(f[:,None]-cal['centers']).norm(dim=2).min(1).values)
        torch.testing.assert_close(out['Sood'],out['normalized'].sum(1))
        torch.testing.assert_close(m.infer(x,P,cal,0.)['scores'],out['initial'])
        self.assertTrue(torch.equal(out['pred'],out['scores'].argmax(1)))
        with self.assertRaises(ValueError): m.objective(x,y+1)
        with self.assertRaises(ValueError): means(x,y+1,16)

    def test_aggregate_and_split(self):
        self.assertEqual(metrics(torch.tensor([0,1]),torch.tensor([1,0]),1,2)[0]['H'],0.)
        with self.assertRaises(ValueError): metrics(torch.tensor([0]),torch.tensor([0]),1,2)
        cfg=get_split('UCM',1)
        items={s:[s+'/'+str(j) for j in range(100)] for s in cfg['seen']+cfg['unseen']}
        rows=partition(cfg,items,42)
        self.assertEqual(count_rows(rows),{'train':1440,'seen_test':160,'unseen_test':500})
        self.assertTrue(all(t=='unseen_test' for _,s,t in rows if s in cfg['unseen']))

if __name__=='__main__': unittest.main()
