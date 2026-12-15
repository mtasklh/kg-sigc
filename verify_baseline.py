"""Recompute predictions from saved scores, recompute S/U/H, and verify training/test disjointness."""
import argparse
import csv
from pathlib import Path
import numpy as np
from prepare import BASE, read_json, save_csv, sha, get_split

def verify(path):
    r=read_json(path)
    d=path.parent
    split=r['classes']
    ds,index=split['dataset'],split['split']
    assert split==get_split(ds,index)
    k=len(split['seen'])
    n=k+len(split['unseen'])
    assert sha(d/'manifest.csv')==r['manifest_sha256']
    assert sha(BASE/'outputs'/ds/f'split_{index}.npz')==r['semantic_sha256']
    with (d/'manifest.csv').open(encoding='utf-8-sig') as f:
        rows=list(csv.DictReader(f))
    assert len({x['id'] for x in rows})==len(rows)
    assert all((x['class'] in split['unseen'])==(x['subset']=='unseen_test') for x in rows)
    test=[row for row in rows if row['subset']!='train']
    with np.load(d/'scores.npz') as data:
        cl=data['classes'].tolist()
        assert cl==split['seen']+split['unseen']
        assert data['ids'].tolist()==[x['id'] for x in test]
        y=np.array([cl.index(x['class']) for x in test])
        np.testing.assert_array_equal(y,data['truth'])
        base=data['initial'].copy()
        base[:,:k]-=r['gamma']*data['Sood'][:,None]
        np.testing.assert_allclose(base,data['scores'],atol=1e-6)
        pred=base.argmax(1)
        np.testing.assert_array_equal(pred,data['pred'])
    recall=np.array([np.mean(pred[y==j]==j) for j in range(n)])
    s,u=100*recall[:k].mean(),100*recall[k:].mean()
    h=2*s*u/(s+u) if (s+u)>0 else 0
    np.testing.assert_allclose([s,u,h],[r['metrics_percent'][name] for name in 'SUH'],atol=1e-7)
    with np.load(d/'learned.npz') as a:
        change=np.linalg.norm(a['W']-np.eye(300))
        if r['graph']=='directed':
            assert change==0 and not r['W_gradient_detected']
    return [ds,index,'Fig. 6' if index==1 else 'generated',r['graph'],r['seed'],
            r['epochs'],s,u,h,change,'verified; diagnostic only']

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path,nargs='?',default=BASE/'baseline_results')
    args=p.parse_args()
    result=[verify(path) for path in sorted(args.root.rglob('result.json'))]
    if not result: raise ValueError('No result.json files found')
    save_csv(args.root/'verified.csv',['dataset','split','source','graph','seed','epochs',
              'S_percent','U_percent','H_percent','norm_W_minus_I','status'],result)
    for row in result: print(row)
if __name__=='__main__': main()
