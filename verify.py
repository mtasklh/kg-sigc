"""Recompute selection and final macro metrics. No dependencies on pretrained weights."""
import argparse
import csv
from pathlib import Path
import numpy as np
from prepare import BASE,read_json,sha,save_csv

def rows(file):
    with file.open(encoding='utf-8-sig',newline='') as r:
        return list(csv.DictReader(r))

def check(folder):
    cfg=read_json(folder/'classes.json')
    labels=cfg['seen']+cfg['unseen']
    k=len(cfg['seen'])
    all_rows=rows(folder/'manifest.csv')
    tr=[r for r in all_rows if r['subset']=='train']
    te=[r for r in all_rows if r['subset']!='train']
    assert len({r['id'] for r in all_rows})==len(all_rows)
    assert {r['class'] for r in tr}==set(labels[:k])
    assert all((r['class'] in labels[k:])==(r['subset']=='unseen_test') for r in all_rows)
    scores=rows(folder/'validation'/'leaderboard.csv')
    selected=read_json(folder/'validation'/'selected.json')
    assert selected['config']['name']==scores[0]['config']
    assert float(scores[0]['rank'])==max(float(r['rank']) for r in scores)
    for key,val in selected['gate'].items(): assert abs(val-float(scores[0][key]))<1e-9
    val=rows(folder/'validation'/'input.csv')
    assert [r['training_id'] for r in val]==[r['id'] for r in tr]
    for f in read_json(folder/'validation'/'folds.json'):
        a,b=set(f['fit_positions']),set(f['validation_positions'])
        assert not (a&b) and a|b==set(range(len(tr)))
        targets={labels[i] for i in f['held_out']}
        assert not targets&{tr[i]['class'] for i in a}
        assert targets<={tr[i]['class'] for i in b}
    out=[]
    for path in sorted(folder.glob('seed_*/result.json')):
        report=read_json(path)
        assert report['manifest_sha256']==sha(folder/'manifest.csv')
        assert report['selected']==selected
        assert report['trained_W_change']>0
        with np.load(path.parent/'scores.npz',allow_pickle=False) as d:
            assert d['classes'].tolist()==labels
            assert d['ids'].tolist()==[r['id'] for r in te]
            y=d['truth']
            assert [labels[j] for j in y]==[r['class'] for r in te]
            g=selected['gate']
            e=d['evidence']
            penalty=g['bias']+g['gamma']*(g['geo']*e[:,0]+(1-g['geo'])*e[:,1])
            z=d['raw'].copy()
            z[:,:k]-=penalty[:,None]
            np.testing.assert_allclose(z,d['scores'],atol=1e-6)
            pred=z.argmax(1)
            np.testing.assert_array_equal(pred,d['pred'])
            counts=np.bincount(y,minlength=len(labels))
            recall=np.bincount(y[y==pred],minlength=len(labels))/counts
            s,u=100*recall[:k].mean(),100*recall[k:].mean()
            h=2*s*u/(s+u) if s+u else 0.
            np.testing.assert_allclose([s,u,h],[report['test'][j] for j in 'SUH'],atol=1e-7)
            out.append([cfg['dataset'],cfg['split'],report['seed'],s,u,h])
    return out

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',nargs='?',type=Path,default=BASE/'example')
    base=p.parse_args().folder
    allrows=[]
    for f in sorted(base.glob('*/split_*/classes.json')):
        allrows.extend(check(f.parent))
    if not allrows: raise FileNotFoundError('No completed runs')
    save_csv(base/'verified.csv',['dataset','split','seed','S','U','H'],allrows)
    print('PASS:',len(allrows),'test runs. See',base/'verified.csv')
if __name__=='__main__': main()
