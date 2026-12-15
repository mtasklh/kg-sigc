"""Run an existing fitted checkpoint on a directory of unlabelled images without adaptation."""
import argparse
from pathlib import Path
import torch
from prepare import BASE,read_json,save_csv
from visual import EXT
from vgg import FrozenVGG
from tuned import graph_input,Net,predict,calibrated

def load_model(path,device):
    protocol=read_json(path.parent.parent/'protocol.json')
    pack=torch.load(path,map_location='cpu',weights_only=True)
    kg=graph_input(protocol['dataset'],protocol['split'])
    net=Net(kg,pack['config'],pack['dim'])
    net.load_state_dict(pack['weights'])
    return net.eval().to(device),pack,protocol

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',type=Path,required=True,help='Keep the original run directory structure')
    p.add_argument('--images',type=Path,required=True)
    p.add_argument('--weights',type=Path)
    p.add_argument('--out',type=Path,default=BASE/'new_predictions.csv')
    p.add_argument('--cache',type=Path,default=BASE/'cache')
    p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--vgg-batch',type=int,default=16)
    a=p.parse_args()
    torch.set_num_threads(3)
    net,pack,info=load_model(a.model,a.device)
    paths=[(x.relative_to(a.images).as_posix(),'','inference') for x in sorted(a.images.rglob('*'))
           if x.is_file() and not x.name.startswith('.') and x.suffix.lower() in EXT]
    if not paths: raise ValueError('No image found')
    src=FrozenVGG(a.images,a.device,a.cache/info['dataset'],a.weights,a.vgg_batch,info['flip'])
    if info['feature_id']!=src.wid:
        print('Check that VGG16 weights and flip options match the original extraction.')
    features=src.read(paths,'inference')
    raw,e=predict(net,pack['state'],features)
    scores,_=calibrated(raw,e,pack['k'],pack['gate'])
    v,ix=scores.topk(3,1)
    c=pack['classes']
    output=[]
    for row,i,s in zip(paths,ix.tolist(),v.tolist()):
        output.append([row[0],c[i[0]],'seen' if i[0]<pack['k'] else 'unseen',s[0],c[i[1]],s[1],c[i[2]],s[2]])
    save_csv(a.out,['file','top1','domain','score1','top2','score2','top3','score3'],output)
    print(a.out)
if __name__=='__main__': main()
