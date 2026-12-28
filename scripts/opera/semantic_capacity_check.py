"""Independent CPU replay of trajectory checkpoints and curriculum models."""
import sys
import numpy as np
import torch
from torch import nn
from semantic_capacity import ROOT,ARMS,EPOCHS,SEEDS,G8,read,save,digest,validate,collect,flat
from semantic_order import ROOT as G10, ARMS as ORDER
from semantic_order_report import run


def verify():
    torch.use_deterministic_algorithms(True)
    collect()
    data=validate()
    keys=data[1][2]['records']
    results={}
    for folder,tags in [(G10,ORDER),(ROOT,['wide','narrow'])]:
        d={}
        for k in tags:
            feature=k if folder==G10 else 'state'
            src=G10 if folder==G10 else G8
            x,a=[np.load(src/(s+'.npz'))[feature] for s in ['train','dev']]
            a=torch.tensor(((a-x.mean(0))/np.maximum(x.std(0),1e-5)).clip(-5,5),dtype=torch.float32)
            h,j=(24,8) if k=='narrow' else (64,24)
            model=nn.Sequential(nn.Linear(a.shape[1],h),nn.SiLU(),nn.Dropout(.25),
                                nn.Linear(h,j),nn.SiLU(),nn.Linear(j,1)).eval()
            pieces=[]
            for seed in SEEDS:
                for epoch in ([12] if folder==G10 else EPOCHS):
                    p=folder/k/(f'seed{seed}.pt' if folder==G10 else f'{seed}-{epoch}.pt')
                    z=torch.load(p,map_location='cpu',weights_only=False)
                    assert z['epoch']==epoch and z['conf']['seed']==seed
                    assert {int(s['step']) for s in z['optimizer']['state'].values()}=={epoch*((len(x)+255)//256)}
                    model.load_state_dict(z['model'])
                    with torch.no_grad():
                        v=model(a).flatten().sigmoid().numpy().astype(float)
                    if folder==G10:
                        expected=flat(keys,read(folder/k/f'{seed}.json'))
                    else:
                        expected=np.load(folder/k/f'{seed}-{epoch}.npy')
                    np.testing.assert_array_equal(v,expected)
                    pieces.append(v)
            d[k]=np.array(pieces)
            print(k,len(pieces),'checkpoints verified',flush=True)
        if folder==G10:
            for k,a in d.items():
                np.testing.assert_allclose(a.mean(0),flat(keys,read(folder/(k+'-raw.json'))),atol=1e-14,rtol=0)
        else:
            w=d['wide'].mean(0); n=d['narrow'].mean(0)
            for k,v in dict(early=w,small=d['narrow'][4::5].mean(0),stable=n,mixed=(w+n)/2).items():
                p=folder/(k+'-raw.json')
                np.testing.assert_allclose(v,flat(keys,read(p)),atol=1e-14,rtol=0)
                results[k]=digest(p)
    save(ROOT/'verified.json',results)


if __name__=='__main__':
    if sys.argv[1]=='check':
        verify()
    else:
        run(sys.argv[1],ROOT,ARMS,False)
