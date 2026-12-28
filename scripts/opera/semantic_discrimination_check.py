"""Independent verification of G8 probability and all four acceptance metrics."""
import numpy as np
import torch
from torch import nn
from semantic_discrimination import ROOT,G6,ARMS,SEEDS,validate,read,save,digest
from semantic_replay import flat,REF
from geo_check import audit_pairs
from compare import compare


def audit():
    torch.use_deterministic_algorithms(True)
    (_,train_y,_),(_,_,m)=validate()
    records=m['records']
    result={}
    for k in ARMS:
        probabilities=[]
        mat=np.load(ROOT/'dev.npz')[k]
        for seed,item in zip(SEEDS,read(ROOT/(k+'-proof.json'))):
            path=ROOT/k/f'seed{seed}.pt'
            assert item['sha']==digest(path)
            z=torch.load(path,map_location='cpu',weights_only=False)
            assert z['epoch']==12 and z['conf']['seed']==seed and z['conf']['arm']==k
            assert {int(s['step']) for s in z['optimizer']['state'].values()}=={12*((len(train_y)+255)//256)}
            model=nn.Sequential(nn.Linear(mat.shape[1],64),nn.SiLU(),nn.Dropout(.25),
                                nn.Linear(64,24),nn.SiLU(),nn.Linear(24,1))
            model.load_state_dict(z['model'])
            with torch.no_grad():
                x=torch.tensor(((mat-z['mu'])/z['sd']).clip(-5,5),dtype=torch.float32)
                prob=model.eval()(x).flatten().sigmoid().numpy().astype(float)
            np.testing.assert_array_equal(prob,flat(records,read(ROOT/k/f'{seed}.json')))
            probabilities.append(prob)
        assert len(probabilities)==5
        for name,source in REF.items():
            p=ROOT/name/k
            kt=flat(records,read(source/'validation_window/predictions.json'))
            new=.25*kt+.75*np.mean(probabilities,axis=0)
            expected=flat(records,read(p/'validation_window/predictions.json'))
            assert all(round(float(a),4)==round(float(b),4) for a,b in zip(new,expected))
            result[name+'_'+k]=audit_pairs(p)
    save(ROOT/'check.json',result)
    for name in REF:
        a=np.load(G6/name/'report/bootstrap.npz')
        b=np.load(ROOT/name/'report/bootstrap.npz')
        np.testing.assert_array_equal(a['base'],b['base'])
        pairs={}
        for k,ref in [(k,'panel') for k in ARMS]+[(k,'state') for k in ARMS if k!='state']:
            src=G6 if ref=='panel' else ROOT
            v=compare(src/name/ref/'validation_window',ROOT/name/k/'validation_window')
            v.pop('students')
            v['ci']=np.quantile(b[k]-(a[ref] if ref=='panel' else b[ref]),[.025,.975]).tolist()
            pairs[k+'_vs_'+ref]=v
        save(ROOT/name/'diagnostics.json',pairs)
    print('20 networks, eight combinations checked')


if __name__=='__main__':
    audit()
