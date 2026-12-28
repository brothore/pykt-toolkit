"""Read-only G2-G6 audit. Use only locally trusted checkpoints."""
import csv
import pickle
from pathlib import Path
import torch
from torch import nn
import numpy as np
from geo_check import audit_pairs
from semantic_oof import D, R, TAGS, save, read, digest
from oof_run import validate,refs,REF
from option_oof_run import ARMS as G3
from semantic_context import ARMS as G4
from semantic_scale import ROOT as G5, ARMS as SCALES
from semantic_bag import ROOT, ARMS as BAGS


def flat(records,src):
    seen={}
    values=[]
    for u,q,y in records:
        i=seen.get(u,0)
        seen[u]=i+1
        a,b,p=src[u][i]
        assert (a,b)==(q,y)
        values.append(p)
    assert seen=={u:len(v) for u,v in src.items()}
    return np.array(values)


def replay():
    (_,labels,_),(_,_,m)=validate()
    records=m['records']
    p=G5/'dev.npz'
    assert read(p.with_suffix('.json'))['sha']==digest(p)
    a=np.load(p)['scale']
    pred=[]
    torch.use_deterministic_algorithms(True)
    print("threads",torch.get_num_threads())
    for seed in range(42,47):
        f=G5/'smooth.pt' if seed==42 else ROOT/f'seed{seed}.pt'
        z=torch.load(f,map_location='cpu',weights_only=False)
        assert z['epoch']==12 and z['conf']['dev']==digest(p)
        assert {int(s['step']) for s in z['optimizer']['state'].values()}=={12*((len(labels)+255)//256)}
        model=nn.Sequential(nn.Linear(a.shape[1],64),nn.SiLU(),nn.Dropout(.25),
                            nn.Linear(64,24),nn.SiLU(),nn.Linear(24,1))
        model.load_state_dict(z['model'])
        with torch.no_grad():
            x=torch.tensor(((a-z['mu'])/z['sd']).clip(-5,5),dtype=torch.float32)
            y=model.eval()(x).flatten().sigmoid().numpy().astype(float)
        expect=G5/'smooth-raw.json' if seed==42 else ROOT/f'seed{seed}.json'
        np.testing.assert_array_equal(y,flat(records,read(expect)))
        pred.append(y)
    f=G5/'scale.pkl'
    assert digest(f)==read(G5/'scale-fit.json')['sha']
    tree=pickle.loads(f.read_bytes())
    assert tree.n_iter_==110
    t=tree.predict_proba(a)[:,1]
    np.testing.assert_array_equal(t,flat(records,read(G5/'scale-raw.json')))
    panel=np.mean(pred,axis=0)
    for name,source in REF.items():
        kt=flat(records,read(source/'validation_window/predictions.json'))
        for k,b in [('panel',panel),('jointbag',(panel+t)/2)]:
            orig=flat(records,read(ROOT/name/k/'validation_window/predictions.json'))
            new=.25*kt+.75*b
            np.testing.assert_allclose(orig,new,atol=1e-14,rtol=0)
            assert all(round(float(v),4)==round(float(w),4) for v,w in zip(orig,new))
            print(name,k,len(orig),'max diff',np.max(abs(orig-new)))
    rows=[]
    for name in REF:
        references=refs(name)
        ref={k:audit_pairs(p)['windowauclate_mean'] for k,p in references.items()}
        for stage,src,tags in [('baseline',None,references),('G2',D,TAGS),
                ('G3',R/'semantic_g3',G3),('G4',R/'semantic_g4',G4),('G5',G5,SCALES),('G6',ROOT,BAGS)]:
            for k in tags:
                path=references[k] if src is None else src/name/k
                info=read(path/'validation_window/all_results.json')
                assert info['config']['seed']==42 and info['config']['fold']==0 and info['config']['model']==name
                assert digest(path/'best.pt')==info['weights']
                stats=audit_pairs(path)
                diff={f'vs_{tag}':stats['windowauclate_mean']-v for tag,v in ref.items()}
                rows.append(dict(stage=stage,model=name,arm=k,**stats,**diff))
    with (ROOT/'replay.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print('checked',len(rows))


if __name__=='__main__':
    replay()
