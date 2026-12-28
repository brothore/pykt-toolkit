"""Replay raw semantic projections, compare same-shape controls and all targets."""
import sys
import numpy as np
import torch
from semantic_channels import ROOT, G6, SEEDS, ARMS, read, save, digest, Project, load, sources
from geo_check import audit_pairs
from semantic_replay import flat
from compare import compare


def check():
    torch.use_deterministic_algorithms(True)
    x,a,ids,_,records,conf=load()
    views=[torch.from_numpy(t) for t in sources()]
    perm=np.arange(len(views[0]))
    valid=np.flatnonzero(views[1].numpy().any(1))
    order=np.random.default_rng(384).permutation(valid)
    perm[order]=np.roll(order,1)
    assert (perm[valid]!=valid).all() and sorted(perm.tolist())==list(range(len(perm)))
    evidence={}
    for k in ARMS:
        h={'whole':views[:1],'roles':views[1:],'both':views}.get(k)
        if k=='shuffle':
            h=[v[perm] for v in views]
        probs=[]
        for seed in SEEDS:
            ck=ROOT/k/f'{seed}.pt'
            z=torch.load(ck,map_location='cpu',weights_only=False)
            assert z['conf']==dict(conf,arm=k,seed=seed) and z['epoch']==12
            assert {int(v['step']) for v in z['optimizer']['state'].values()}=={12*((len(x)+255)//256)}
            model=Project(x.shape[1],len(h))
            model.load_state_dict(z['model'])
            with torch.no_grad():
                p=model.eval()(a,ids[1],h).sigmoid().numpy()
            np.testing.assert_array_equal(p,flat(records,read(ROOT/k/f'{seed}.json')))
            probs.append(p.astype(float))
        np.testing.assert_allclose(np.mean(probs,0),flat(records,read(ROOT/(k+'-raw.json'))),rtol=0,atol=1e-14)
        evidence[k]=dict(epochs=12*len(SEEDS),steps=12*len(SEEDS)*((len(x)+255)//256))
        print(k,'replayed',flush=True)
    save(ROOT/'check.json',evidence)


def compare_runs(name):
    assert list(read(ROOT/'check.json'))==list(ARMS)
    def scores(p):
        z=np.load(p/'bootstrap.npz')
        return {k:z[k] for k in z.files}
    a=scores(G6/name/'report')
    b=scores(ROOT/name/'report')
    np.testing.assert_array_equal(a['base'],b['base'])
    paths={'panel':G6/name/'panel',**{k:ROOT/name/k for k in ARMS}}
    b['panel']=a['panel']
    checks={k:audit_pairs(p) for k,p in paths.items()}
    summary={}
    for k,r in [(k,'panel') for k in ARMS]+[('both','shuffle'),('both','whole'),('both','roles')]:
        v=compare(paths[r]/'validation_window',paths[k]/'validation_window')
        v.pop('students')
        v['auc_ci']=np.quantile(b[k]-b[r],[.025,.975]).tolist()
        summary[k+'_vs_'+r]=v
    save(ROOT/name/'diagnostics.json',dict(metrics=checks,pairs=summary))


if __name__=='__main__':
    check()
    for name in ['dkt','akt']:
        compare_runs(name)
