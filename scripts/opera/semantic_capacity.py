"""Trajectory averaging and low-capacity controls for G8 semantic features."""
import sys
from pathlib import Path
import numpy as np
import torch
from torch import nn
from semantic_discrimination import ROOT as G8,SEEDS,validate,read,digest,save,blend
from semantic_replay import flat

ROOT=G8.parent/'semantic_g11'
ARMS=dict(early='原网络五个轮次均值',small='小网络最后一轮',stable='小网络五个轮次均值',mixed='两种网络的轮次均值')
EPOCHS=[4,6,8,10,12]


def run(tag):
    torch.use_deterministic_algorithms(True)
    sets=validate()
    cfg=dict(code=digest(Path(__file__)),tag=tag)
    mats=[]
    for s in ['train','dev']:
        p=G8/(s+'.npz')
        cfg[s]=digest(p)
        assert cfg[s]==read(p.with_suffix('.json'))['sha']
        mats.append(np.load(p)['state'])
    mu=mats[0].mean(0)
    sd=np.maximum(1e-5,mats[0].std(0))
    x,a=[torch.tensor(((v-mu)/sd).clip(-5,5),dtype=torch.float32) for v in mats]
    y=torch.tensor(sets[0][1],dtype=torch.float32)
    keys=sets[1][2]['records']
    d=ROOT/tag
    d.mkdir(exist_ok=True)
    h,j=(64,24) if tag=='wide' else (24,8)
    for seed in SEEDS:
        torch.manual_seed(seed)
        conf=dict(cfg,seed=seed)
        m=nn.Sequential(nn.Linear(x.shape[1],h),nn.SiLU(),nn.Dropout(.25),
                        nn.Linear(h,j),nn.SiLU(),nn.Linear(j,1))
        opt=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.02)
        ck=d/f'seed{seed}.pt'
        start=0
        if ck.exists():
            z=torch.load(ck,weights_only=False,map_location='cpu')
            assert z['conf']==conf
            start=z['epoch']
            m.load_state_dict(z['model'])
            opt.load_state_dict(z['optimizer'])
            torch.set_rng_state(z['rng'])
        for i in range(start,12):
            total=0
            m.train()
            for ix in torch.randperm(len(x)).split(256):
                opt.zero_grad()
                loss=nn.functional.binary_cross_entropy_with_logits(m(x[ix]).flatten(),y[ix])
                loss.backward()
                opt.step()
                total+=len(ix)*loss.item()
            print(tag,seed,i+1,total/len(x),flush=True)
            if i+1 in EPOCHS:
                with torch.no_grad():
                    prob=m.eval()(a).flatten().sigmoid().numpy().astype(float)
                if tag=='wide' and i+1==12:
                    np.testing.assert_array_equal(prob,flat(keys,read(G8/'state'/f'{seed}.json')))
                p=d/f'{seed}-{i+1}.npy'
                with p.with_suffix('.part').open('wb') as f:
                    np.save(f,prob)
                p.with_suffix('.part').replace(p)
            tmp=ck.with_suffix('.part')
            torch.save(dict(epoch=i+1,model=m.state_dict(),optimizer=opt.state_dict(),
                            rng=torch.get_rng_state(),conf=conf),tmp)
            tmp.replace(ck)
            if i+1 in EPOCHS:
                dest=d/f'{seed}-{i+1}.pt'
                if not dest.exists():
                    dest.hardlink_to(ck)
    proof={str(p):digest(p) for p in d.glob('*.*') if p.suffix in ('.pt','.npy')}
    assert len(proof)==55
    save(ROOT/(tag+'.json'),proof)


def collect():
    records=validate()[1][2]['records']
    panels={}
    for tag in ('wide','narrow'):
        d=ROOT/tag
        for p,h in read(ROOT/(tag+'.json')).items():
            assert digest(Path(p))==h
        panels[tag]=np.array([[np.load(d/f'{s}-{i}.npy') for i in EPOCHS] for s in SEEDS])
    w=panels['wide'].mean((0,1))
    n=panels['narrow'].mean((0,1))
    for k,p in dict(early=w,small=panels['narrow'][:,-1].mean(0),stable=n,mixed=(w+n)*.5).items():
        rows={}
        for (u,q,y),v in zip(records,p):
            rows.setdefault(u,[]).append((q,y,float(v)))
        save(ROOT/(k+'-raw.json'),rows)


if __name__=='__main__':
    if sys.argv[1]=='collect':
        collect()
    else:
        run(sys.argv[1])
