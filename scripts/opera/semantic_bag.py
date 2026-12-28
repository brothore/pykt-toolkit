"""Fixed-seed panel for the G5 auxiliary network."""
import sys
from pathlib import Path
import numpy as np
import torch
from torch import nn
from semantic_scale import ROOT as G5, R, D, digest, read, save, validate, REF, metrics, write_prediction, report

ROOT=R/'semantic_g6'
ARMS=dict(panel='五次初始化的网络平均',jointbag='树与五个网络的分组均值')


def net(x,y,a,conf,seed):
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    mu=x.mean(0)
    sd=np.maximum(x.std(0),1e-5)
    X,A=[torch.tensor(((z-mu)/sd).clip(-5,5),dtype=torch.float32) for z in (x,a)]
    Y=torch.tensor(y,dtype=torch.float32)
    model=nn.Sequential(nn.Linear(x.shape[1],64),nn.SiLU(),nn.Dropout(.25),
                        nn.Linear(64,24),nn.SiLU(),nn.Linear(24,1))
    opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.02)
    start=0
    ck=ROOT/f"seed{seed}.pt"
    if ck.exists():
        z=torch.load(ck,map_location='cpu',weights_only=False)
        assert z['conf']==conf
        model.load_state_dict(z['model'])
        opt.load_state_dict(z['optimizer'])
        torch.set_rng_state(z['rng'])
        start=z['epoch']
    for i in range(start,12):
        total=0
        for idx in torch.randperm(len(X)).split(256):
            opt.zero_grad()
            loss=nn.functional.binary_cross_entropy_with_logits(model(X[idx]).flatten(),Y[idx])
            loss.backward()
            opt.step()
            total+=loss.item()*len(idx)
        print('BCE',i+1,total/len(X),flush=True)
        tmp=ck.with_suffix('.part')
        torch.save(dict(model=model.state_dict(),optimizer=opt.state_dict(),epoch=i+1,mu=mu,sd=sd,
                        rng=torch.get_rng_state(),conf=conf),tmp)
        tmp.replace(ck)
    with torch.no_grad():
        return model.eval()(A).flatten().sigmoid().numpy().astype(float),digest(ck)


def member(seed):
    assert seed in range(43,47)
    data=[]
    conf=dict(seed=seed,code=digest(Path(__file__)))
    sets=validate()
    for tag,(_,_,meta) in zip(['train','dev'],sets):
        p=G5/(tag+'.npz')
        assert read(p.with_suffix('.json'))==dict(sha=digest(p),source=meta['sha'],code=digest(Path('semantic_scale.py')))
        conf[tag]=digest(p)
        data.append(np.load(p)['scale'])
    prob,sha=net(data[0],sets[0][1],data[1],conf,seed)
    rows={}
    for (u,q,y),p in zip(sets[1][2]['records'],prob):
        rows.setdefault(u,[]).append((q,y,float(p)))
    dest=ROOT/f'seed{seed}.json'
    save(dest,rows)
    save(ROOT/f'proof{seed}.json',dict(conf,sha=sha,post=digest(dest)))


def blend(rows,weights):
    assert len(rows)==len(weights) and np.isclose(sum(weights),1)
    for r in rows[1:]:
        assert r.keys()==rows[0].keys()
        for u in r:
            assert [tuple(t[:2]) for t in rows[0][u]]==[tuple(t[:2]) for t in r[u]]
    return {u:[(s[0][0],s[0][1],sum(w*t[2] for w,t in zip(weights,s)))
               for s in zip(*(r[u] for r in rows))] for u in rows[0]}


def finish():
    paths=[G5/'smooth-raw.json']
    for seed in range(43,47):
        m=read(ROOT/f'proof{seed}.json')
        p=ROOT/f'seed{seed}.json'
        assert m['code']==digest(Path(__file__)) and m['sha']==digest(ROOT/f'seed{seed}.pt') and m['post']==digest(p)
        paths.append(p)
    rows=list(map(read,paths))
    tree=read(G5/'scale-raw.json')
    panel=blend(rows,[.2]*5)
    proof={str(p):digest(p) for p in paths+[G5/'scale-raw.json']}
    save(ROOT/'members.json',proof)
    for name,src in REF.items():
        kt=read(src/'validation_window/predictions.json')
        stats={}
        for j,row in enumerate(rows):
            stats[str(j+42)]=metrics(blend([kt,tree,row],[.25,.375,.375]))[0]
        save(ROOT/f'{name}-panel.json',stats)
    for k,post in [('panel',panel),('jointbag',blend([tree,panel],[.5,.5]))]:
        save(ROOT/(k+'-raw.json'),post)
        save(ROOT/(k+'-metrics.json'),metrics(post)[0])
        for name in REF:
            write_prediction(ROOT,name,k,post,digest(ROOT/'members.json'),.75)


if __name__=='__main__':
    arg=sys.argv[1]
    if arg=='blend':
        finish()
    elif arg in REF:
        report(ROOT,arg,ARMS)
    else:
        for seed in sys.argv[1:]:
            member(int(seed))
