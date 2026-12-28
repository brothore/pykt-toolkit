"""Continue the exact verified G11 trajectory, retaining every 6th epoch."""
import sys
from pathlib import Path
import torch
from torch import nn
import numpy as np
from semantic_capacity import ROOT as G11, G8,SEEDS,validate,digest,read,save,flat
from semantic_order_report import run as report

ROOT=G8.parent/'semantic_g12'
ARMS=dict(epoch24='第24轮',epoch36='第36轮',late='后四个检查点均值')
EPOCHS=[18,24,30,36]


def load():
    torch.use_deterministic_algorithms(True)
    sets=validate()
    data=[]
    for tag in ['train','dev']:
        p=G8/(tag+'.npz')
        assert read(p.with_suffix('.json'))['sha']==digest(p)
        data.append(np.load(p)['state'])
    mu=data[0].mean(0)
    sd=np.maximum(data[0].std(0),1e-5)
    a,b=[torch.tensor(((v-mu)/sd).clip(-5,5),dtype=torch.float32) for v in data]
    return a,b,torch.tensor(sets[0][1],dtype=torch.float32),sets[1][2]['records']


def model(d):
    return nn.Sequential(nn.Linear(d,64),nn.SiLU(),nn.Dropout(.25),nn.Linear(64,24),nn.SiLU(),nn.Linear(24,1))


def train(seeds):
    x,a,y,keys=load()
    for s in seeds:
        p=G11/'wide'/f'{s}-12.pt'
        assert read(G11/'wide.json')[str(p)]==digest(p)
        conf=dict(seed=s,code=digest(Path(__file__)),parent=digest(p))
        ck=ROOT/f'seed{s}.pt'
        z=torch.load(ck if ck.exists() else p,map_location='cpu',weights_only=False)
        if ck.exists():
            assert z['conf']==conf
        else:
            for tag in ['train','dev']:
                assert z['conf'][tag]==digest(G8/(tag+'.npz'))
            assert z['conf']['seed']==s and z['epoch']==12
        m=model(x.shape[1])
        m.load_state_dict(z['model'])
        opt=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.02)
        opt.load_state_dict(z['optimizer'])
        if z['epoch']==12:
            with torch.no_grad():
                np.testing.assert_array_equal(m.eval()(a).flatten().sigmoid().numpy(),
                                              flat(keys,read(G8/'state'/f'{s}.json')))
        torch.set_rng_state(z['rng'])
        for i in range(z['epoch']+1,37):
            m.train()
            total=0
            for ix in torch.randperm(len(x)).split(256):
                opt.zero_grad()
                loss=nn.functional.binary_cross_entropy_with_logits(m(x[ix]).flatten(),y[ix])
                loss.backward()
                opt.step()
                total+=len(ix)*loss.item()
            print(s,i,total/len(x),flush=True)
            tmp=ck.with_suffix('.part')
            torch.save(dict(conf=conf,model=m.state_dict(),optimizer=opt.state_dict(),
                            rng=torch.get_rng_state(),epoch=i),tmp)
            if i in EPOCHS:
                dest=ROOT/f'{s}-{i}.pt'
                dest.unlink(missing_ok=True)
                dest.hardlink_to(tmp)
            tmp.replace(ck)


def check():
    x,a,_,keys=load()
    preds=[]
    for s in SEEDS:
        pieces=[]
        for epoch in EPOCHS:
            p=ROOT/f'{s}-{epoch}.pt'
            z=torch.load(p,map_location='cpu',weights_only=False)
            assert z['conf']['code']==digest(Path(__file__)) and z['epoch']==epoch and z['conf']['seed']==s
            assert {int(v['step']) for v in z['optimizer']['state'].values()}=={epoch*((len(x)+255)//256)}
            m=model(x.shape[1])
            m.load_state_dict(z['model'])
            with torch.no_grad():
                pieces.append(m.eval()(a).flatten().sigmoid().numpy().astype(float))
        preds.append(pieces)
    panel=np.mean(preds,axis=0)
    proof={}
    for k,v in dict(epoch24=panel[1],epoch36=panel[3],late=panel.mean(0)).items():
        rows={}
        for (u,q,y),prob in zip(keys,v):
            rows.setdefault(u,[]).append((q,y,float(prob)))
        dest=ROOT/(k+'-raw.json')
        save(dest,rows)
        proof[k]=digest(dest)
    save(ROOT/'verified.json',proof)
    print('20 snapshots checked')


if __name__=='__main__':
    arg=sys.argv[1]
    if arg=='check':
        check()
    elif arg.isdigit():
        train(list(map(int,sys.argv[1:])))
    else:
        report(arg,ROOT,ARMS,False)
