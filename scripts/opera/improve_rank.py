import torch
from torch import nn
import numpy as np
from improve_aux import G8,validate
from improve import *
from semantic_bag import blend
B=R/'c26'
def pairs(records):
    groups={}
    for i,(u,_,y) in enumerate(records):groups.setdefault(u,[[],[]])[y].append(i)
    return [(a,b) for a,b in groups.values() if a and b]

def fit(a,v,y,groups,rank,seed,path):
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    mu=a.mean(0);sd=np.maximum(a.std(0),1e-5)
    x,z=[torch.tensor(((t-mu)/sd).clip(-5,5),dtype=torch.float32) for t in (a,v)]
    t=torch.tensor(y,dtype=torch.float32)
    net=nn.Sequential(nn.Linear(a.shape[1],64),nn.SiLU(),nn.Dropout(.25),nn.Linear(64,24),nn.SiLU(),nn.Linear(24,1))
    opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.02)
    rng=np.random.default_rng(seed+900)
    g=torch.Generator().manual_seed(seed+900).get_state()
    losses=[]
    for epoch in range(12):
        total=0.
        for ix in torch.randperm(len(x)).split(256):
            opt.zero_grad()
            loss=nn.functional.binary_cross_entropy_with_logits(net(x[ix]).flatten(),t[ix])
            if rank:
                pos=[];neg=[]
                for j in rng.integers(len(groups),size=64):
                    l,r=groups[j];pos.append(r[rng.integers(len(r))]);neg.append(l[rng.integers(len(l))])
                with torch.random.fork_rng(devices=[]):
                    torch.set_rng_state(g)
                    p,n=net(x[pos+neg]).flatten().chunk(2)
                    g=torch.get_rng_state()
                loss=loss+.2*nn.functional.softplus(n-p).mean()
            loss.backward();opt.step();total+=loss.item()*len(ix)
        losses.append(total/len(x))
    torch.save(dict(model=net.state_dict(),optimizer=opt.state_dict(),loss=losses,mu=mu,sd=sd,seed=seed,epoch=12,rank=rank),path)
    with torch.no_grad():return net.eval()(z).flatten().sigmoid().numpy()

def main():
    data=validate()
    proof=read(OUT/'aux-proof.json')
    assert proof['hashes']['features.npz']==digest(OUT/'features.npz')
    feat=np.load(OUT/'features.npz')
    xs=[]
    for tag in ('train','dev'):
        f=G8/(tag+'.npz')
        assert read(f.with_suffix('.json'))['sha']==digest(f)
        xs.append(np.load(f)['state'])
    groups=pairs(data[0][2]['records'])
    print('training two-class',len(groups),flush=True)
    for name,col in [('base',None),('signal',slice(0,6)),('sham',slice(6,12))]:
        a,v=[x if col is None else np.column_stack((x,feat[s][:,col])) for x,s in zip(xs,('train','dev'))]
        for rank in [False,True]:
            tag=name+('_rank' if rank else '')
            d=B/tag;d.mkdir(parents=True,exist_ok=True)
            parts=[]
            for seed in range(42,47):
                path=d/f'{seed}.pt'
                pred=fit(a,v,data[0][1],groups,rank,seed,path)
                rows={}
                for (u,q,y),p in zip(data[1][2]['records'],pred):rows.setdefault(u,[]).append([q,y,float(p)])
                save(d/f'{seed}.json',rows)
                print(tag,seed,digest(path),flush=True)
                if tag=='base':
                    assert rows==read(G8/'state/42.json')
                    parts=[read(G8/'state'/f'{i}.json') for i in range(42,47)]
                    break
                parts.append(rows)
            save(d/'panel.json',blend(parts,[.2]*5))
    save(B/'proof.json',dict(code=digest(Path(__file__)),features=digest(OUT/'features.npz'),files={str(f.relative_to(B)):digest(f) for f in B.glob('*/*') if f.is_file()}))
if __name__=='__main__':main()
