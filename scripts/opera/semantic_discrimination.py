"""Cross-fitted variation of semantic item difficulty with prior performance."""
import sys
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit,logit
from semantic_oof import D,R,digest,save,read,train_parts,windows,bank
from semantic_bag import G5,ROOT as G6,validate,REF,write_prediction,metrics,blend,report
from compare import compare

ROOT=R/'semantic_g8'
ARMS=dict(state='补充共同历史状态',direct='Qwen 条件难度',explain='Flash 条件难度',joint='两种条件难度')
SEEDS=range(42,47)


def status(q,y,p):
    b=0.
    a=0.
    out=[]
    for i,r in zip(q,y):
        out.append(b/(1+a))
        b=.91*b+r-p[i]
        a=.91*a+p[i]*(1-p[i])
    return np.array(out)


def fit(data,folds,k,x,s):
    users={u:i for i,u in enumerate(sorted({u for u,_,_ in data if folds[u]!=k}))}
    rows=[]
    for u,t,n in data:
        if u not in users:
            continue
        assert folds[u] not in (k,0)
        q,y,m=t[:,:n].numpy()
        z=status(q,y,s[:,3])
        rows.extend((users[u],q[j],y[j],z[j]) for j in range(1,n) if m[j])
    uid,q,y,z=np.array(rows).T
    uid=uid.astype(int); q=q.astype(int)
    counts=np.bincount(q,minlength=len(x))
    assert np.allclose(np.log1p(counts),s[:,0])
    x=x.astype(float)
    n,d=x.shape
    def objective(w):
        intercept=w[:2]
        coef=w[2:2+d*2].reshape(d,2)
        student=w[2+d*2:]
        item=x@coef+intercept
        v=item[q,0]+z*item[q,1]+student[uid]
        err=expit(v)-y
        g=np.stack([np.bincount(q,weights=e,minlength=n) for e in (err,err*z)],1)
        cost=np.sum(np.logaddexp(0,v)-y*v)+.5*(4*np.sum(coef**2)+2*student@student)
        grad=np.r_[g.sum(0),(x.T@g+4*coef).ravel(),np.bincount(uid,weights=err,minlength=len(users))+2*student]
        return cost,grad
    result=minimize(objective,np.zeros(2+2*d+len(users)),method='L-BFGS-B',jac=True,
                    options=dict(maxiter=500,ftol=1e-8))
    if not result.success:
        raise RuntimeError(result.message)
    return x@result.x[2:2+2*d].reshape(d,2)+result.x[:2]


def design(q,y,p,params):
    z=status(q,y,p[:,3])
    out={'state':np.stack([z,expit(z+logit(p[q,3])),expit(z+logit(p[q,5]))],1)}
    for name,mat in zip(['direct','explain'],params):
        b,h=mat[q].T
        out[name]=np.column_stack([b,h,z*h,expit(b+z*h),expit(b+h)-expit(b-h)])
    return out


def prepare():
    train,folds=train_parts()
    data=validate()
    tables=bank()
    conf=dict(code=digest(Path(__file__)),train=data[0][2]['sha'],dev=data[1][2]['sha'])
    params={};scores={}
    for k in range(5):
        p=D/f'prior{k}.npy'
        assert read(p.with_suffix('.json'))['sha']==digest(p)
        scores[k]=np.load(p)
        dest=ROOT/f'prior{k}.npy'
        meta=dest.with_suffix('.json')
        if meta.exists():
            assert read(meta)==dict(conf,source=digest(p),sha=digest(dest))
        else:
            a=np.stack([fit(train,folds,k,t,scores[k]) for t in tables])
            with dest.with_suffix('.part').open('wb') as f:
                np.save(f,a)
            dest.with_suffix('.part').replace(dest)
            save(meta,dict(conf,source=digest(p),sha=digest(dest)))
        params[k]=np.load(dest)
        print('prior',k,flush=True)
    for tag,samples,(_,_,m) in zip(['train','dev'],[train,windows()[0]],data):
        p=G5/(tag+'.npz')
        assert read(p.with_suffix('.json'))['sha']==digest(p)
        base=np.load(p)['scale']
        rows=[];keys=[]
        for j,(u,t,n) in enumerate(samples):
            q,y,mask=t[:,:n].numpy()
            args=scores[folds[u]],params[folds[u]]
            v=design(q,y,*args)
            if j<100:
                cut=n//2
                a=y.copy(); a[cut:]=1-a[cut:]
                for key,w in design(q,a,*args).items():
                    np.testing.assert_array_equal(w[:cut+1],v[key][:cut+1])
            ix=np.flatnonzero(mask[1:])+1
            rows.append({key:z[ix] for key,z in v.items()})
            keys.extend([u,int(q[i]),int(y[i])] for i in ix)
        assert keys==m['records']
        a={key:np.concatenate([r[key] for r in rows]) for key in rows[0]}
        h=np.column_stack([base,a['state']])
        features=dict(state=h,direct=np.column_stack([h,a['direct']]),explain=np.column_stack([h,a['explain']]),
                      joint=np.column_stack([h,a['direct'],a['explain']]))
        assert all(np.isfinite(v).all() for v in features.values())
        dest=ROOT/(tag+'.npz')
        with dest.with_suffix('.part').open('wb') as f:
            np.savez(f,**features)
        dest.with_suffix('.part').replace(dest)
        save(dest.with_suffix('.json'),dict(conf,sha=digest(dest),source=digest(p)))


def run(tags):
    data=validate()
    conf=dict(code=digest(Path(__file__)),train=data[0][2]['sha'],dev=data[1][2]['sha'])
    sets=[]
    for tag in ['train','dev']:
        p=ROOT/(tag+'.npz')
        assert read(p.with_suffix('.json'))==dict(conf,sha=digest(p),source=digest(G5/p.name))
        sets.append(np.load(p))
    for k in tags:
        path=ROOT/k
        path.mkdir(exist_ok=True)
        proof=[]
        posts=[]
        for seed in SEEDS:
            config=dict(conf,arm=k,seed=seed,net=digest(Path('semantic_bag.py')))
            prob,sha=net(sets[0][k],data[0][1],sets[1][k],config,seed,path)
            rows={}
            for (u,i,y),p in zip(data[1][2]['records'],prob):
                rows.setdefault(u,[]).append((i,y,float(p)))
            save(path/f'{seed}.json',rows)
            posts.append(rows)
            proof.append(dict(config,sha=sha))
        post=blend(posts,[.2]*5)
        save(ROOT/(k+'-proof.json'),proof)
        save(ROOT/(k+'-raw.json'),post)
        save(ROOT/(k+'-metrics.json'),metrics(post)[0])
        stop=[]
        for name in REF:
            stop.append(write_prediction(ROOT,name,k,post,digest(ROOT/(k+'-proof.json')),.75))
            dest=ROOT/name/k/'validation_window'
            save(dest/'vs-panel.json',compare(G6/name/'panel/validation_window',dest))
        if any(stop):
            break

import torch
from torch import nn
def net(x,y,a,conf,seed,path):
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
    ck=path/f"seed{seed}.pt"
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



if __name__=='__main__':
    if sys.argv[1]=='prep':
        prepare()
    elif sys.argv[1] in REF:
        report(ROOT,sys.argv[1],ARMS)
    else:
        run(sys.argv[1:])
