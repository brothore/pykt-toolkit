"""Semantically standardized prior history over multiple time scales."""
import sys
import pickle
import random
from pathlib import Path
import numpy as np
import torch
from torch import nn
from sklearn.base import clone
from semantic_context import ROOT as CTX
from semantic_oof import D,R,train_parts,windows,save,digest,read
from oof_run import REF,write_prediction,validate,metrics
from option_oof_run import report

ROOT=R/'semantic_g5'
ARMS=dict(joint='解释属性、分配和答案位置',scale='再加入多尺度语义残差',
          smooth='相同特征改用小型网络',avg='树与小型网络平均')


def causal(q,y,s):
    lag=np.arange(len(y))[:,None]-np.arange(len(y))
    past=lag>0
    out=[]
    for d in [2.,8.,32.,1e6]:
        w=past*np.exp(-np.maximum(lag-1,0)/d)
        n=w.sum(1)
        a=w@y
        out.extend([np.log((a+2.1)/(n-a+.9)),(a+7)/(n+10)])
        for j in [3,5]:
            p=np.clip(s[q,j],.02,.98)
            v=w@(p*(1-p))
            z=w@(y-p)
            b=z/(v+1)
            out.extend([b,z/np.sqrt(1+v),np.log(p/(1-p))+b])
    out.append(np.log1p(np.arange(len(y))))
    for label in (0,1):
        out.append(np.arange(len(y))-np.r_[0,np.maximum.accumulate(np.where(y[:-1]==label,np.arange(1,len(y)),0))])
    return np.column_stack(out)


def prep():
    train,folds=train_parts()
    scores={}
    for k in range(5):
        p=D/f'prior{k}.npy'
        assert digest(p)==read(p.with_suffix('.json'))['sha']
        scores[k]=np.load(p)
    for (x,_,m),tag,data in zip(validate(),['train','dev'],[train,windows()[0]]):
        p=CTX/(tag+'.npz')
        assert digest(p)==read(p.with_suffix('.json'))['sha']
        a=np.load(p)
        joint=np.column_stack([x,a['context'],a['position']])
        vals=[]; keys=[]
        for j,(u,t,n) in enumerate(data):
            q,y,mask=t[:,:n].numpy()
            f=causal(q,y,scores[folds[u]])
            if j<100:
                split=n//2
                y1=y.copy(); y1[split:]=1-y1[split:]
                q1=q.copy(); q1[split+1:]=0
                np.testing.assert_allclose(f[:split+1],causal(q1,y1,scores[folds[u]])[:split+1])
            ix=np.flatnonzero(mask[1:])+1
            vals.append(f[ix])
            keys.extend([u,int(q[i]),int(y[i])] for i in ix)
        assert keys==m['records']
        scale=np.column_stack([joint,np.concatenate(vals)])
        assert np.isfinite(scale).all()
        dest=ROOT/(tag+'.npz')
        with dest.with_suffix('.part').open('wb') as f:
            np.savez(f,joint=joint,scale=scale)
        dest.with_suffix('.part').replace(dest)
        save(dest.with_suffix('.json'),dict(sha=digest(dest),source=m['sha'],code=digest(Path(__file__))))
        print(tag,scale.shape)


def net(x,y,a,conf):
    torch.manual_seed(42)
    torch.use_deterministic_algorithms(True)
    mu=x.mean(0)
    sd=np.maximum(x.std(0),1e-5)
    X,A=[torch.tensor(((z-mu)/sd).clip(-5,5),dtype=torch.float32) for z in (x,a)]
    Y=torch.tensor(y,dtype=torch.float32)
    model=nn.Sequential(nn.Linear(x.shape[1],64),nn.SiLU(),nn.Dropout(.25),
                        nn.Linear(64,24),nn.SiLU(),nn.Linear(24,1))
    opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.02)
    start=0
    ck=ROOT/'smooth.pt'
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


def run():
    sets=validate()
    conf=dict(code=digest(Path(__file__)))
    data=[]
    for tag,(_,_,meta) in zip(['train','dev'],sets):
        p=ROOT/(tag+'.npz')
        conf[tag]=digest(p)
        assert read(p.with_suffix('.json'))==dict(sha=conf[tag],source=meta['sha'],code=conf['code'])
        data.append(np.load(p))
    pred={}
    for k in ARMS:
        if k=='avg':
            prob=(pred['scale']+pred['smooth'])/2
            save(ROOT/'mean.json',{j:digest(ROOT/(j+'-raw.json')) for j in ['scale','smooth']})
            sha=digest(ROOT/'mean.json')
        elif k=='smooth':
            prob,sha=net(data[0]['scale'],sets[0][1],data[1]['scale'],conf)
        else:
            ck=ROOT/(k+'.pkl')
            info=ROOT/(k+'-fit.json')
            if info.exists():
                assert read(info)==dict(conf,sha=digest(ck))
                model=pickle.loads(ck.read_bytes())
            else:
                src=D/'structure.pkl'
                assert digest(src)==read(D/'structure-fit.json')['sha']
                model=clone(pickle.loads(src.read_bytes())).fit(data[0][k],sets[0][1])
                tmp=ck.with_suffix('.part')
                tmp.write_bytes(pickle.dumps(model))
                tmp.replace(ck)
                save(info,dict(conf,sha=digest(ck)))
            prob=model.predict_proba(data[1][k])[:,1]
            sha=digest(ck)
        pred[k]=prob
        post={}
        for (u,q,y),p in zip(sets[1][2]['records'],prob):
            post.setdefault(u,[]).append((q,y,float(p)))
        save(ROOT/(k+'-raw.json'),post)
        save(ROOT/(k+'-metrics.json'),metrics(post)[0])
        done=[write_prediction(ROOT,name,k,post,sha,.75) for name in REF]
        if any(done):
            break


if __name__=='__main__':
    if sys.argv[1]=='prep':
        prep()
    elif sys.argv[1]=='fit':
        run()
    else:
        report(ROOT,sys.argv[1],ARMS)
