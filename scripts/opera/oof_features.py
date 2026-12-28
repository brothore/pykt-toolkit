"""Causal features; all row reductions are explicitly lower triangular."""
import sys
import numpy as np
from semantic_oof import D, bank, train_parts, windows, digest, identity, read, save, I
from pathlib import Path


def metadata():
    items=read(I/'items.json')
    a=[]
    kc=[]
    for i,row in enumerate(items):
        assert row['id']==i
        s=row['stem']
        opts=row['options']
        lens=list(map(len,opts.values()))
        a.append([len(s),sum(x.isdigit() for x in s),len(lens),max(lens),min(lens),
                  len(row['kcs']),len(opts.get(row['answer'],'')),len(set(s))])
        kc.append(set(row['kcs']))
    return np.array(a),kc


def features(q,y,prior,tables,meta):
    n=len(q)
    ix=np.arange(n)
    lag=ix[:,None]-ix
    past=lag>0
    prev=lag==1
    recent=0.88**np.maximum(0,lag)*past
    def avg(w,a):
        return w@a/np.maximum(w.sum(1),1e-12)
    def last(w):
        return (w*prev).sum(1)
    def peak(w):
        return np.where(past,w,-2).max(1)
    def residual(a):
        e=y-a
        return [a,prev@a,avg(past,e),avg(recent,e),avg(recent,a),prev@e]
    freq,rate=prior[q,:2].T
    match=(q[:,None]==q)&past
    cols=[ix,prev@y,avg(past,y),avg(recent,y),avg((lag<=4)&past,y),freq,
          prev@freq,match.sum(1),avg(match,y),*residual(rate)]
    cuts=[len(cols)]
    for j,t in enumerate(tables):
        sem,total=prior[q,2+2*j:4+2*j].T
        x=t[q]
        sim=x@x.T
        w=np.exp(5*sim)*past
        cols.extend([*residual(sem),*residual(total),last(sim),peak(sim),
                     avg(past,sim.diagonal()),(sim*past).sum(1)/np.maximum(1,ix),
                     avg(w,y-total),avg(w*recent,y-total),avg(w,y),sem-total])
        cuts.append(len(cols))
    a,kc=meta
    share=np.array([[bool(kc[i]&kc[j]) for j in q] for i in q])&past
    cols.extend([*a[q].T,last(share),share.sum(1),avg(share,y),avg(share*recent,y)])
    cuts.append(len(cols))
    return np.stack(cols,1),cuts


def generate(dev):
    tag='dev' if dev else 'train'
    dest=D/(tag+'.npz')
    manifest=D/(tag+'.json')
    code=digest(Path(__file__))
    inputs=identity()
    if manifest.exists():
        info=read(manifest)
        assert info['inputs']==inputs and info['code']==code and info['sha']==digest(dest)
        return
    train,folds=train_parts()
    data=windows()[0] if dev else train
    tables=bank()
    meta=metadata()
    priors={}
    for fold in range(5):
        p=D/f'prior{fold}.npy'
        m=read(p.with_suffix('.json'))
        assert m['inputs']==inputs and m['excluded']==fold and m['sha']==digest(p)
        priors[fold]=np.load(p)
    X=[]; records=[]
    for k,(u,t,n) in enumerate(data):
        q,y,mask=t[:,:n].numpy()
        assert (folds[u]==0)==dev
        args=priors[folds[u]],tables,meta
        x,cuts=features(q,y,*args)
        if k<100:
            j=n//2
            changed=y.copy()
            changed[j:]=1-y[j:]
            altq=q.copy()
            altq[j+1:]=0
            np.testing.assert_allclose(features(altq,changed,*args)[0][:j+1],x[:j+1],atol=1e-6)
        idx=np.flatnonzero(mask[1:])+1
        X.append(x[idx])
        records.extend((u,int(q[i]),int(y[i])) for i in idx)
    a=np.concatenate(X)
    assert np.isfinite(a).all() and len(records)==len(a)==(5063 if dev else 22526)
    with dest.with_suffix('.part').open('wb') as f:
        np.savez(f,x=a,y=np.array([r[2] for r in records]))
    dest.with_suffix('.part').replace(dest)
    save(manifest,dict(code=code,inputs=inputs,sha=digest(dest),cuts=cuts,records=records))
    print(tag,a.shape,cuts)


if __name__=='__main__':
    generate(sys.argv[1]=='dev')
