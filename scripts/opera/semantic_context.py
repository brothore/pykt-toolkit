"""G4: control answer position and learn curriculum context from other students."""
from pathlib import Path
import pickle
import sys
import numpy as np
from scipy.linalg import solve
from sklearn.base import clone
from semantic_oof import R,D,I,read,save,bank,train_parts,windows,digest
from option_oof_run import ROOT as PRE,report
from oof_run import validate,REF,write_prediction,metrics
from compare import compare
ROOT=R/'semantic_g4'
ARMS=dict(position='仅新增答案位置',geometry='仅新增选项几何',
          context='解释属性与语义分配特征',transfer='再加选项几何与同知识点历史')


def prefix(q,y,score):
    t=np.arange(len(q))
    def past(v):
        return np.r_[0.,np.cumsum(v[:-1])]
    return np.column_stack([np.log1p(t),past(y)/np.maximum(1,t),np.r_[0.,y[:-1]],
                            past(y-score[q])/np.maximum(1,t)])


def profile(data,folds,x,k,s):
    sums=np.zeros((len(x),4))
    counts=np.zeros(len(x))
    for u,t,n in data:
        if folds[u]==k:
            continue
        assert folds[u]!=0
        q,y,m=t[:,:n].numpy()
        ix=np.flatnonzero(m[1:])+1
        np.add.at(sums,q[ix],prefix(q,y,s[:,3])[ix])
        np.add.at(counts,q[ix],1)
    assert np.allclose(np.log1p(counts),s[:,0])
    b=sums.sum(0)/counts.sum()
    x=x.astype(float)
    w=solve((x.T*counts)@x+12*np.eye(x.shape[1]),x.T@(sums-counts[:,None]*b),assume_a='pos')
    hat=b+x@w
    return np.column_stack([hat,(sums+6*hat)/(counts[:,None]+6)])


def features(q,y,prof,s,kcs):
    base=prof[q]
    lag=np.arange(len(q))[:,None]-np.arange(len(q))
    prior=lag>0
    delta=base[:,:4]-prefix(q,y,s[:,3])
    context=np.column_stack([base,delta,(lag==1)@base[:,:4]])
    same=np.array([[bool(kcs[a]&kcs[b]) for b in q] for a in q])&prior
    last=same&(same[:,::-1].cumsum(1)[:,::-1]==1)
    w=same*np.exp(-np.maximum(lag,0)/6)
    w/=np.maximum(1e-6,w.sum(1))[:,None]
    e=y-s[q,3]
    info=np.column_stack([(last*lag).sum(1),last@y,last@e,w@e,w@y,
                          (prior&~same)@e/np.maximum(1,(prior&~same).sum(1))])
    return context,info


def prep():
    sets=validate()
    train,folds=train_parts()
    x=bank()[0]
    kcs=[set(r['kcs']) for r in read(I/'items.json')]
    scores={}
    prof={}
    for k in range(5):
        p=D/f'prior{k}.npy'
        assert read(p.with_suffix('.json'))['sha']==digest(p)
        scores[k]=np.load(p)
        prof[k]=profile(train,folds,x,k,scores[k])
    for k in ['raw','explain']:
        assert digest(PRE/(k+'.npz'))==read(PRE/(k+'.json'))['sha']
    for tag,data,(_,_,meta) in zip(['train','dev'],[train,windows()[0]],sets):
        merged=[]; histories=[]; records=[]
        for j,(u,t,n) in enumerate(data):
            q,y,m=t[:,:n].numpy()
            args=prof[folds[u]],scores[folds[u]],kcs
            c,h=features(q,y,*args)
            if j<100:
                z=n//2
                q1=q.copy(); y1=y.copy()
                q1[z+1:]=0; y1[z:]=1-y1[z:]
                for a,b in zip((c,h),features(q1,y1,*args)):
                    np.testing.assert_allclose(a[:z+1],b[:z+1],atol=1e-7)
            ix=np.flatnonzero(m[1:])+1
            records.extend([u,int(q[i]),int(y[i])] for i in ix)
            merged.append(c[ix]); histories.append(h[ix])
        assert records==meta['records']
        raw=np.load(PRE/'raw.npz')[tag]
        exp=np.load(PRE/'explain.npz')[tag]
        context=np.column_stack([exp,np.concatenate(merged)])
        extra=dict(position=raw[:,-2:],geometry=raw[:,:7],context=context,
                   transfer=np.column_stack([context,raw[:,:7],np.concatenate(histories)]))
        assert all(np.isfinite(v).all() for v in extra.values())
        dest=ROOT/(tag+'.npz')
        tmp=dest.with_suffix('.part')
        with tmp.open('wb') as f:
            np.savez(f,**extra)
        tmp.replace(dest)
        save(dest.with_suffix('.json'),dict(sha=digest(dest),source=meta['sha'],code=digest(Path(__file__))))
        print(tag,{k:v.shape for k,v in extra.items()})


def run():
    sets=validate()
    prior=D/'structure.pkl'
    assert digest(prior)==read(D/'structure-fit.json')['sha']
    for k in ARMS:
        xs=[]
        for tag,(x,y,meta) in zip(['train','dev'],sets):
            p=ROOT/(tag+'.npz')
            assert read(p.with_suffix('.json'))==dict(sha=digest(p),source=meta['sha'],code=digest(Path(__file__)))
            xs.append(np.column_stack([x,np.load(p)[k]]))
        ck=ROOT/(k+'.pkl')
        info=ROOT/(k+'-fit.json')
        conf={t:digest(ROOT/(t+'.npz')) for t in ['train','dev']}
        if info.exists():
            assert read(info)==dict(conf,sha=digest(ck))
            m=pickle.loads(ck.read_bytes())
        else:
            m=clone(pickle.loads(prior.read_bytes())).fit(xs[0],sets[0][1])
            tmp=ck.with_suffix('.part')
            tmp.write_bytes(pickle.dumps(m))
            tmp.replace(ck)
            save(info,dict(conf,sha=digest(ck)))
        post={}
        for (u,i,y),v in zip(sets[1][2]['records'],m.predict_proba(xs[1])[:,1]):
            post.setdefault(u,[]).append((i,y,float(v)))
        save(ROOT/(k+'-raw.json'),post)
        save(ROOT/(k+'-metrics.json'),metrics(post)[0])
        done=[]
        for name in REF:
            done.append(write_prediction(ROOT,name,k,post,digest(ck),.75))
            val=ROOT/name/k/'validation_window'
            for ref in ['raw','explain']:
                save(val/('vs-'+ref+'.json'),compare(PRE/name/ref/'validation_window',val))
        if any(done):
            break


if __name__=='__main__':
    if sys.argv[1]=='prep':
        prep()
    elif sys.argv[1]=='run':
        run()
    else:
        report(ROOT,sys.argv[1],ARMS)
