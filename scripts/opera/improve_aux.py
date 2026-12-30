"""C25. Cross-fit contrast embeddings on source students only."""
import pickle,sys
from pathlib import Path
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from semantic_discrimination import ROOT as G8,G5,train_parts,windows,validate,status
from semantic_oof import prior
from improve import OUT,read,save,digest
from kt_material import get,unit

def context(q,y,p):
    cols=[]
    for v in p.T[2:]:
        z=status(q,y,v)
        cols.extend([v[q],z,z*(1-v[q])])
    return np.stack(cols,axis=1)

def fit():
    train,folds=train_parts()
    dev=windows()[0]
    data=validate()
    source=dict(code=digest(Path('semantic_discrimination.py')),train=data[0][2]['sha'],dev=data[1][2]['sha'])
    sets=[]
    for tag in ('train','dev'):
        f=G8/(tag+'.npz')
        assert read(f.with_suffix('.json'))==dict(source,sha=digest(f),source=digest(G5/f.name))
        sets.append(np.load(f)['state'])
    raw=get('contrast')
    x=unit(raw-raw.mean(0))
    idx=np.random.default_rng(25).permutation(len(x))
    perm=np.empty_like(idx);perm[idx]=np.roll(idx,1)
    assert np.all(perm!=np.arange(len(x)))
    np.save(OUT/'perm.npy',perm)
    priors={}
    owners={u for u,_,_ in dev}
    for k in range(5):
        sub=[r for r in train if folds[r[0]]!=k]
        us={u for u,_,_ in sub}
        assert not (us&owners) and all(folds[u] in {1,2,3,4}-{k} for u in us)
        priors[k]=prior(sub,[x,x[perm]])
        np.save(OUT/f'oof{k}.npy',priors[k])
        print('excluding',k,len(us),flush=True)
    feats=[]
    for split,samples in enumerate([train,dev]):
        rows=[];keys=[]
        for u,t,n in samples:
            q,y,m=t[:,:n].numpy()
            assert (folds[u]==0)==bool(split)
            p=priors[folds[u]]
            f=context(q,y,p)
            cut=n//2
            test=y.copy();test[cut:]=1-y[cut:]
            np.testing.assert_array_equal(f[:cut+1],context(q,test,p)[:cut+1])
            ix=np.flatnonzero(m[1:])+1
            keys.extend([u,int(q[i]),int(y[i])] for i in ix)
            rows.append(f[ix])
        assert keys==data[split][2]['records']
        feats.append(np.concatenate(rows))
    np.savez(OUT/'features.npz',train=feats[0],dev=feats[1])
    for tag,sl in [('tree',None),('signal',slice(0,6)),('sham',slice(6,12))]:
        a,b=[v if sl is None else np.column_stack([v,f[:,sl]]) for v,f in zip(sets,feats)]
        model=HistGradientBoostingClassifier(max_iter=140,max_leaf_nodes=15,min_samples_leaf=60,learning_rate=.055,l2_regularization=4,early_stopping=False,random_state=42)
        model.fit(a,data[0][1])
        probs=model.predict_proba(b)[:,1]
        assert np.isfinite(probs).all()
        with (OUT/(tag+'.pkl')).open('wb') as fp:pickle.dump(model,fp)
        result={}
        for (u,i,y),v in zip(data[1][2]['records'],probs):
            result.setdefault(u,[]).append([i,y,float(v)])
        save(OUT/(tag+'.json'),result)
        print(tag,a.shape,model.n_iter_,flush=True)
    save(OUT/'aux-proof.json',dict(source=source,code=digest(Path(__file__)),hashes={f.name:digest(f) for f in OUT.iterdir() if f.suffix in ('.pkl','.npy','.npz') or f.stem in ('tree','signal','sham')}))
if __name__=='__main__':fit()
