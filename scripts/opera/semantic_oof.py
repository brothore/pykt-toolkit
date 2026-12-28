"""Student-disjoint item priors and prefix features for semantic KT."""
import sys
import os
from pathlib import Path
import numpy as np
from scipy.special import expit
from scipy.optimize import minimize
from cross_stage import DATA, I, R, arms, read, save, digest
from option_tables import FILE, unit
from train import sequences
from cross_mechanism import windows

D = R / 'semantic_oof'
TRAIN = 'train_valid_sequences_quelevel.csv'
TAGS = ['control','qwen','flash','structure']


def bank():
    tables = []
    for k in ['plain-all','flash']:
        p = arms[k]
        m = read(p/'manifest.json')
        assert digest(p/FILE)==m['sha256'] and m['map_hash']==digest(I/'map.json')
        x = np.load(p/FILE)
        valid=x.any(1)
        assert np.isfinite(x).all() and np.flatnonzero(~valid).tolist()==read(p/'data/no_q.json')
        assert valid.sum()==(9292 if k=='plain-all' else 9243)
        x[valid]=unit(x[valid]-x[valid].mean(0))
        tables.append(x)
    return tables


def identity():
    return {str(p):digest(p) for p in [
        Path(__file__),Path('train.py'),Path('cross_mechanism.py'),Path('semantic_oof.md'),
        I/'map.json', I/'items.json', DATA/TRAIN,DATA/'keyid2idx.json',
        DATA/'train_valid_quelevel.csv',*(arms[k]/FILE for k in ['plain-all','flash'])]}


def train_parts():
    import csv
    users={str(v):k for k,v in read(DATA/'keyid2idx.json')['uid'].items()}
    with (DATA/'train_valid_quelevel.csv').open() as f:
        folds={users[r['uid']]:int(r['fold']) for r in csv.DictReader(f)}
    train=sequences(DATA,I,TRAIN,0,'train')
    assert set(folds[u] for u,_,_ in train)=={1,2,3,4}
    return train,folds


def prior(train, tables):
    users={u:i for i,u in enumerate(sorted({u for u,_,_ in train}))}
    u,q,y=np.array([(users[user],i,v) for user,t,n in train
                    for i,v,m in t[:,1:n].T.tolist() if m]).T
    nq=len(tables[0])
    counts=np.bincount(q,minlength=nq)
    right=np.bincount(q,weights=y,minlength=nq)
    scores=[np.log1p(counts),(right+4*y.mean())/(counts+4)]
    for x in tables:
        x=x.astype(float)
        b=x.shape[1]
        def loss(w):
            a,h,j,s=w[0],w[1:b+1],w[b+1:b+1+nq],w[b+1+nq:]
            z=a+(x@h+j)[q]+s[u]
            e=expit(z)-y
            g=np.bincount(q,weights=e,minlength=nq)
            val=(np.logaddexp(0,z)-y*z).sum()+0.5*(2*h@h+2*j@j+s@s)
            return val,np.r_[e.sum(),x.T@g+2*h,g+2*j,np.bincount(u,weights=e,minlength=len(s))+s]
        fit=minimize(loss,np.zeros(1+b+nq+len(users)),method='L-BFGS-B',jac=True,
                     options=dict(maxiter=350,ftol=1e-8))
        if not fit.success:
            raise ValueError(fit.message)
        w=fit.x
        sem=w[0]+x@w[1:b+1]
        scores.extend([expit(sem),expit(sem+w[b+1:b+1+nq])])
    return np.stack(scores,1)


def prepare(fold):
    D.mkdir(exist_ok=True)
    dest=D/f'prior{fold}.npy'
    meta=dest.with_suffix('.json')
    if meta.exists():
        assert read(meta)['sha']==digest(dest) and read(meta)['inputs']==identity()
        return
    train,folds=train_parts()
    fit=[row for row in train if folds[row[0]]!=fold]
    assert all(folds[u] not in (0,fold) for u,_,_ in fit)
    a=prior(fit,bank())
    assert np.isfinite(a).all()
    with dest.with_suffix('.tmp').open('wb') as f:
        np.save(f,a)
    os.replace(dest.with_suffix('.tmp'),dest)
    save(meta,dict(sha=digest(dest),inputs=identity(),excluded=fold,users=len({u for u,_,_ in fit})))
    print('ready',fold,len(fit),flush=True)


if __name__=='__main__':
    for arg in sys.argv[1:]:
        prepare(int(arg))
