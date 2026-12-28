"""OPERA option geometry and fold-disjoint lexical task estimates."""
import numpy as np
import sys
import re
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from semantic_oof import R,D,I,read,digest,save,train_parts,windows,unit
from oof_run import validate
ROOT=R/'semantic_g3'


def geometry(flash):
    directory=R/('semantic_ab' if flash else 'semantic_q')
    info=read(directory/'components.json')
    path=directory/'components.npy'
    assert info['sha256']==digest(path)
    if not flash:
        assert info['records']==digest(directory/'records.json')
    a=np.load(path,mmap_mode='r')
    rows=read(directory/'records.json')
    items=read(I/'items.json')
    output={}
    start=0
    for i,j,text in rows:
        x=unit(a[start:start+len(text)])
        start+=len(text)
        if flash:
            x=x[1:]
            text=text[1:]
            j-=1
        assert j==list(items[i]['options']).index(items[i]['answer'])
        sim=x@x.T
        correct=np.delete(sim[j],j)
        pairs=sim[np.triu_indices(len(x),1)]
        features=[correct.min(),correct.max(),correct.mean(),pairs.std(),pairs.mean(),
                  np.linalg.norm(x.mean(0)),correct.mean()-pairs.mean()]
        if flash:
            wrong=[s for k,s in enumerate(text) if k!=j]
            levels=[float(v) for s in wrong for v in re.findall(r'=([0-4])(?:\n|$)',s.splitlines()[1]+'\n')]
            features.extend([len(text[j]),min(map(len,wrong)),max(map(len,wrong)),
                             np.mean(list(map(len,wrong))),np.mean(levels) if levels else -1])
            features.extend(sum(t in s for s in wrong) for t in ['Concept','Method','Comprehension','Calculation'])
        else:
            features.extend([j,j/(len(x)-1)])
        output[i]=features
    assert start==len(a) and len(output)==(9243 if flash else 9292)
    return np.array([output.get(i,[-1]*len(features)) for i in range(len(items))])


def lexical():
    items=read(I/'items.json')
    texts=[re.sub(r'\s+','',z['stem']) for z in items]
    kc=[z['kcs'] for z in items]
    mats=[TfidfVectorizer(analyzer='char',ngram_range=(2,4),min_df=3,sublinear_tf=True).fit_transform(texts),
          TfidfVectorizer(analyzer=lambda x:x).fit_transform(kc)]
    train,folds=train_parts()
    priors={}
    for k in range(5):
        p=np.load(D/f'prior{k}.npy')
        q,y=np.array([(i,r) for u,t,n in train if folds[u]!=k for i,r,m in t[:,1:n].T.tolist() if m]).T
        c=np.bincount(q,minlength=len(kc))
        assert np.allclose(np.log1p(c),p[:,0])
        right=np.bincount(q,weights=y,minlength=len(kc))
        cols=[]
        for x in mats:
            tot=x@(x.T@c)-c
            hit=x@(x.T@right)-right
            res=right-c*p[:,2]
            adj=(x@(x.T@res)-res)/(tot+6)
            cols.extend([np.log1p(np.maximum(tot,0)),(hit+6*y.mean())/(tot+6),adj,
                         (hit+6*y.mean())/(tot+6)-p[:,2]])
        priors[k]=np.stack(cols,1)
    for tag,data in [('train',train),('dev',windows()[0])]:
        out=[]
        keys=[]
        for u,t,n in data:
            q,y,mask=t[:,:n].numpy()
            cols=[priors[folds[u]][q]]
            for x in mats:
                a=x[q]
                s=(a@a.T).toarray()
                sim=np.tril(s,-1)
                cols.append(np.stack([np.r_[0,np.diag(s,-1)],sim.max(1),sim.sum(1),
                                      (sim@y+1.4)/(sim.sum(1)+2)],1))
            ix=np.flatnonzero(mask[1:])+1
            keys.extend([u,int(q[i]),int(y[i])] for i in ix)
            out.append(np.column_stack(cols)[ix])
        assert keys==read(D/(tag+'.json'))['records']
        yield np.concatenate(out)


def build(k):
    data=validate()
    if k=='lex':
        a,b=lexical()
    else:
        z=geometry(k=='explain')
        a,b=(z[[i for u,i,y in m['records']]] for x,t,m in data)
    assert np.isfinite(a).all() and np.isfinite(b).all()
    path=ROOT/(k+'.npz')
    assert not path.exists()
    with path.with_suffix('.part').open('wb') as f:
        np.savez(f,train=a,dev=b)
    path.with_suffix('.part').replace(path)
    save(path.with_suffix('.json'),dict(sha=digest(path),code=digest(Path(__file__)),
                                     train=data[0][2]['sha'],dev=data[1][2]['sha']))
    print(k,a.shape,b.shape)


if __name__=='__main__':
    for k in sys.argv[1:]:
        build(k)
