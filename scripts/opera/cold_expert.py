"""Train a gated early-history expert, excluding all development students."""
import pickle
from collections import Counter
from pathlib import Path
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from cold_eval import Evaluation,ROOT,OOF,read,save,digest
from semantic_discrimination import ROOT as G8,validate

TAGS=('short','weighted','prior_mix')


def position(records):
    counts=Counter()
    idx=[]
    for u,_,_ in records:
        idx.append(counts[u])
        counts[u]+=1
    return np.array(idx)


def inputs():
    tr,dev=validate()
    xs=[]
    for key,data in [('train',tr),('dev',dev)]:
        p=G8/(key+'.npz')
        spec=read(p.with_suffix('.json'))
        assert spec['sha']==digest(p) and spec[key]==data[2]['sha']
        xs.append(np.load(p)['state'])
    return xs,tr[1],tr[2]['records'],dev[2]['records']


def train(k):
    tag='weighted' if k=='prior_mix' else k
    dst=ROOT/(tag+'.pkl')
    conf=dict(code=digest(Path(__file__)),spec=digest(Path('cold_c2.md')),
              features=digest(G8/'train.npz'),keys=digest(OOF/'train.json'),tag=tag)
    if dst.exists():
        assert read(dst.with_suffix('.json'))==dict(conf,sha=digest(dst))
        return pickle.loads(dst.read_bytes())
    (x,_),y,keys,_=inputs()
    early=position(keys)<5
    take=early if tag=='short' else np.ones(len(y),bool)
    weight=1+4*early[take] if tag=='weighted' else None
    model=HistGradientBoostingClassifier(max_iter=80,max_leaf_nodes=7,min_samples_leaf=60,
        learning_rate=.055,l2_regularization=5,early_stopping=False,random_state=42)
    model.fit(x[take],y[take],sample_weight=weight)
    print('fit',tag,len(y[take]),sum(early),model.n_iter_,flush=True)
    tmp=dst.with_suffix('.part')
    tmp.write_bytes(pickle.dumps(model))
    tmp.replace(dst)
    save(dst.with_suffix('.json'),dict(conf,sha=digest(dst)))
    return model


def align(e,keys,probs):
    rows={}
    for (u,q,y),s in zip(keys,probs):
        rows.setdefault(u,[]).append([q,y,float(s)])
    return e.unpack(rows)


def predict(e,k):
    model=train(k)
    (_,a),_,_,keys=inputs()
    pred=align(e,keys,model.predict_proba(a)[:,1])
    m=e.masks['early']&~e.masks['unseen']
    static=np.load(OOF/'prior0.npy')[e.q][:,[3,5]].mean(1)
    w=.5 if k=='weighted' else .35
    t=.15 if k=='prior_mix' else 0.
    return np.where(m,(1-w-t)*e.p+w*pred+t*static,e.p)


if __name__=='__main__':
    e=Evaluation('akt')
    for k in TAGS:
        p=predict(e,k)
        if e.evaluate(k,p,dict(code=digest(Path(__file__)),tag=k))['passed']:
            break
