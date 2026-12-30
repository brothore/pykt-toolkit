"""First-target experts trained solely on initial training prefixes."""
from pathlib import Path
import pickle
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier,HistGradientBoostingClassifier
from cold_eval import Evaluation,ROOT,digest,save,read
from cold_expert import position,train,inputs,align

TAGS=('first_short','first_pair','first_extra')


def predict(e,k,data):
    (x,a),y,rows,keys=data
    p=align(e,keys,train('short').predict_proba(a)[:,1])
    if k!='first_short':
        dest=ROOT/(k+'.pkl')
        meta=dict(code=digest(Path(__file__)),training=read(ROOT/'short.json'))
        if dest.exists():
            assert read(dest.with_suffix('.json'))==dict(meta,sha=digest(dest))
            m=pickle.loads(dest.read_bytes())
        else:
            assert e.name=='akt'
            first=position(rows)==0
            m=(HistGradientBoostingClassifier(max_iter=55,max_leaf_nodes=4,min_samples_leaf=40,
                learning_rate=.055,l2_regularization=6,early_stopping=False,random_state=42)
                if k=='first_pair' else ExtraTreesClassifier(n_estimators=250,min_samples_leaf=12,
                    max_features=.3,n_jobs=2,random_state=42))
            m.fit(x[first],y[first])
            print('first fit',k,first.sum(),flush=True)
            tmp=dest.with_suffix('.part')
            tmp.write_bytes(pickle.dumps(m))
            tmp.replace(dest)
            save(dest.with_suffix('.json'),dict(meta,sha=digest(dest)))
        w=.5 if k=='first_pair' else .35
        p=(1-w)*p+w*align(e,keys,m.predict_proba(a)[:,1])
    return np.where(e.masks['first']&~e.masks['unseen'],p,e.p)


if __name__=='__main__':
    e=Evaluation('akt')
    data=inputs()
    for k in TAGS:
        if e.evaluate(k,predict(e,k,data),dict(code=digest(Path(__file__)),tag=k))['passed']:
            break
