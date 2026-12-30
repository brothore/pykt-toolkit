"""C18 single-vector interface to the C17b estimator. No changes to original files."""
import itertools, pickle, sys
import numpy as np
from cold_stability import (R, I, FILE, out, arms, features, prior, raw_data, metadata,
                            identity, digest, save, read, unit, Path, auc)
from cold_stability_strict import HistGradientBoostingClassifier, arms17

C=R/'cold_views'
NAMES=['plain-all','guide-all','process','load','clean','trap','mean','blend','stemmix','contrast']
VIEWS=['process','load','trap']

def fetch(k):
    folder=arms[k] if k in arms else C/k
    m=read(folder/'manifest.json')
    assert m['items_hash']==digest(I/'items.json') and m['map_hash']==digest(I/'map.json')
    assert m['model']=='Qwen3-Embedding-0.6B' and m['truncated']==0
    assert digest(folder/FILE)==m['sha256'] and read(folder/'data/no_q.json')==[]
    x=np.load(folder/FILE)
    assert x.shape==(9292,1024) and np.isfinite(x).all()
    np.testing.assert_allclose(np.linalg.norm(x,axis=1),m['scale'],rtol=1e-5)
    return x

def encode(k):
    if k in VIEWS+['plain-all','guide-all','clean']:
        a=fetch(k)
    else:
        p=unit(fetch('plain-all'))
        if k=='stemmix':
            a=p+unit(fetch('plain-stem'))
        else:
            views=[unit(fetch(key)) for key in VIEWS]
            mean=unit(sum(views))
            if k=='mean': a=mean
            elif k=='blend': a=p+mean
            elif k=='contrast':
                offsets=[unit(v-b) for v,b in zip(views,[p,p,unit(fetch('clean'))])]
                a=p+unit(sum(offsets))
            else: raise KeyError(k)
        a=unit(a)*read(arms['plain-all']/'manifest.json')['scale']
    mask=a.any(1)
    assert mask.all()
    a[mask]=unit(a[mask]-a[mask].mean(0))
    return a

def fit(k,raw,train,meta):
    x=encode(k)
    dst=C/'runs'/k
    dst.mkdir(exist_ok=True,parents=True)
    spec=dict(code={f:digest(Path(f)) for f in ['cold_views_fit.py','cold_views.md','cold_stability_strict.py','oof_features.py','cold_stability.py']},
              inputs=identity(),embedding=__import__('hashlib').sha256(x.tobytes()).hexdigest())
    if (dst/'spec.json').exists(): assert read(dst/'spec.json')==spec
    else: save(dst/'spec.json',spec)
    if not (dst/'centered.npy').exists():
        with (dst/'centered.part').open('wb') as f: np.save(f,x)
        (dst/'centered.part').replace(dst/'centered.npy')
    np.testing.assert_array_equal(x,np.load(dst/'centered.npy'))
    pri={}
    for size in (1,2):
        for hold in itertools.combinations(range(5),size):
            file=dst/('exclude'+''.join(map(str,hold))+'.npy')
            check=file.with_suffix('.json')
            if not check.exists():
                data=[r for r in train if raw[r[0]][0] not in hold]
                a=prior(data,[x])
                with file.with_suffix('.part').open('wb') as f: np.save(f,a)
                file.with_suffix('.part').replace(file)
                save(check,dict(sha=digest(file)))
            assert digest(file)==read(check)['sha']
            pri[hold]=np.load(file)
            ref=np.load(out/file.name)
            np.testing.assert_array_equal(pri[hold][:,:2],ref[:,:2])
            if k=='plain-all':np.testing.assert_array_equal(pri[hold],ref[:,:4])
    print(k,'priors OK',flush=True)
    for fold in range(5):
        file=dst/f'fold{fold}.npz'
        model=file.with_suffix('.pkl')
        stamp=file.with_suffix('.json')
        if not stamp.exists():
            vals=[]; rows=[]
            for g in range(5):
                a=pri[tuple(sorted({fold,g}))]
                for u,(f,q,y) in raw.items():
                    if f!=g:continue
                    for i in range(1,min(len(y),6)):
                        vals.append(features(q[:i+1],np.r_[y[:i],0],a,[x],meta)[0][i,arms17['direct']])
                        rows.append((u,i,q[i],y[i],g))
            rows=np.array(rows); vals=np.array(vals)
            dev=rows[:,4].astype(int)==fold
            assert np.isfinite(vals).all() and not set(rows[dev,0])&set(rows[~dev,0])
            tree=HistGradientBoostingClassifier(max_iter=80,max_leaf_nodes=7,min_samples_leaf=60,learning_rate=.055,l2_regularization=5,early_stopping=False,random_state=42)
            tree.fit(vals[~dev],rows[~dev,3].astype(int))
            model.write_bytes(pickle.dumps(tree))
            p=pickle.loads(model.read_bytes()).predict_proba(vals[dev])[:,1]
            with file.with_suffix('.part').open('wb') as f:
                np.savez(f,rows=rows[dev,:4],pred=p)
            file.with_suffix('.part').replace(file)
            save(stamp,dict(pred=digest(file),model=digest(model)))
        assert read(stamp)==dict(pred=digest(file),model=digest(model))
        z=np.load(file); ref=np.load(out/f'strict{fold}.npz')
        np.testing.assert_array_equal(z['rows'],ref['rows'])
        if k=='plain-all': np.testing.assert_array_equal(z['pred'],ref['direct'])
        print(k,fold,auc(z['rows'][:,3].astype(int),z['pred']),flush=True)

if __name__=='__main__':
    raw,train=raw_data()
    meta=metadata()
    for name in sys.argv[1:]: fit(name,raw,train,meta)
