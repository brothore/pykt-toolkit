"""Post-hoc matched exposure check on identical qids."""
from kt_bridge import *
import numpy as np

def build():
    from kt_material import get,unit,write
    a=get('plain-all')
    b=get('forward')
    ids=read(folder('forward')/'changed.json')
    text=read(C/'texts.json')['forward'];lines=read(C/'lines.json')
    vec=np.load(C/'pilot_encoded.npy')[[lines.index(text[str(i)]) for i in ids]]
    scale=read(folder('plain-all')/'manifest.json')['scale']
    fixed=unit(a[ids])
    np.testing.assert_array_equal(b[ids],unit(fixed+vec)*scale)
    rng=np.random.default_rng(2424)
    for _ in range(1000):
        ix=rng.permutation(len(ids))
        if np.all((vec[ix]!=vec).any(1)):break
    else:raise RuntimeError('failed to obtain derangement')
    c=a.copy()
    c[ids]=unit(fixed+vec[ix])*scale
    write('sham',c,ids,'C24 shuffled additional text on same 48 rows',dict(permutation=ix.tolist(),ids=ids))
    assert np.array_equal(c[np.setdiff1d(np.arange(len(c)),ids)],a[np.setdiff1d(np.arange(len(c)),ids)])
    v=folder('repeat')
    v.mkdir(exist_ok=True,parents=True)
    for f in [FILE,'manifest.json','data']:
        if not (v/f).exists():(v/f).symlink_to(folder('plain-all')/f)

def work():
    for seed in [7,2026]:
        for tag in ['plain-all','forward','sham']:yield seed,tag
    yield 42,'repeat'

if __name__=='__main__':
    if sys.argv[1]=='build':build()
    elif sys.argv[1]=='fit':
        for seed,k in work():run(k,'dkt',seed)
    elif sys.argv[1]=='eval':
        evaluate([C/'runs'/str(s)/'dkt'/k for s,k in work()])
        d=C/'runs/42/dkt'
        a,b=[read(d/k/'validation_window/predictions.json') for k in ['repeat','plain-all']]
        print('exact DKT baseline replay',a==b)
        assert a==b
