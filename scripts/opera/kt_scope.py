"""Descriptive change in predictions by static input coverage. Not a causal decomposition."""
from kt_results import SMALL,NAMES
from kt_audit import ids,read,C,folder,np,csv
from sklearn.metrics import roc_auc_score

def delta(a,b,y,mask):
    if not mask.any():return {}
    p=a[mask];q=b[mask];t=y[mask]
    def bce(v):
        z=np.clip(v,1e-7,1-1e-7)
        return float(-np.mean(t*np.log(z)+(1-t)*np.log1p(-z)))
    return dict(n=len(t),positive=int(sum(t)),score_mae=np.mean(abs(p-q)),delta_bce=bce(q)-bce(p),
        delta_auc=roc_auc_score(t,q)-roc_auc_score(t,p) if np.ptp(t) else '')

def run():
    valid=ids()
    seq=[z for u in sorted(valid) for z in valid[u]]
    y=np.array([z[1] for z in seq])
    out=[]
    for m in NAMES:
        def probs(k):
            a=read(C/'runs/42'/m/k/'validation_window/predictions.json')
            return np.array([round(v,4) for u in sorted(valid) for _,_,v in a[u]])
        base=probs('plain-all')
        for t in SMALL:
            p=probs(t)
            s=set(read(folder(t)/'changed.json'))
            changed=np.array([q in s for q,_,_ in seq]); touched=np.array([bool(s&h) for _,_,h in seq])
            for name,mask in [('target',changed),('context',touched&~changed),('unexposed',~touched)]:
                out.append(dict(model=m,arm=t,subset=name,**delta(base,p,y,mask)))
    with (C/'scope.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(out[0]));w.writeheader();w.writerows(out)
if __name__=='__main__':run()
