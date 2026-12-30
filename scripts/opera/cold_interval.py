"""Fixed-group and early-window uncertainty. No optimization."""
import numpy as np
from cold_verify import Evaluation,ROOT,source,valid,read,save,TAG


def draw_auc(y,p,owner,draws):
    _,idx=np.unique([round(float(v),4) for v in p],return_inverse=True)
    def score(w):
        a=np.bincount(idx,weights=w*y)
        b=np.bincount(idx,weights=w*(1-y))
        return (a@(np.cumsum(b)-.5*b))/(a.sum()*b.sum())
    return np.array([score(w[owner]) for w in draws])


def interval(diff):
    return np.quantile(diff,[.025,.975]).tolist()


def check(name):
    e=Evaluation(name)
    dest=ROOT/name
    val=valid(dest/TAG)
    new=e.unpack(read(val/'predictions.json'))
    gate=read(val/'gate.json')
    changes=read(val/'vs-ref.json')['students']
    new_s=read(val/'scores.json')
    draws=np.random.default_rng(42).multinomial(len(e.users),np.full(len(e.users),1/len(e.users)),size=5000)
    out={}
    for k,m in dict(e.masks,windowauclate_mean=np.ones(len(new),bool)).items():
        delta=gate['delta'][k]
        x=e.y[m]
        pos=int(sum(x))
        den=pos*(len(x)-pos)
        scores=[draw_auc(x,p[m],e.owner[m],draws) for p in (e.p,new)] if delta else [np.zeros(1)]*2
        out[k]=dict(n=int(sum(m)),ci=interval(scores[1]-scores[0]),pairs=den,
                    net_pairs=round(delta*den,4),delta=delta)
        if not delta:
            np.testing.assert_array_equal(e.p[m],new[m])
    for k,g in dict(e.groups,macro=list(e.scores)).items():
        d=np.array([changes[u] for u in g])
        w=draws[:,[e.users.index(u) for u in g]]
        w=w/w.sum(1)[:,None]
        assert abs(d.mean()-gate['delta'][k])<1e-12
        out[k]=dict(n=len(g),ci=interval(w@d),better=int(sum(d>1e-12)),
                    worse=int(sum(d< -1e-12)),equal=int(sum(abs(d)<=1e-12)),delta=float(d.mean()),
                    max_gain=float(d.max()),worst=float(d.min()),
                    without_best=float((d.sum()-d.max())/(len(g)-1)))
        if k=='macro':
            sd=[]
            for s in (e.scores,new_s):
                z=np.array([s[u] for u in g])
                sd.append(np.sqrt(w@(z*z)-(w@z)**2))
            out['std']=dict(ci=interval(sd[1]-sd[0]),delta=gate['delta']['std'])
    out['ends']=[[sum(v==t for v in s.values()) for t in (0,1)] for s in (e.scores,new_s)]
    save(dest/'interval.json',out)
    print(name,out['early'],out['weak'],flush=True)


if __name__=='__main__':
    for n in ('akt','dkvmn','dkt'):
        check(n)
