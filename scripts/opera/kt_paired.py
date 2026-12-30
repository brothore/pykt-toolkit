"""Paired contrasts across matched runs. Resample UIDs once per draw across all seeds."""
from kt_audit import *
from collections import defaultdict
from functools import lru_cache

def main():
    data=ids()
    users=sorted(data)
    y=np.array([v for u in users for _,v,_ in data[u]])
    owner=np.repeat(np.arange(len(users)),[len(data[u]) for u in users])
    draws=np.random.default_rng(42).multinomial(len(users),np.full(len(users),1/len(users)),size=2000)
    @lru_cache(None)
    def point(m,s,t):
        a,p,h=unpack(C/'runs'/str(s)/m/t,data)
        assert a['config']['model']==m and a['config']['seed']==s
        assert Path(a['config']['semantic'])==folder(t)
        assert abs(roc_auc_score(y,p)-a['windowauclate_mean'])<1e-12
        return a,np.array([h[u] for u in sorted(h)]),draw_auc(y,p,owner,draws)
    out=[]
    for m in NAMES:
        for t,b in [('clean','plain-all'),('contrast','plain-all'),('trap','plain-all'),('trap','clean'),('forward','plain-all'),('sham','plain-all'),('forward','sham')]:
            multi=m=='dkt' or (m=='akt' and t in {'clean','contrast','trap'})
            group=[];diff=[]
            for s in ([42,7,2026] if multi else [42]):
                x,h,boot=point(m,s,t)
                z,g,base=point(m,s,b)
                diff.append(boot-base)
                r=dict(model=m,arm=t,baseline=b,seed=s,epochs=x['epochs'],best=x['best_epoch'],base_epochs=z['epochs'],base_best=z['best_epoch'])
                for k in ['windowauclate_mean','macro','std','span','acc']:
                    r[k]=x[k];r['base_'+k]=z[k];r['delta_'+k]=x[k]-z[k]
                r.update(low=x['low'],high=x['high'],improved=sum(h-g>1e-12),degraded=sum(h-g< -1e-12),same=sum(abs(h-g)<=1e-12))
                r['ci_low'],r['ci_high']=np.quantile(diff[-1],[.025,.975])
                group.append(r)
            out.extend(group)
            if multi:
                avg=dict(model=m,arm=t,baseline=b,seed='mean')
                for k in list(group[0])[8:23]:avg[k]=np.mean([r[k] for r in group])
                avg['ci_low'],avg['ci_high']=np.quantile(np.mean(diff,axis=0),[.025,.975])
                out.append(avg)
                print(m,t,b,*[round(avg[k],6) for k in ['delta_windowauclate_mean','ci_low','ci_high','delta_macro','delta_std']])
    with (C/'paired.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(out[0]));w.writeheader();w.writerows(out)
if __name__=='__main__':main()
