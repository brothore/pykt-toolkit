"""Frozen development scoring; grouping is downstream from prediction."""
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score
from semantic_transfer import ROOT as G9,parents,metrics,read,save,digest,compare
from cross_mechanism import windows
from semantic_oof import D as OOF
from geo_check import audit_pairs

ROOT=G9.parent/'cold_v1'
POLICY=Path('cold_protocol.md')
EPS=1e-12


def source(name):
    return G9/name/'direct'


def valid(p):
    return p/'validation_window'


def auc(y,s):
    return float(roc_auc_score(y,[round(float(t),4) for t in s]))


class Evaluation:
    def __init__(self,name):
        self.name=name
        src=valid(source(name))
        self.baseline=read(src/'all_results.json')
        self.ref=read(src/'predictions.json')
        self.scores=read(src/'scores.json')
        self.users=sorted(self.ref)
        data,counts=windows()
        checks={}
        for u,t,n in data:
            checks.setdefault(u,[]).extend([[int(t[0,j]),int(t[1,j])] for j in range(1,n) if t[2,j]])
        assert set(self.ref)==set(checks)
        assert all([r[:2] for r in self.ref[u]]==checks[u] for u in checks)
        raw=[(i,j,q,y,p) for i,u in enumerate(self.users) for j,(q,y,p) in enumerate(self.ref[u])]
        self.owner,self.idx,self.q,self.y,self.p=map(np.array,zip(*raw))
        assert (len(raw),len(self.scores),len(self.users))==(5063,219,327)
        self.masks=dict(first=self.idx==0,early=self.idx<5,warm=self.idx>=5,unseen=counts[self.q]==0)
        assert self.masks['early'].sum()==1360 and self.masks['unseen'].sum()==713
        self.groups=dict(weak=[u for u,s in self.scores.items() if s<=.5],
                         strong=[u for u,s in self.scores.items() if s>.5],
                         weak10=[u for u,s in self.scores.items() if s<=.5 and len(self.ref[u])>=10],
                         short=[u for u in self.scores if len(self.ref[u])<10])
        self.base=self.summary(self.p,self.scores)
        self.flash=read(valid(parents(name)['base'])/'all_results.json')['windowauclate_mean']
        assert abs(self.baseline['windowauclate_mean']-auc(self.y,self.p))<EPS
        self.code={str(p):digest(p) for p in [POLICY,Path(__file__),src/'predictions.json',src/'all_results.json',
                     src/'scores.json',OOF/'dev.json',OOF/'prior0.npy']}

    def summary(self,p,scores):
        out={k:auc(self.y[m],p[m]) for k,m in self.masks.items()}
        for k,g in self.groups.items():
            out[k]=float(np.mean([scores[u] for u in g]))
        return out

    def evaluate(self,tag,p,provenance):
        assert p.shape==self.p.shape and np.isfinite(p).all() and p.min()>=0 and p.max()<=1
        dest=ROOT/self.name/tag
        val=valid(dest)
        val.mkdir(parents=True,exist_ok=True)
        link=dest/'best.pt'
        if not link.exists():
            link.symlink_to((source(self.name)/'best.pt').resolve())
        assert digest(link)==self.baseline['weights']
        spec=dict(inputs=self.code,provenance=provenance)
        if (val/'gate.json').exists():
            assert read(val/'spec.json')==spec
            assert np.array_equal(self.unpack(read(val/'predictions.json')),p)
            return read(val/'gate.json')
        save(val/'spec.json',spec)
        rows={u:[] for u in self.users}
        for i,q,y,v in zip(self.owner,self.q,self.y,p):
            rows[self.users[i]].append((int(q),int(y),float(v)))
        result,scores=metrics(rows)
        c=read(valid(source(self.name))/'all_results.json')
        c.update(result)
        c['config'].update(out=str(dest),parent=str(source(self.name)),cold=tag)
        save(val/'predictions.json',rows)
        save(val/'scores.json',scores)
        save(val/'all_results.json',c)
        a=compare(valid(source(self.name)),val)
        save(val/'vs-ref.json',a)
        audit_pairs(dest)
        current=self.summary(p,scores)
        delta={k:current[k]-self.base[k] for k in current}
        delta.update(a['delta'])
        passed=dict(early=delta['early']>=.003,weak=delta['weak']>=.015,
                    overall=delta['windowauclate_mean']>=-.0005,flash=c['windowauclate_mean']-self.flash>=.03,
                    macro=delta['macro']>=0,std=delta['std']<=EPS,span=delta['span']<=EPS,
                    strong=delta['strong']>=-.015,unseen=delta['unseen']>=-.003)
        if self.name!='akt':
            passed.pop('flash')
        info=dict(base=self.base,values=current,delta=delta,guards=passed,passed=all(passed.values()),
                  project_passed=a['passed'],groups={k:len(g) for k,g in self.groups.items()})
        save(val/'gate.json',info)
        print(self.name,tag,{k:round(v,6) for k,v in delta.items()},'failed',[k for k,v in passed.items() if not v],flush=True)
        return info

    def unpack(self,rows):
        assert rows.keys()==self.ref.keys()
        assert all([r[:2] for r in rows[u]]==[r[:2] for r in self.ref[u]] for u in self.users)
        return np.array([r[2] for u in self.users for r in rows[u]])


def shrink(e,tag):
    p=OOF/'prior0.npy'
    assert digest(p)==read(p.with_suffix('.json'))['sha']
    prior=np.load(p)
    m=e.idx<5
    static=prior[e.q][:,[3,5]].mean(1)
    if tag=='adjust':
        from scipy.special import expit,logit
        data,_=windows()
        by_user={}
        for u,t,n in data:
            if u not in by_user:
                q,y=t[:2,:min(6,n)].numpy()
                d=prior[q][:,[3,5]].mean(1)
                residual=np.cumsum(y[:-1]-d[:-1])/(2+np.arange(1,len(d))*.2)
                by_user[u]=expit(logit(d[1:])+residual)
        static[m]=np.concatenate([by_user[u] for u in e.users])
    w=.2 if tag=='shrink20' else .4
    return np.where(m,(1-w)*e.p+w*static,e.p)


if __name__=='__main__':
    e=Evaluation('akt')
    for k in ['shrink20','shrink40','adjust']:
        if e.evaluate(k,shrink(e,k),{'method':k})['passed']:
            break
