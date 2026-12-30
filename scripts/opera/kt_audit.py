"""C24 paired evaluation. Aggregate only source-checked all_results.json records."""
import csv,sys
from collections import Counter
import numpy as np
from sklearn.metrics import roc_auc_score
from kt_bridge import read,save,digest,C,DATA,I,folder,Path,NAMES,FILE
from geo_check import audit_pairs
from cross_mechanism import windows
from cold_interval import draw_auc

def ids():
    val,_=windows()
    rows={}
    for u,t,n in val:
        z=rows.setdefault(u,[])
        for j in range(1,n):
            if t[2,j]:
                z.append((int(t[0,j]),int(t[1,j]),set(t[0,:j+1].tolist())))
    assert len(rows)==327 and sum(map(len,rows.values()))==5063
    return rows

def unpack(d,rows):
    result=read(d/'validation_window/all_results.json')
    cfg=result['config']
    assert result['source_hash']==digest(DATA/'train_valid_quelevel.csv')
    assert result['weights']==digest(d/'best.pt')
    assert cfg['device']=='cuda' and cfg['fold']==0 and cfg['fusion']=='concat' and not cfg['test'] and not cfg['freeze']
    for path,h in cfg['hashes'].items():assert digest(Path(path))==h
    audit_pairs(d)
    checks=read(d/'verified.json');assert checks['epoch']==result['epochs'] and checks['steps']==21*result['epochs']
    preds=read(d/'validation_window/predictions.json')
    scores=read(d/'validation_window/scores.json')
    p=[]
    assert set(preds)==set(rows)
    for u in sorted(rows):
        assert [tuple(a[:2]) for a in preds[u]]==[a[:2] for a in rows[u]]
        p.extend(round(float(a[2]),4) for a in preds[u])
    return result,np.array(p),scores

def report(tags,seed=42):
    rec=ids()
    root=C/'runs'/str(seed)
    users=sorted(rec)
    raw=[(i,j,q,y,h) for i,u in enumerate(users) for j,(q,y,h) in enumerate(rec[u])]
    owner,pos,q,y=map(np.array,zip(*(z[:4] for z in raw)))
    draws=np.random.default_rng(42).multinomial(len(users),np.full(len(users),1/len(users)),size=2000)
    rows=[]
    for model in NAMES:
        d=root/model
        ref,p0,s0=unpack(d/'plain-all',rec)
        baseline=draw_auc(y,p0,owner,draws)
        for tag in ['plain-all']+tags:
            a,p,s=unpack(d/tag,rec)
            for k,v in ref['config'].items():
                if k not in ('hashes','out','semantic'):assert a['config'][k]==v
            assert a['config']['model']==model and a['config']['seed']==seed
            assert set(s0)==set(s)
            v=folder(tag)
            assert Path(a['config']['semantic'])==v
            m=read(v/'manifest.json')
            assert m['sha256']==digest(v/FILE)
            if (v/'changed.json').exists():
                assert digest(v/'changed.json')==m['changed_sha']
                diff=set(read(v/'changed.json'))
            else:diff=set(range(9292)) if tag!='plain-all' else set()
            target=np.isin(q,list(diff))
            hist=np.array([not h.isdisjoint(diff) for *_,h in raw])
            delta=np.array([s[u]-s0[u] for u in sorted(s0)])
            weak=[s[u]-s0[u] for u in s if s0[u]<=.5]
            vals=np.array(list(s.values()))
            lo,hi=np.quantile(draw_auc(y,p,owner,draws)-baseline,[.025,.975])
            early=pos<5
            z=dict(model=model,tag=tag,seed=seed,epochs=a['epochs'],best=a['best_epoch'],steps=21*a['epochs'],
                changed=len(diff),direct=int(target.sum()),prefix=int(hist.sum()),changed_scores=int(sum(p!=p0)),
                targets=a['targets'],two_class=a['two_class'],single_class=a['single_class'],single_targets=a['single_targets'])
            for key in ['windowauclate_mean','macro','std','span','acc']:
                z[key]=a[key];z['delta_'+key]=a[key]-ref[key]
            z.update(ci_low=lo,ci_high=hi,low=a['low'],high=a['high'],zero=int(sum(vals==0)),one=int(sum(vals==1)),
                improved=int(sum(delta>1e-12)),degraded=int(sum(delta< -1e-12)),same=int(sum(abs(delta)<=1e-12)),
                weak_n=len(weak),weak_gain=np.mean(weak),first5=roc_auc_score(y[early],p[early]),
                delta_first5=roc_auc_score(y[early],p[early])-roc_auc_score(y[early],p0[early]))
            z['passes']=z['delta_windowauclate_mean']>=0 and z['delta_macro']>=0 and z['delta_std']< -1e-12 and z['delta_span']< -1e-12
            rows.append(z)
    path=C/f'metrics-{seed}-{len(tags)}.csv'
    with path.open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print(path)
    for tag in ['plain-all']+tags:
        z=[r for r in rows if r['tag']==tag]
        gains=[r['delta_windowauclate_mean'] for r in z]
        print(tag,z[0]['changed'],z[0]['direct'],z[0]['prefix'],' '.join(f'{a:+.6f}' for a in gains),f'{np.mean(gains):+.6f}',flush=True)
if __name__=='__main__':report(sys.argv[1:])
