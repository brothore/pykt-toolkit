import csv
import numpy as np
from sklearn.metrics import roc_auc_score
from improve import *
from kt_audit import ids,unpack
from geo_check import audit_pairs
from semantic_bag import blend
from mech_bayes import metrics
G=R/'semantic_g8'
A='windowauclate_mean'

def sources():
    proof=read(OUT/'aux-proof.json')
    assert proof['code']==digest(Path('improve_aux.py'))
    for p,v in proof['hashes'].items():assert digest(OUT/p)==v
    posts=[]
    for i,m in enumerate(read(G/'state-proof.json'),42):
        assert m['sha']==digest(G/'state'/f'seed{i}.pt')
        posts.append(read(G/'state'/f'{i}.json'))
    assert len(posts)==5
    panel=read(G/'state-raw.json')
    assert json.loads(json.dumps(blend(posts,[.2]*5)))==panel
    aux=dict(g9=panel)
    for k in ('tree','signal','sham'):
        aux[k]=read(OUT/(k+'.json'))
        aux['mix_'+k]=blend([panel,aux[k]],[.5,.5])
    return aux

def main(early):
    rec=ids();aux=sources();rows=[]
    for model in NAMES:
        base=C/'runs/42'/model/'plain-all'
        baseline=read(base/'validation_window/all_results.json')
        original=read(base/'validation_window/scores.json')
        strong=None
        for path,arch in [(C,'old'),(OUT,'both')][:1 if early else 2]:
            for k in ARMS:
                d=path/'runs/42'/model/k
                a,_,_=unpack(d,rec)
                assert a['config'].get('variant')==({'old':None,'both':'both'}[arch])
                raw=read(d/'validation_window/predictions.json')
                for b,extra in [('solo',None),*aux.items()]:
                    if extra is None:
                        post=raw;z=a
                        scores=read(d/'validation_window/scores.json')
                    else:
                        p=OUT/'fusion'/model/arch/k/b
                        f=p/'validation_window'
                        f.mkdir(parents=True,exist_ok=True)
                        post=blend([raw,extra],[.25,.75])
                        z,scores=metrics(post)
                        z.update({key:a[key] for key in ['config','split','epochs','best_epoch','weights','source_hash']})
                        z['aux']=b;z['aux_weight']=.75
                        save(f/'predictions.json',post);save(f/'scores.json',scores);save(f/'all_results.json',z)
                        audit_pairs(p)
                        z=read(f/'all_results.json')
                    assert len(post)==327 and len(scores)==219 and z['targets']==5063
                    if arch=='old' and k=='plain-all' and b=='g9':strong=z
                    h=np.array([scores[u]-original[u] for u in sorted(scores)])
                    first=[(y,round(v,4)) for s in post.values() for _,y,v in s[:5]]
                    r=dict(model=model,kt=arch,front=k,aux=b,epochs=z['epochs'],best=z['best_epoch'],first5=roc_auc_score(*zip(*first)),
                           improved=sum(h>1e-12),degraded=sum(h< -1e-12),same=sum(abs(h)<=1e-12),low=z['low'],high=z['high'],
                           zero=sum(v==0 for v in scores.values()),one=sum(v==1 for v in scores.values()))
                    for key in [A,'macro','std','span','acc']:
                        r[key]=z[key];r['delta_'+key]=z[key]-baseline[key]
                    rows.append(r)
        for r in rows:
            if r['model']==model:
                for key in [A,'macro','std','span','acc']:r['vs_g9_'+key]=r[key]-strong[key]
        print(model,round(strong[A],6),flush=True)
    with (OUT/('preview.csv' if early else 'results.csv')).open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
if __name__=='__main__':main('early' in sys.argv)
