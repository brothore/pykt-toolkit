from improve_compare import *
from improve_light import L
def check():
    proof=read(L/'proof.json')
    assert proof['code']==digest(Path('improve_light.py'))
    for f,h in proof['files'].items():assert digest(L/f)==h
    rec=ids();out=[]
    us=sorted(rec);y=np.array([i for u in us for _,i,_ in rec[u]])
    owners=np.repeat(np.arange(len(us)),[len(rec[u]) for u in us])
    draws=np.random.default_rng(42).multinomial(len(us),np.full(len(us),1/len(us)),size=2000)
    for m in NAMES:
        for kt,root in [('old',C),('both',OUT)]:
            d=root/'runs/42'/m/'plain-all'
            z,_,_=unpack(d,rec)
            raw=read(d/'validation_window/predictions.json')
            for tag in ['base','light','long']:
                src=(B if tag=='base' else L)/tag/'panel.json'
                post=blend([raw,read(src)],[.25,.75])
                a,s=metrics(post)
                a.update({k:z[k] for k in ('config','epochs','best_epoch','weights','source_hash','split')})
                a.update(auxiliary=tag,aux_hash=digest(src),aux_weight=.75)
                p=L/m/kt/tag;f=p/'validation_window';f.mkdir(exist_ok=True,parents=True)
                save(f/'predictions.json',post);save(f/'scores.json',s);save(f/'all_results.json',a)
                audit_pairs(p);a=read(f/'all_results.json')
                probs=np.array([round(v,4) for u in us for _,_,v in post[u]])
                first=np.array([j<5 for u in us for j in range(len(post[u]))])
                boot=draw_auc(y,probs,owners,draws)
                if tag=='base' and kt=='old':ref=a;reference=s;orig=z;bb=boot
                lo,hi=np.quantile(boot-bb,[.025,.975])
                diff=np.array([s[u]-reference[u] for u in s])
                r=dict(model=m,kt=kt,arm=tag,epochs=z['epochs'],best=z['best_epoch'],first5=roc_auc_score(y[first],probs[first]),low=a['low'],high=a['high'],ci_low=lo,ci_high=hi,
                       up=sum(diff>1e-12),down=sum(diff< -1e-12),same=sum(abs(diff)<=1e-12),zero=sum(t==0 for t in s.values()),one=sum(t==1 for t in s.values()))
                for key in [A,'macro','std','span','acc']:
                    r[key]=a[key];r['vs_g9_'+key]=a[key]-ref[key];r['delta_'+key]=a[key]-orig[key]
                out.append(r)
        print(m,flush=True)
    with (L/'results.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(out[0]));w.writeheader();w.writerows(out)
if __name__=='__main__':check()
