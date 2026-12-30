from improve_eval import *
from improve_rank import B
from cold_interval import draw_auc

def main():
    proof=read(B/'proof.json')
    assert digest(Path('improve_rank.py'))==proof['code']
    for f,h in proof['files'].items():assert digest(B/f)==h
    assert read(B/'base/panel.json')==read(G/'state-raw.json')
    rec=ids();us=sorted(rec);out=[]
    owner=np.repeat(np.arange(len(us)),[len(rec[u]) for u in us])
    y=np.array([label for u in us for _,label,_ in rec[u]])
    draws=np.random.default_rng(42).multinomial(len(us),np.full(len(us),1/len(us)),size=2000)
    for m in NAMES:
        d=C/'runs/42'/m/'plain-all'
        base,_,orig=unpack(d,rec)
        raw=read(d/'validation_window/predictions.json')
        for tag in ('base','base_rank','signal','signal_rank','sham','sham_rank'):
            v=B/m/tag
            dest=v/'validation_window'
            dest.mkdir(parents=True,exist_ok=True)
            post=blend([raw,read(B/tag/'panel.json')],[.25,.75])
            z,s=metrics(post)
            z.update({k:base[k] for k in ('config','epochs','best_epoch','weights','source_hash','split')})
            z['auxiliary']=dict(arm=tag,weight=.75,seeds=list(range(42,47)),epochs=12,hash=digest(B/tag/'panel.json'))
            save(dest/'predictions.json',post);save(dest/'scores.json',s);save(dest/'all_results.json',z)
            audit_pairs(v)
            z=read(dest/'all_results.json')
            probs=np.array([round(float(p),4) for u in us for _,_,p in post[u]])
            first=np.array([j<5 for u in us for j in range(len(post[u]))])
            boot=draw_auc(y,probs,owner,draws)
            if tag=='base':ref=z;refscore=s;refboot=boot
            a,b=np.quantile(boot-refboot,[.025,.975])
            r=dict(model=m,arm=tag,epochs=z['epochs'],best=z['best_epoch'],low=z['low'],high=z['high'],ci_low=a,ci_high=b,
                   zero=sum(x==0 for x in s.values()),one=sum(x==1 for x in s.values()),first5=roc_auc_score(y[first],probs[first]))
            for key in [A,'macro','std','span','acc']:
                r[key]=z[key];r['delta_'+key]=z[key]-base[key];r['vs_g9_'+key]=z[key]-ref[key]
            for prefix,h in [('kt',orig),('g9',refscore)]:
                diff=np.array([s[u]-h[u] for u in s])
                for k,n in zip(['up','down','same'],[diff>1e-12,diff< -1e-12,abs(diff)<=1e-12]):r[prefix+'_'+k]=sum(n)
            out.append(r)
        print(m,flush=True)
    with (B/'results.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(out[0]));w.writeheader();w.writerows(out)
if __name__=='__main__':main()
