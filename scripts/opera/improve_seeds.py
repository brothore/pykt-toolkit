"""Hold KT fixed and contrast the training randomness of individual auxiliary networks."""
from improve_compare import *
def run():
    out=[]
    for m in NAMES:
        parent=C/'runs/42'/m/'plain-all'
        raw=read(parent/'validation_window/predictions.json')
        base=read(parent/'validation_window/all_results.json')
        for seed in range(42,47):
            for tag in ('base','base_rank','signal','signal_rank','sham','sham_rank'):
                src=(G/'state' if tag=='base' else B/tag)/f'{seed}.json'
                post=blend([raw,read(src)],[.25,.75])
                z,s=metrics(post)
                z.update({k:base[k] for k in ('config','epochs','best_epoch','weights','source_hash','split')})
                z.update(aux=tag,aux_seed=seed,aux_hash=digest(src))
                p=B/'members'/m/tag/str(seed)/'validation_window';p.mkdir(exist_ok=True,parents=True)
                save(p/'all_results.json',z)
                z=read(p/'all_results.json')
                if tag=='base':reference=z
                r=dict(model=m,aux_seed=seed,arm=tag)
                for key in [A,'macro','std','span']:
                    r[key]=z[key];r['delta_'+key]=z[key]-reference[key]
                out.append(r)
    with (B/'members.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(out[0]));w.writeheader();w.writerows(out)
if __name__=='__main__':run()
