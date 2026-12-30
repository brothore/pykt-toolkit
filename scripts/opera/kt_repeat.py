from kt_bridge import *
import csv

def arms(seed,model):
    for arm in ['plain-all','trap','clean','contrast']:
        yield C/'runs'/str(seed)/model/arm

if __name__=='__main__':
    cmd=sys.argv[1]
    if cmd=='fit':
        seed=int(sys.argv[2])
        for model in ('akt','dkt'):
            for d in arms(seed,model):run(d.name,model,seed)
    elif cmd=='check':
        from geo_check import audit_pairs
        rows=[]
        for seed in (42,7,2026):
            for model in ('akt','dkt'):
                paths=list(arms(seed,model))
                evaluate(paths)
                for p in paths:
                    audit_pairs(p)
                    z=read(p/'validation_window/all_results.json')
                    assert z['config']['seed']==seed and z['config']['model']==model
                    rows.append(dict(seed=seed,model=model,arm=p.name,**{k:z[k] for k in ['epochs','best_epoch','windowauclate_mean','macro','std','span','acc','low','high']}))
        with (C/'repeat.csv').open('w') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
