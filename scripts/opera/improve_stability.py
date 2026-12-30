from improve_light_eval import *
def main():
    rows=[]
    for model in NAMES:
        for kt,root in [('old',C),('both',OUT)]:
            d=root/'runs/42'/model/'plain-all'
            raw=read(d/'validation_window/predictions.json')
            base=read(d/'validation_window/all_results.json')
            for seed in range(42,47):
                for tag in ('base','light','long'):
                    src=(G/'state' if tag=='base' else L/tag)/f'{seed}.json'
                    post=blend([raw,read(src)],[.25,.75])
                    y=[];score=[];personal=[]
                    for data in post.values():
                        pos=[];neg=[]
                        for _,a,p in data:
                            b=round(p,4)
                            y.append(a);score.append(b)
                            (pos if a else neg).append(b)
                        if pos and neg:
                            gap=np.subtract.outer(pos,neg)
                            personal.append((gap>0).mean()+.5*(gap==0).mean())
                    assert len(personal)==219 and len(y)==5063
                    f=L/'members'/model/kt/tag/str(seed)/'validation_window/all_results.json'
                    f.parent.mkdir(parents=True,exist_ok=True)
                    save(f,dict(config=base['config'],split='validation_window',epochs=base['epochs'],best_epoch=base['best_epoch'],aux_seed=seed,aux=tag,windowauclate_mean=float(roc_auc_score(y,score)),macro=float(np.mean(personal)),std=float(np.std(personal)),span=float(np.ptp(personal))))
                    z=read(f)
                    if tag=='base':ref=z
                    rows.append(dict(model=model,kt=kt,arm=tag,seed=seed,**{k:z[k] for k in [A,'macro','std','span']},**{'delta_'+k:z[k]-ref[k] for k in [A,'macro','std','span']}))
    with (L/'members.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
if __name__=='__main__':main()
