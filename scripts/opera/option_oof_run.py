"""Independent ablations of option and lexical features relative to G2."""
import pickle
import sys
from pathlib import Path
import numpy as np
from sklearn.base import clone
from option_oof import ROOT,validate,D,save,read,digest
from oof_run import LABEL,REF,metrics,write_prediction,refs
from compare import compare

ARMS=dict(raw='Qwen 选项几何和答案位置',explain='Flash 解释属性',lex='题型和知识点迁移',mean='三组概率均值')


def run():
    (x,y,tr),(a,_,dev)=validate()
    template=D/'structure.pkl'
    assert digest(template)==read(D/'structure-fit.json')['sha']
    models=[]
    for k in ARMS:
        if k=='mean':
            pred=np.mean(models,axis=0)
            save(ROOT/'ensemble.json',{t:digest(ROOT/(t+'.pkl')) for t in list(ARMS)[:-1]})
            sha=digest(ROOT/'ensemble.json')
        else:
            p=ROOT/(k+'.npz')
            assert read(p.with_suffix('.json'))==dict(sha=digest(p),code=digest(Path('option_oof.py')),
                                                    train=tr['sha'],dev=dev['sha'])
            extra=np.load(p)
            ck=ROOT/(k+'.pkl')
            spec=dict(inputs=digest(p),template=digest(template),code=digest(Path(__file__)))
            info=ROOT/(k+'-fit.json')
            if info.exists():
                assert read(info)==dict(spec,sha=digest(ck))
                model=pickle.loads(ck.read_bytes())
            else:
                model=clone(pickle.loads(template.read_bytes()))
                model.fit(np.column_stack([x,extra['train']]),y)
                tmp=ck.with_suffix('.part')
                tmp.write_bytes(pickle.dumps(model))
                tmp.replace(ck)
                save(info,dict(spec,sha=digest(ck)))
            pred=model.predict_proba(np.column_stack([a,extra['dev']]))[:,1]
            sha=digest(ck)
            models.append(pred)
        post={}
        for (u,i,l),v in zip(dev['records'],pred):
            post.setdefault(u,[]).append((i,l,float(v)))
        save(ROOT/(k+'-raw.json'),post)
        save(ROOT/(k+'-metrics.json'),metrics(post)[0])
        stop=[]
        for name in REF:
            stop.append(write_prediction(ROOT,name,k,post,sha,.75))
            val=ROOT/name/k/'validation_window'
            save(val/'vs-g2.json',compare(D/name/'structure/validation_window',val))
        if any(stop):
            break


def report(root,name,arms):
    from mech_report import run as summarize
    tags=[]
    for k,p in {**refs(name),'g2':D/name/'structure'}.items():
        if k=='base':
            continue
        link=root/name/k
        if not link.exists():
            link.symlink_to(p,target_is_directory=True)
        assert link.resolve()==p.resolve()
        tags.append(k)
    pairs=[]
    for k in arms:
        p=root/name/k
        if not (p/'validation_window/all_results.json').exists():
            break
        ck=p/'best.pt'
        if not ck.exists():
            ck.symlink_to(REF[name]/'best.pt')
        assert ck.resolve()==(REF[name]/'best.pt').resolve()
        tags.append(k)
        pairs.extend((k,b) for b in ['g2','prev','opera'])
    summarize(name,root,tags,REF[name],pairs,dict(LABEL,g2='G2 结构特征',**arms))


if __name__=='__main__':
    if len(sys.argv)==1:
        run()
    else:
        report(ROOT,sys.argv[1],ARMS)
