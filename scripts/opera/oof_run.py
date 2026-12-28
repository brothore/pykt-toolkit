"""Matched semantic feature ablations. KT checkpoints are fixed."""
import sys
import pickle
from pathlib import Path
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from semantic_oof import D, R, TAGS, identity, digest, read, save
from mech_bayes import metrics
from mech_run import REF
from option_run import baseline
from compare import compare

LABEL=dict(base='Qwen 原始整题',control='历史及频次对照',qwen='加入 Qwen 语义难度和相似度',
           flash='再加入 Flash 语义难度和相似度',structure='再加入题面选项结构和知识点',
           prev='V3 后验融合',opera='Flash 等权 OPERA',random='随机题目 ID')


def validate():
    data=[]
    for name in ['train','dev']:
        m=read(D/(name+'.json'))
        p=D/(name+'.npz')
        assert m['inputs']==identity() and m['code']==digest(Path('oof_features.py'))
        assert m['sha']==digest(p)
        a=np.load(p)
        assert np.array_equal(a['y'],[r[2] for r in m['records']])
        data.append((a['x'],a['y'],m))
    assert data[0][2]['cuts']==data[1][2]['cuts']
    assert not ({u for u,_,_ in data[0][2]['records']} & {u for u,_,_ in data[1][2]['records']})
    return data


def write_prediction(root,name,k,post,sha,weight):
    src=REF[name]/'validation_window'
    ref=read(src/'predictions.json')
    assert post.keys()==ref.keys()
    for u in post:
        assert [list(r[:2]) for r in post[u]]==[r[:2] for r in ref[u]]
    rows={u:[(q,y,weight*p+(1-weight)*b[2]) for (q,y,p),b in zip(post[u],ref[u])] for u in post}
    dest=root/name/k/'validation_window'
    dest.mkdir(exist_ok=True,parents=True)
    c=read(src/'all_results.json')
    c['config'].update(out=str(dest.parent),parent=str(src.parent),auxiliary=k,
                       auxiliary_sha=sha,auxiliary_weight=weight)
    changes,s=metrics(rows)
    c.update(changes)
    assert c['targets']==5063 and c['two_class']==219 and not c['config']['test']
    save(dest/'predictions.json',rows)
    save(dest/'scores.json',s)
    save(dest/'all_results.json',c)
    checks={}
    for tag,p in refs(name).items():
        v=compare(p/'validation_window',dest)
        save(dest/('vs-'+tag+'.json'),v)
        checks[tag]=v['delta']['windowauclate_mean']
    print(name,k,changes['windowauclate_mean'],changes['macro'],checks,flush=True)
    return compare(src,dest)['passed'] or checks['prev']>=0.03


def refs(name):
    return dict(base=REF[name],prev=R/'mech3'/name/'decay',opera=baseline(name,'flash'),
                random=R/('runs/dev-id' if name=='dkt' else 'cross1/akt/id'))


def run():
    (x,y,tr),(a,_,dev)=validate()
    for k,cut in zip(TAGS,tr['cuts']):
        p=D/(k+'.pkl')
        meta=D/(k+'-fit.json')
        conf=dict(train=tr['sha'],dev=dev['sha'],code=digest(Path(__file__)),cut=cut)
        if meta.exists():
            assert read(meta)==dict(conf,sha=digest(p))
            model=pickle.loads(p.read_bytes())
        else:
            model=HistGradientBoostingClassifier(learning_rate=.055,max_iter=110,max_leaf_nodes=9,
                    min_samples_leaf=80,l2_regularization=4,early_stopping=False,random_state=42)
            model.fit(x[:,:cut],y)
            tmp=p.with_suffix('.part')
            tmp.write_bytes(pickle.dumps(model))
            tmp.replace(p)
            save(meta,dict(conf,sha=digest(p)))
        post={}
        for (u,q,label),v in zip(dev['records'],model.predict_proba(a[:,:cut])[:,1]):
            post.setdefault(u,[]).append((q,label,float(v)))
        save(D/(k+'-raw.json'),post)
        save(D/(k+'-metrics.json'),metrics(post)[0])
        stop=[write_prediction(D,n,k,post,digest(p),0.75) for n in REF]
        if k!='control' and any(stop):
            break


def report(root,name,tags,labels):
    from mech_report import run as summarize
    links=refs(name)
    for k in ['random','opera','prev']:
        link=root/name/k
        if not link.exists():
            link.symlink_to(links[k],target_is_directory=True)
        assert link.resolve()==links[k].resolve()
    completed=[k for k in tags if (root/name/k/'validation_window/all_results.json').exists()]
    pairs=[(a,b) for a,b in zip(completed[1:],completed)]+[(k,'prev') for k in completed]
    summarize(name,root,['random','opera','prev']+completed,REF[name],pairs,labels)


if __name__=='__main__':
    if len(sys.argv)==1:
        run()
    else:
        report(D,sys.argv[1],TAGS,LABEL)
