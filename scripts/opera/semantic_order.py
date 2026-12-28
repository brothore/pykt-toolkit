"""G10. Static question templates and prefix-only curriculum history."""
import re
import sys
from pathlib import Path
from collections import Counter
import numpy as np
from semantic_discrimination import ROOT as G8, net, SEEDS, validate, blend
from semantic_oof import D,R,I,save,read,digest,bank,train_parts,windows
from semantic_transfer import ROOT as G9,parents,metrics,audit_pairs,compare,summarize

ROOT=R/'semantic_g10'
ARMS=dict(template='题面模板',path='题型路径',assignment='路径与分配先验',combined='全部新增语义特征')


def static():
    items=read(I/'items.json')
    rows=[]; templates=[]; kcs=[]
    def clean(s):
        return re.sub(r'[\s$]','',s)
    for item in items:
        s=clean(item['stem'])
        text=clean(item['options'][item['answer']])
        other=[clean(v) for k,v in item['options'].items() if k!=item['answer']]
        templates.append(re.sub('[0-9]+','#',s))
        kcs.append(set(item['kcs']))
        parts=re.findall('[0-9]+',s)
        z=[len(parts),len(set(parts)),max(map(len,parts),default=0),sum(u.count('0') for u in parts),
           sum(v in s for v in other)/len(other),int(text in s),
           max(len(set(o)&set(text))/max(1,len(set(o)|set(text))) for o in other),
           len(re.findall('[一-龥]',s)),int(any(v in s for v in ('不正确','错误','不对','不可能')))]
        z.extend(s.count(v) for v in ['+','-','times','div','frac','？','。','．','，'])
        rows.append(z)
    counts=Counter(templates)
    return np.column_stack([rows,np.log1p([counts[k] for k in templates])]),templates,kcs


def history(q,y,x,templates,kcs,scores):
    n=len(q)
    t=np.arange(n)
    lag=t[:,None]-t
    past=lag>0
    idx=np.maximum(t-1,0)
    w=x[q]
    sim=np.einsum('ij,ij->i',w,w[idx])
    same=np.array([bool(kcs[i]&kcs[j]) for i,j in zip(q,q[idx])])
    z=np.array([templates[i] for i in q])
    templ=z==z[idx]
    qmatch=(q[:,None]==q)&past
    tm=(z[:,None]==z)&past
    kc=np.array([[bool(kcs[i]&kcs[j]) for j in q] for i in q])&past
    d=scores[q,3]
    e=y-d
    cols=[sim,same,templ,d-d[idx],d-d[0],w@w[0],scores[q,0]-scores[q[idx],0]]
    for mask in [same,templ,sim>.45]:
        span=t-np.maximum.accumulate(np.where(mask,0,t))
        cols.extend([span,np.cumsum(mask)/(t+1)])
    for mask in [qmatch,tm,kc]:
        last=mask&(mask[:,::-1].cumsum(1)[:,::-1]==1)
        m=mask.sum(1)
        cols.extend([m,np.sum(last*lag,1),last@y,last@e,(mask@e)/(m+2)])
    return np.column_stack(cols)


def order_prior(train,folds,k):
    cols=np.zeros((9292,6))
    for u,t,n in train:
        if folds[u]==k:
            continue
        assert folds[u]!=0
        q,y,_=t[:,:n].numpy()
        ix=np.arange(n)
        np.add.at(cols,q,np.column_stack([np.ones(n),ix==0,ix<5,np.log1p(ix),np.r_[0,y[:-1]],
                                          np.r_[False,q[1:]==q[:-1]]]))
    cnt=cols[:,0]
    return np.column_stack([np.log1p(cnt),(cols[:,1:]+2*cols[:,1:].sum(0)/cnt.sum())/(cnt[:,None]+2)])


def prepare():
    sets=validate()
    st,templates,kcs=static()
    train,folds=train_parts()
    x=bank()[0]
    priors={k:order_prior(train,folds,k) for k in range(5)}
    scores={}
    for k in range(5):
        p=D/f'prior{k}.npy'
        assert read(p.with_suffix('.json'))['sha']==digest(p)
        scores[k]=np.load(p)
    for tag,samples,(_,_,m) in zip(['train','dev'],[train,windows()[0]],sets):
        p=G8/(tag+'.npz')
        assert read(p.with_suffix('.json'))['sha']==digest(p)
        base=np.load(p)['state']
        rows=[]; keys=[]; static_rows=[]; order=[]
        for j,(u,t,n) in enumerate(samples):
            q,y,mask=t[:,:n].numpy()
            args=x,templates,kcs,scores[folds[u]]
            a=history(q,y,*args)
            if j<100:
                i=n//2
                q1=q.copy();q1[i+1:]=0
                y1=y.copy();y1[i:]=1-y1[i:]
                np.testing.assert_allclose(a[:i+1],history(q1,y1,*args)[:i+1],atol=1e-6)
            ix=np.flatnonzero(mask[1:])+1
            keys.extend([u,int(q[i]),int(y[i])] for i in ix)
            rows.append(a[ix]);static_rows.append(st[q[ix]])
            order.append(priors[folds[u]][q[ix]])
        assert keys==m['records']
        a=np.concatenate(rows)
        b=np.concatenate(static_rows)
        c=np.concatenate(order)
        dest=ROOT/(tag+'.npz')
        extra=dict(template=b,path=a,assignment=np.column_stack([a,c]),combined=np.column_stack([a,c,b]))
        assert all(np.isfinite(v).all() for v in extra.values())
        with dest.with_suffix('.part').open('wb') as f:
            np.savez(f,**{k:np.column_stack([base,v]) for k,v in extra.items()})
        dest.with_suffix('.part').replace(dest)
        save(dest.with_suffix('.json'),dict(code=digest(Path(__file__)),source=digest(p),sha=digest(dest)))
        print(tag,a.shape,b.shape,c.shape)


def fit(tags):
    sets=validate()
    data=[]
    conf=dict(code=digest(Path(__file__)),learner=digest(Path('semantic_discrimination.py')))
    for tag in ['train','dev']:
        p=ROOT/(tag+'.npz')
        conf[tag]=digest(p)
        assert read(p.with_suffix('.json'))==dict(code=conf['code'],source=digest(G8/p.name),sha=digest(p))
        data.append(np.load(p))
    for k in tags:
        path=ROOT/k
        path.mkdir(exist_ok=True)
        rows=[];proof=[]
        a,b=(s[k] for s in data)
        for seed in SEEDS:
            cfg=dict(conf,seed=seed,arm=k)
            prob,sha=net(a,sets[0][1],b,cfg,seed,path)
            post={}
            for (u,i,y),v in zip(sets[1][2]['records'],prob):
                post.setdefault(u,[]).append((i,y,float(v)))
            save(path/f'{seed}.json',post)
            rows.append(post)
            proof.append(dict(cfg,sha=sha))
        avg=blend(rows,[.2]*len(SEEDS))
        save(ROOT/(k+'-raw.json'),avg)
        save(ROOT/(k+'-proof.json'),proof)
        print(k,metrics(avg)[0],flush=True)


if __name__=='__main__':
    if sys.argv[1]=='prep':
        prepare()
    else:
        fit(sys.argv[1:])
