"""C22 compare maximum one-to-one label matches and probe topology."""
import csv
from collections import Counter
from edu_graph import ROOT,samples,build,json,read,save,sha,Path,SHAPES,PROBES,base
from edu_check import norm
PARENTS=dict(zip(SHAPES,[((),),((),(1,)),((),()),((),(1,),(2,)),((),(),(1,2)),((),(1,),(1,))]))
TARGET=dict(zip(PROBES,[SHAPES[j] for j in (0,1,2,4)]))

def classify(x,t):
    if not x:return 'invalid'
    if t=='single':return 'single' if x['action'].strip() else 'invalid'
    nodes=x['nodes']
    if not all(n['action'].strip() for n in nodes):return 'invalid'
    if t=='shape':
        s=x['shape']
        return s if s in PARENTS and len(PARENTS[s])==len(nodes) else 'invalid'
    parents=tuple(tuple(sorted(n['parents'])) for n in nodes)
    if any(len(set(p))!=len(p) or any(k<1 or k>=j for k in p) for j,p in enumerate(parents,1)):return 'invalid'
    return next((s for s,p in PARENTS.items() if p==parents),'其他')

def matches(tags,groups):
    if not tags or not groups:return 0
    return max([matches(tags[1:],groups)]+[1+matches(tags[1:],groups[:i]+groups[i+1:]) for i,g in enumerate(groups) if tags[0] in g])

def replay(q,t):
    d=ROOT/t/str(q['id']);info=read(d/'identity.json')
    source=d/info['file']
    assert info['sha']==sha(source)
    req=build(q,t)
    assert read(d/'request.json')==req
    raw=read(source)['choices'][0]
    row=read(d/'record.json')
    if 'output' in row:
        assert raw['finish_reason']=='stop'
        x=json.loads(raw['message']['content'])
        base.validate(x,req['response_format']['schema'])
        assert x==row['output']
        return x
    return {}

def main():
    real,probes=samples()
    rub=read(Path('edu_graph_ref.json'))
    expected={q['id']:TARGET[s] for q,s in zip(probes,[k for k,v in PROBES.items() for _ in v])}
    rows=[];pr=[];metrics=[]; details={}
    for t in ['single','edges','shape']:
        details[t]={}
        for q in real+([] if t=='single' else probes):
            i=q['id'];x=replay(q,t)
            s=classify(x,t)
            cue=norm(x.get('cue',''))
            ok=bool(cue and any(cue in norm(a) for a in [q['stem'],*q['options'].values()]))
            details[t][i]=x
            if i<0:
                pr.append(dict(task=t,id=i,expected=expected[i],prediction=s,hit=int(s==expected[i]),cue=int(ok),question=q['stem']))
                continue
            labels=([x['primary']] if t=='single' else [n['tag'] for n in x['nodes']]) if s!='invalid' else []
            labels=list(dict.fromkeys(labels))
            g=[v.split() for v in rub[str(i)].split(';')]
            hit=matches(labels,g)
            rows.append(dict(task=t,id=i,required=len(g),reference=rub[str(i)],prediction=' '.join(labels),n=len(labels),hits=hit,
                exact=int(len(labels)==hit==len(g)),cue=int(ok),valid=int(s!='invalid'),shape=s))
        for group in (0,1,2):
            sub=[r for r in rows if r['task']==t and (not group or r['required']==group)]
            def total(key):return sum(r[key] for r in sub)
            p,h,y=map(total,['n','hits','required'])
            m=dict(task=t,required_per_item=group or 'all',items=len(sub),valid=total('valid'),cue=total('cue'),exact=total('exact'),
                   predicted=p,hit=h,required=y,precision=h/max(p,1),recall=h/y,f1=2*h/(p+y))
            metrics.append(m);print(t,group,len(sub),total('valid'),total('cue'),total('exact'),p,h,y,round(m['f1'],4))
        if t!='single':
            print(t,Counter(r['expected'] for r in pr if r['task']==t and r['hit']))
    for key,data in [('labels',rows),('probes',pr),('metrics',metrics)]:
        with (ROOT/(key+'.csv')).open('w') as f:
            w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
    save(ROOT/'outputs.json',details)
if __name__=='__main__':main()
