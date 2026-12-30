"""Combined frozen C22 and exploratory C23 evaluations."""
from edu_graph_audit import (ROOT,samples,json,read,save,sha,Path,SHAPES,PROBES,base,
                             TARGET,PARENTS,matches,replay,classify,norm,csv)
from edu_plan import new,build,NEW

def load(q,t):
    if t not in ('plan','hard'):return replay(q,t)
    d=ROOT/t/str(q['id'])
    m=read(d/'identity.json');file=d/m['file']
    assert sha(file)==m['sha']
    req=read(d/'request.json')
    assert req==build(q,t)
    rec=read(d/'record.json')
    if not rec.get('output'):return {}
    raw=read(file)['choices'][0]
    assert raw['finish_reason']=='stop'
    a=json.loads(raw['message']['content'])
    assert a==rec['output']
    base.validate(a,req['response_format']['schema'])
    return a

def parse(x,t):
    if not x:return 'invalid',[],[]
    if t=='single':return classify(x,t),[x['primary']],[x['action']]
    if t=='plan':
        actions=x['actions']
        shape=x['shape']
        tags=[x['primary']]+([] if x['secondary']=='无' else [x['secondary']])
        ok=shape in PARENTS and len(actions)==len(PARENTS[shape]) and all(a.strip() for a in actions)
        return shape if ok else 'invalid',list(dict.fromkeys(tags)),actions
    return classify(x,'shape' if t=='hard' else t),list(dict.fromkeys(n['tag'] for n in x['nodes'])),[n['action'] for n in x['nodes']]

def main():
    real,probes=samples()
    rub=read(Path('edu_graph_ref.json'))
    expected={q['id']:TARGET[s] for qs,d in [(probes,PROBES),(new(),NEW)]
              for q,s in zip(qs,[k for k,v in d.items() for _ in v])}
    arm=[];results=[];diag=[];details={}
    for t in ['single','edges','shape','hard','plan']:
        qs={'single':real,'edges':real+probes,'shape':real+probes,'hard':new(),'plan':real+probes+new()}[t]
        details[t]={}
        for q in qs:
            i=q['id'];a=load(q,t);s,tags,actions=parse(a,t)
            cue=norm(a.get('cue',''))
            ok=bool(cue and any(cue in norm(txt) for txt in [q['stem'],*q['options'].values()]))
            details[t][str(i)]=a
            row=dict(task=t,id=i,valid=int(s!='invalid'),cue=int(ok),topology=s,actions=' / '.join(actions))
            if i<0:
                diag.append(dict(**row,subset='story' if i<=-201 else 'explicit',stem=q['stem'],expected=expected[i],hit=int(expected[i]==s)))
                continue
            groups=[g.split() for g in rub[str(i)].split(';')]
            if s=='invalid':tags=[]
            h=matches(tags,groups)
            arm.append(dict(**row,reference=rub[str(i)],tags=' '.join(tags),pred=len(tags),ref=len(groups),tp=h,
                            complete=int(h==len(groups)),exact=int(len(tags)==h==len(groups))))
        for g in [0,1,2]:
            rows=[r for r in arm if r['task']==t and (not g or r['ref']==g)]
            if not rows:continue
            totals={k:sum(r[k] for r in rows) for k in ['valid','cue','pred','ref','tp','exact','complete']}
            a,b,c=[totals[k] for k in ('tp','pred','ref')]
            results.append(dict(task=t,group=g or 'all',n=len(rows),**totals,precision=a/max(b,1),recall=a/c,f1=2*a/(b+c)))
        data=read(ROOT/t/'rows.json')
        print(t,len(data),sum(r['usage']['completion_tokens'] for r in data),sum('output' in r for r in data))
    for name,data in [('summary',results),('by_item',arm),('graphs',diag)]:
        with (ROOT/(name+'.csv')).open('w') as f:
            writer=csv.DictWriter(f,fieldnames=list(data[0]))
            writer.writeheader();writer.writerows(data)
    save(ROOT/'outputs_all.json',details)
    for t in details:
        for k in ('explicit','story'):
            sub=[r for r in diag if r['task']==t and r['subset']==k]
            if sub:print(t,k,sum(r['hit'] for r in sub),[r['id'] for r in sub if not r['hit']])
if __name__=='__main__':main()
